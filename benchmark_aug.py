#!/usr/bin/env python3
"""
v1_raw (180 features) + Per-Finger Attenuation Augmentation LOPO Benchmark.

Tests:
  - LogReg_v1_raw             (current 0.9468 winner)
  - RBF_SVM_v1_raw            (calibrated RBF-SVM on 180 features)
  - SoftVote_v1_raw           (LR + RBF-SVM soft vote on 180 features)
  - *_FingerAug               (same 3 models with synthetic per-finger attenuation on TRAIN folds only)

Usage:
  python3 benchmark_aug.py --save-best
"""
import argparse
import inspect
import os
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from nsl_features import COLS, extract_features


def make_logreg(c_val=0.5, max_iter=2000):
    params = inspect.signature(LogisticRegression.__init__).parameters
    kwargs = {"max_iter": max_iter, "tol": 1e-3}
    if "alpha" in params:
        kwargs["alpha"] = 1.0 / float(c_val)
    else:
        kwargs["C"] = float(c_val)
    return LogisticRegression(**kwargs)


def make_cal_svm(c_val=4.0, seed=42):
    return CalibratedClassifierCV(
        SVC(C=float(c_val), kernel="rbf", gamma="scale", random_state=seed),
        cv=3,
        ensemble=False,
    )


def make_models(seed=42):
    lr = lambda: make_logreg(c_val=0.5)
    svm = lambda: make_cal_svm(c_val=4.0, seed=seed)
    return {
        "LogReg_v1_raw": lambda: Pipeline([("scaler", StandardScaler()), ("clf", lr())]),
        "RBF_SVM_v1_raw": lambda: Pipeline([("scaler", StandardScaler()), ("clf", svm())]),
        "SoftVote_v1_raw": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", VotingClassifier(
                estimators=[("lr", lr()), ("svm", svm())],
                voting="soft",
                weights=[1.0, 1.2],
            )),
        ]),
    }


def make_augmented_windows(raw, rng, n_copies=2):
    """
    Generate physics-plausible finger-attenuation copies of ONE training recording:
      - Even copy: independent per-finger scaling + 1-2 strongly compressed fingers
                   (mimics Ring/Mid flattening seen on Krishna/Riman/ashim).
      - Odd copy:  global hand-size/calibration scaling (0.35x - 1.15x) + mild jitter.
    """
    copies = []
    for k in range(n_copies):
        W = raw.copy()
        if k % 2 == 0:
            scales = rng.uniform(0.55, 1.10, size=5)
            n_drop = int(rng.choice([1, 2]))
            drop_idx = rng.choice(5, size=n_drop, replace=False)
            scales[drop_idx] = rng.uniform(0.05, 0.35, size=n_drop)
        else:
            g = float(rng.uniform(0.35, 1.15))
            scales = g * rng.uniform(0.85, 1.15, size=5)

        W[:, :5] = np.clip(W[:, :5] * scales[None, :], 0.0, 100.0)
        W[:, 5] += float(rng.normal(0.0, 2.5))
        W[:, 6] += float(rng.normal(0.0, 2.5))
        copies.append(W)
    return copies


def load_raw_and_features(dataset_dir, despike=True, n_aug=2, seed=42):
    rng = np.random.default_rng(seed)
    rows_meta, X_clean = [], []
    aug_buckets = [[] for _ in range(n_aug)]

    for sign in sorted(os.listdir(dataset_dir)):
        sign_dir = os.path.join(dataset_dir, sign)
        if not os.path.isdir(sign_dir):
            continue
        for person in sorted(os.listdir(sign_dir)):
            person_dir = os.path.join(sign_dir, person)
            if not os.path.isdir(person_dir):
                continue
            for fname in sorted(os.listdir(person_dir)):
                if not fname.endswith(".csv"):
                    continue
                fpath = os.path.join(person_dir, fname)
                try:
                    df = pd.read_csv(fpath)
                    if not all(c in df.columns for c in COLS) or len(df) < 10:
                        continue
                    raw = df[COLS].to_numpy(dtype=np.float64)
                except Exception:
                    continue

                peak_bend = float(np.mean(np.percentile(np.clip(raw[:, :5], 0.0, 100.0), 95, axis=0)))
                X_clean.append(extract_features(raw, despike=despike, mode="v1_raw"))
                for k, w_aug in enumerate(make_augmented_windows(raw, rng, n_copies=n_aug)):
                    aug_buckets[k].append(extract_features(w_aug, despike=despike, mode="v1_raw"))

                rows_meta.append({"path": fpath, "sign": sign, "person": person, "peak_bend_5f": peak_bend})

    meta = pd.DataFrame(rows_meta)
    X_clean = np.vstack(X_clean).astype(np.float32)
    X_aug_list = [np.vstack(b).astype(np.float32) for b in aug_buckets]
    print(f"Loaded {len(meta)} files | {meta['person'].nunique()} people | {meta['sign'].nunique()} signs | v1_raw={X_clean.shape[1]} feats | aug_copies={n_aug}")
    return meta, X_clean, X_aug_list


def bootstrap_ci(values, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    vals = np.asarray(values, dtype=np.float64)
    if len(vals) <= 1:
        m = float(vals.mean())
        return m, m
    means = rng.choice(vals, size=(n_boot, len(vals)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate_oof(name, probs, y_true, meta):
    preds = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_true, preds))
    mf1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    per_p = []
    for person, idx in meta.groupby("person").groups.items():
        idx = np.asarray(idx)
        per_p.append({
            "person": person,
            "acc": float(accuracy_score(y_true[idx], preds[idx])),
            "mean5f_bend": float(meta.iloc[idx]["peak_bend_5f"].mean()),
        })
    pdf = pd.DataFrame(per_p).sort_values("acc")
    ci_lo, ci_hi = bootstrap_ci(pdf["acc"].values)
    rho, pval = spearmanr(pdf["mean5f_bend"], pdf["acc"]) if len(pdf) >= 3 else (np.nan, np.nan)
    worst = pdf.iloc[0]
    return {
        "model": name,
        "LOPO_acc": round(acc, 4),
        "LOPO_macroF1": round(mf1, 4),
        "per_person_mean": round(float(pdf["acc"].mean()), 4),
        "ci_lo": round(ci_lo, 4),
        "ci_hi": round(ci_hi, 4),
        "worst_acc": round(float(worst["acc"]), 4),
        "worst_person": str(worst["person"]),
        "person_std": round(float(pdf["acc"].std(ddof=1)) if len(pdf) > 1 else 0.0, 4),
        "spearman_5fbend": round(float(rho), 3) if np.isfinite(rho) else np.nan,
        "spearman_p": round(float(pval), 4) if np.isfinite(pval) else np.nan,
    }, pdf


def run_lopo(name, factory, X_clean, X_aug_list, y, people, n_classes, use_aug=False):
    t0 = time.time()
    oof = np.zeros((len(y), n_classes), dtype=np.float32)
    for p in sorted(np.unique(people)):
        te_idx = np.flatnonzero(people == p)
        tr = people != p
        if use_aug and X_aug_list:
            X_tr = np.vstack([X_clean[tr]] + [xa[tr] for xa in X_aug_list])
            y_tr = np.concatenate([y[tr]] * (1 + len(X_aug_list)))
        else:
            X_tr, y_tr = X_clean[tr], y[tr]
        clf = factory()
        clf.fit(X_tr, y_tr)
        oof[np.ix_(te_idx, clf.classes_)] = clf.predict_proba(X_clean[te_idx])
    print(f"  [{name}] done in {time.time() - t0:.1f}s")
    return oof


def main():
    ap = argparse.ArgumentParser(description="v1_raw + per-finger attenuation augmentation LOPO benchmark")
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--out-dir", default="upgrade_aug_out")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--n-aug", type=int, default=2, help="Augmented training copies per recording")
    ap.add_argument("--save-best", action="store_true", help="Save winning v1_raw model to models/nsl_model.joblib")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    meta, X_clean, X_aug_list = load_raw_and_features(args.dataset, despike=True, n_aug=args.n_aug, seed=args.seed)
    le = LabelEncoder()
    y = le.fit_transform(meta["sign"].values)
    classes = list(le.classes_)
    people = meta["person"].values
    n_classes = len(classes)

    factories = make_models(seed=args.seed)
    oof_dict, summaries, person_dfs = {}, [], {}

    print("\nRunning strict LOPO (augmented copies are NEVER used in test folds)...")
    for base_name, factory in factories.items():
        for use_aug in (False, True):
            mname = f"{base_name}_FingerAug" if use_aug else base_name
            oof = run_lopo(mname, factory, X_clean, X_aug_list, y, people, n_classes, use_aug=use_aug)
            oof_dict[mname] = oof
            s, pdf = evaluate_oof(mname, oof, y, meta)
            summaries.append(s)
            person_dfs[mname] = pdf

    sum_df = pd.DataFrame(summaries).sort_values("LOPO_macroF1", ascending=False).reset_index(drop=True)
    print("\n" + "=" * 98)
    print("LOPO RESULTS: v1_raw vs v1_raw + Per-Finger Attenuation Augmentation")
    print("=" * 98)
    print(sum_df.to_string(index=False))

    best_name = sum_df.iloc[0]["model"]
    base = person_dfs["LogReg_v1_raw"].set_index("person")
    comp = pd.DataFrame({"mean5f_bend": base["mean5f_bend"], "LogReg_v1_raw": base["acc"]})
    for col in ("RBF_SVM_v1_raw", "SoftVote_v1_raw", "LogReg_v1_raw_FingerAug", "RBF_SVM_v1_raw_FingerAug", "SoftVote_v1_raw_FingerAug"):
        comp[col] = person_dfs[col].set_index("person")["acc"]
    comp["delta_best_vs_LR"] = (comp[best_name] - comp["LogReg_v1_raw"]).round(4)
    comp = comp.sort_values(best_name)
    print("\n" + "=" * 98)
    print(f"PER-PERSON ACCURACY (hardest first by {best_name})")
    print("=" * 98)
    print(comp.round(3).to_string())

    sign_rows = []
    for ci, cname in enumerate(classes):
        row = {"sign": cname}
        for mname in list(dict.fromkeys(["LogReg_v1_raw", "SoftVote_v1_raw", best_name])):
            preds = np.argmax(oof_dict[mname], axis=1)
            row[mname] = round(float(f1_score(y == ci, preds == ci, zero_division=0)), 3)
        sign_rows.append(row)
    sign_df = pd.DataFrame(sign_rows).sort_values(best_name)
    print("\n" + "=" * 98)
    print("PER-SIGN F1 (weakest 10)")
    print("=" * 98)
    print(sign_df.head(10).to_string(index=False))

    sum_df.to_csv(os.path.join(args.out_dir, "comparison_summary.csv"), index=False)
    comp.to_csv(os.path.join(args.out_dir, "per_person_comparison.csv"))
    sign_df.to_csv(os.path.join(args.out_dir, "per_sign_f1_comparison.csv"), index=False)
    print(f"\nSaved results to ./{args.out_dir}/")

    if args.save_best:
        os.makedirs(args.models_dir, exist_ok=True)
        use_aug = best_name.endswith("_FingerAug")
        base_key = best_name.replace("_FingerAug", "")
        full_clf = factories[base_key]()
        if use_aug and X_aug_list:
            X_full = np.vstack([X_clean] + X_aug_list)
            y_full = np.concatenate([y] * (1 + len(X_aug_list)))
        else:
            X_full, y_full = X_clean, y
        full_clf.fit(X_full, y_full)

        bundle_path = os.path.join(args.models_dir, "nsl_model.joblib")
        joblib.dump({
            "model": full_clf,
            "model_name": best_name,
            "classes": classes,
            "lopo_macro_f1": float(sum_df.iloc[0]["LOPO_macroF1"]),
            "lopo_per_person_mean": float(sum_df.iloc[0]["per_person_mean"]),
            "despike": True,
            "feature_mode": "v1_raw",
            "n_features": int(X_clean.shape[1]),
        }, bundle_path)
        print(f"Saved {bundle_path} ({best_name}, 180 features, macro-F1={sum_df.iloc[0]['LOPO_macroF1']:.4f})")


if __name__ == "__main__":
    main()