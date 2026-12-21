#!/usr/bin/env python3
"""
Refined Augmentation LOPO Benchmark + Error Diagnostics (NSL Smart Glove).

Compares 3 strict-LOPO pipelines + 2 zero-cost probability blends:
  1. SoftVote_Clean          (no augmentation)
  2. SoftVote_GlobalScale    (global hand-size scaling 0.35-1.15x + +/-12% finger jitter;
                              preserves inter-finger ratios so ka != ma)
  3. SoftVote_MildFingerAug  (1x global scale + 1x mild single-finger attenuation 0.30-0.60x,
                              augmented copies weighted 0.5x vs 1.0x clean)
  4. Blend_Clean_Global      (0.45 * Clean + 0.55 * GlobalScale)
  5. Blend_Clean_MildAug     (0.45 * Clean + 0.55 * MildFingerAug)

Usage:
  python3 benchmark_refine.py --mode v1_plus --save-best
  python3 benchmark_refine.py --mode v1_raw  --save-best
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from nsl_features import COLS, extract_features

_WARNED_SAMPLE_WEIGHT = False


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


def make_softvote(seed=42):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", VotingClassifier(
            estimators=[("lr", make_logreg(0.5)), ("svm", make_cal_svm(4.0, seed=seed))],
            voting="soft",
            weights=[1.0, 1.2],
        )),
    ])


def aug_global_scale(raw, rng):
    """Global hand-size/calibration scaling preserving inter-finger ratios."""
    W = raw.copy()
    g = float(rng.uniform(0.35, 1.15))
    scales = g * rng.uniform(0.88, 1.12, size=5)
    W[:, :5] = np.clip(W[:, :5] * scales[None, :], 0.0, 100.0)
    W[:, 5] += float(rng.normal(0.0, 2.5))
    W[:, 6] += float(rng.normal(0.0, 2.5))
    return W


def aug_mild_finger(raw, rng):
    """Mild single-finger attenuation (0.30-0.60x) without zeroing out handshape."""
    W = raw.copy()
    scales = rng.uniform(0.65, 1.10, size=5)
    drop_idx = int(rng.integers(0, 5))
    scales[drop_idx] = float(rng.uniform(0.30, 0.60))
    W[:, :5] = np.clip(W[:, :5] * scales[None, :], 0.0, 100.0)
    W[:, 5] += float(rng.normal(0.0, 2.5))
    W[:, 6] += float(rng.normal(0.0, 2.5))
    return W


def load_dataset(dataset_dir, mode="v1_plus", seed=42):
    rng = np.random.default_rng(seed)
    rows_meta = []
    X_clean, X_glob1, X_glob2, X_mild = [], [], [], []
    raw_stats = []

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
                X_clean.append(extract_features(raw, despike=True, mode=mode))
                X_glob1.append(extract_features(aug_global_scale(raw, rng), despike=True, mode=mode))
                X_glob2.append(extract_features(aug_global_scale(raw, rng), despike=True, mode=mode))
                X_mild.append(extract_features(aug_mild_finger(raw, rng), despike=True, mode=mode))

                rows_meta.append({"path": fpath, "sign": sign, "person": person, "peak_bend_5f": peak_bend})
                raw_stats.append(np.concatenate([raw.mean(axis=0), np.percentile(raw, 90, axis=0)]))

    meta = pd.DataFrame(rows_meta)
    X_clean = np.vstack(X_clean).astype(np.float32)
    X_glob1 = np.vstack(X_glob1).astype(np.float32)
    X_glob2 = np.vstack(X_glob2).astype(np.float32)
    X_mild = np.vstack(X_mild).astype(np.float32)
    raw_stats = np.vstack(raw_stats).astype(np.float32)
    print(f"Loaded {len(meta)} files | {meta['person'].nunique()} people | "
          f"{meta['sign'].nunique()} signs | {mode}={X_clean.shape[1]} feats")
    return meta, X_clean, X_glob1, X_glob2, X_mild, raw_stats


def fit_with_optional_weight(clf, X, y, sample_weight=None):
    global _WARNED_SAMPLE_WEIGHT
    if sample_weight is not None:
        try:
            clf.fit(X, y, clf__sample_weight=sample_weight)
            return clf
        except Exception as e:
            if not _WARNED_SAMPLE_WEIGHT:
                print(f"  [WARN] clf__sample_weight not supported ({e}); falling back to unweighted fit.")
                _WARNED_SAMPLE_WEIGHT = True
    clf.fit(X, y)
    return clf


def run_lopo(name, X_clean, aug_list, aug_weight, y_str, people, classes, seed=42):
    t0 = time.time()
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    oof = np.zeros((len(y_str), len(classes)), dtype=np.float32)

    for p in sorted(np.unique(people)):
        te_idx = np.flatnonzero(people == p)
        tr = people != p
        if aug_list:
            X_tr = np.vstack([X_clean[tr]] + [xa[tr] for xa in aug_list])
            y_tr = np.concatenate([y_str[tr]] * (1 + len(aug_list)))
            n_c = int(tr.sum())
            sw = np.concatenate([
                np.ones(n_c, dtype=np.float32),
                np.full(n_c * len(aug_list), float(aug_weight), dtype=np.float32),
            ])
        else:
            X_tr, y_tr, sw = X_clean[tr], y_str[tr], None

        clf = make_softvote(seed=seed)
        fit_with_optional_weight(clf, X_tr, y_tr, sw)
        probs = clf.predict_proba(X_clean[te_idx])
        col_idx = [cls_to_idx[c] for c in clf.classes_]
        oof[np.ix_(te_idx, col_idx)] = probs

    print(f"  [{name}] done in {time.time() - t0:.1f}s")
    return oof


def bootstrap_ci(values, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    vals = np.asarray(values, dtype=np.float64)
    if len(vals) <= 1:
        m = float(vals.mean())
        return m, m
    means = rng.choice(vals, size=(n_boot, len(vals)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate_oof(name, probs, y_idx, meta):
    preds = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_idx, preds))
    mf1 = float(f1_score(y_idx, preds, average="macro", zero_division=0))
    per_p = []
    for person, idx in meta.groupby("person").groups.items():
        idx = np.asarray(idx)
        per_p.append({
            "person": person,
            "acc": float(accuracy_score(y_idx[idx], preds[idx])),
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


def print_diagnostics(best_name, probs, y_idx, classes, meta, raw_stats):
    preds = np.argmax(probs, axis=1)
    cm = confusion_matrix(y_idx, preds, labels=np.arange(len(classes)))
    pairs = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), classes[i], classes[j]))
    pairs.sort(reverse=True)

    print("\n" + "=" * 96)
    print(f"TOP 12 CONFUSION PAIRS ({best_name})")
    print("=" * 96)
    for cnt, t_cls, p_cls in pairs[:12]:
        print(f"  {t_cls:>14s} -> {p_cls:<14s} : {cnt:3d} errors")

    print("\n" + "=" * 96)
    print(f"ERROR BREAKDOWN FOR HARDEST WEARERS ({best_name})")
    print("=" * 96)
    for target_p in ("Riman", "Yogesh", "Nigah", "rupa"):
        mask = (meta["person"].values == target_p)
        if not mask.any():
            continue
        yt, yp = y_idx[mask], preds[mask]
        errs = {}
        for t, p in zip(yt, yp):
            if t != p:
                k = f"{classes[t]}->{classes[p]}"
                errs[k] = errs.get(k, 0) + 1
        top_e = sorted(errs.items(), key=lambda kv: -kv[1])[:6]
        acc_p = float((yt == yp).mean())
        print(f"  {target_p:<10s} (acc={acc_p:.3f}, err={int((yt!=yp).sum())}/{len(yt)}): " +
              ", ".join(f"{k}({v})" for k, v in top_e))

    if "ka" in classes and "ma" in classes:
        ka_m = meta["sign"].values == "ka"
        ma_m = meta["sign"].values == "ma"
        ka_mean, ma_mean = raw_stats[ka_m, :13].mean(axis=0), raw_stats[ma_m, :13].mean(axis=0)
        ka_p90, ma_p90 = raw_stats[ka_m, 13:].mean(axis=0), raw_stats[ma_m, 13:].mean(axis=0)
        print("\n" + "=" * 96)
        print("PHYSICAL SENSOR COMPARISON: 'ka' vs 'ma' (dataset-wide mean & p90)")
        print("=" * 96)
        df_km = pd.DataFrame({
            "channel": COLS,
            "ka_mean": np.round(ka_mean, 2),
            "ma_mean": np.round(ma_mean, 2),
            "diff_mean": np.round(ka_mean - ma_mean, 2),
            "ka_p90": np.round(ka_p90, 2),
            "ma_p90": np.round(ma_p90, 2),
            "diff_p90": np.round(ka_p90 - ma_p90, 2),
        })
        print(df_km.to_string(index=False))


def fit_full_pipeline(kind, X_clean, X_glob1, X_glob2, X_mild, y_str, aug_weight, seed):
    clf = make_softvote(seed=seed)
    if kind == "SoftVote_Clean":
        return fit_with_optional_weight(clf, X_clean, y_str, None)
    if kind == "SoftVote_GlobalScale":
        X_full = np.vstack([X_clean, X_glob1, X_glob2])
        y_full = np.concatenate([y_str, y_str, y_str])
        sw = np.concatenate([np.ones(len(y_str)), np.full(2 * len(y_str), float(aug_weight))])
        return fit_with_optional_weight(clf, X_full, y_full, sw)
    X_full = np.vstack([X_clean, X_glob1, X_mild])
    y_full = np.concatenate([y_str, y_str, y_str])
    sw = np.concatenate([np.ones(len(y_str)), np.full(2 * len(y_str), float(aug_weight))])
    return fit_with_optional_weight(clf, X_full, y_full, sw)


def main():
    ap = argparse.ArgumentParser(description="Refined augmentation LOPO benchmark + diagnostics")
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--mode", choices=["v1_raw", "v1_plus", "v2"], default="v1_plus",
                    help="Feature mode from nsl_features.py")
    ap.add_argument("--out-dir", default="upgrade_refine_out")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--aug-weight", type=float, default=0.5, help="Sample weight for augmented copies vs 1.0 clean")
    ap.add_argument("--save-best", action="store_true", help="Save overall winning model (including blends) to models/nsl_model.joblib")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    meta, X_clean, X_glob1, X_glob2, X_mild, raw_stats = load_dataset(
        args.dataset, mode=args.mode, seed=args.seed
    )
    y_str = meta["sign"].values.astype(str)
    classes = sorted(np.unique(y_str).tolist())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_to_idx[c] for c in y_str], dtype=int)
    people = meta["person"].values

    print("\nRunning strict LOPO (zero test leakage)...")
    oof_clean = run_lopo("SoftVote_Clean", X_clean, [], 1.0, y_str, people, classes, seed=args.seed)
    oof_glob = run_lopo("SoftVote_GlobalScale", X_clean, [X_glob1, X_glob2], args.aug_weight, y_str, people, classes, seed=args.seed)
    oof_mild = run_lopo("SoftVote_MildFingerAug", X_clean, [X_glob1, X_mild], args.aug_weight, y_str, people, classes, seed=args.seed)

    oof_dict = {
        "SoftVote_Clean": oof_clean,
        "SoftVote_GlobalScale": oof_glob,
        "SoftVote_MildFingerAug": oof_mild,
        "Blend_Clean_Global": 0.45 * oof_clean + 0.55 * oof_glob,
        "Blend_Clean_MildAug": 0.45 * oof_clean + 0.55 * oof_mild,
    }

    summaries, person_dfs = [], {}
    for mname, oof in oof_dict.items():
        s, pdf = evaluate_oof(mname, oof, y_idx, meta)
        summaries.append(s)
        person_dfs[mname] = pdf

    sum_df = pd.DataFrame(summaries).sort_values("LOPO_macroF1", ascending=False).reset_index(drop=True)
    print("\n" + "=" * 96)
    print(f"LOPO RESULTS: REFINED AUGMENTATION & BLENDS ({args.mode}, {X_clean.shape[1]} features)")
    print("=" * 96)
    print(sum_df.to_string(index=False))

    best_name = sum_df.iloc[0]["model"]
    base = person_dfs["SoftVote_Clean"].set_index("person")
    comp = pd.DataFrame({"mean5f_bend": base["mean5f_bend"]})
    for mname in oof_dict:
        comp[mname] = person_dfs[mname].set_index("person")["acc"]
    comp = comp.sort_values(best_name)
    print("\n" + "=" * 96)
    print(f"PER-PERSON ACCURACY (hardest first by {best_name})")
    print("=" * 96)
    print(comp.round(3).to_string())

    sign_rows = []
    for ci, cname in enumerate(classes):
        row = {"sign": cname}
        for mname in ("SoftVote_Clean", "SoftVote_GlobalScale", "SoftVote_MildFingerAug", best_name):
            if mname not in row:
                preds = np.argmax(oof_dict[mname], axis=1)
                row[mname] = round(float(f1_score(y_idx == ci, preds == ci, zero_division=0)), 3)
        sign_rows.append(row)
    sign_df = pd.DataFrame(sign_rows).sort_values(best_name)
    print("\n" + "=" * 96)
    print("PER-SIGN F1 (weakest 10)")
    print("=" * 96)
    print(sign_df.head(10).to_string(index=False))

    print_diagnostics(best_name, oof_dict[best_name], y_idx, classes, meta, raw_stats)

    sum_df.to_csv(os.path.join(args.out_dir, "comparison_summary.csv"), index=False)
    comp.to_csv(os.path.join(args.out_dir, "per_person_comparison.csv"))
    sign_df.to_csv(os.path.join(args.out_dir, "per_sign_f1_comparison.csv"), index=False)
    print(f"\nSaved results to ./{args.out_dir}/")

    if args.save_best:
        win = best_name
        win_f1 = float(sum_df.iloc[0]["LOPO_macroF1"])
        os.makedirs(args.models_dir, exist_ok=True)

        bundle = {
            "model_name": win,
            "classes": classes,
            "lopo_macro_f1": win_f1,
            "lopo_per_person_mean": float(sum_df.iloc[0]["per_person_mean"]),
            "despike": True,
            "feature_mode": args.mode,
            "n_features": int(X_clean.shape[1]),
        }

        if win == "Blend_Clean_Global":
            m_clean = fit_full_pipeline("SoftVote_Clean", X_clean, X_glob1, X_glob2, X_mild, y_str, args.aug_weight, args.seed)
            m_glob = fit_full_pipeline("SoftVote_GlobalScale", X_clean, X_glob1, X_glob2, X_mild, y_str, args.aug_weight, args.seed)
            bundle["model"] = m_glob
            bundle["blend_models"] = [m_clean, m_glob]
            bundle["blend_weights"] = [0.45, 0.55]
        elif win == "Blend_Clean_MildAug":
            m_clean = fit_full_pipeline("SoftVote_Clean", X_clean, X_glob1, X_glob2, X_mild, y_str, args.aug_weight, args.seed)
            m_mild = fit_full_pipeline("SoftVote_MildFingerAug", X_clean, X_glob1, X_glob2, X_mild, y_str, args.aug_weight, args.seed)
            bundle["model"] = m_mild
            bundle["blend_models"] = [m_clean, m_mild]
            bundle["blend_weights"] = [0.45, 0.55]
        else:
            bundle["model"] = fit_full_pipeline(win, X_clean, X_glob1, X_glob2, X_mild, y_str, args.aug_weight, args.seed)

        bundle_path = os.path.join(args.models_dir, "nsl_model.joblib")
        joblib.dump(bundle, bundle_path)
        print(f"Saved {bundle_path} ({win}, {args.mode}={X_clean.shape[1]} features, macro-F1={win_f1:.4f})")


if __name__ == "__main__":
    main()