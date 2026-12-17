#!/usr/bin/env python3
"""
Strict Leave-One-Person-Out (LOPO) Upgrade Benchmark for NSL Smart Glove.

Usage:
  python3 benchmark_upgrade.py                          # full 20-person benchmark
  python3 benchmark_upgrade.py --save-best              # also export models/nsl_model.joblib
  python3 benchmark_upgrade.py --exclude ashim          # sensitivity check (raw data untouched)
  python3 benchmark_upgrade.py --drop-flagged           # exclude >3 finger-jump files
  python3 benchmark_upgrade.py --skip-nn                # fast tabular-only run
"""
import argparse
import inspect
import os
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from nsl_features import COLS, SCALE_FLOOR_PCT, build_nn_sequence, extract_features


def make_logreg(c_val=1.0, max_iter=2000):
    """Version-safe LogisticRegression (scikit-learn 1.3 through 1.10+)."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    kwargs = {"max_iter": max_iter}
    if "alpha" in params:
        kwargs["alpha"] = 1.0 / float(c_val)
    else:
        kwargs["C"] = float(c_val)
    return LogisticRegression(**kwargs)


def make_tabular_models(seed=42):
    lr = lambda: make_logreg(c_val=0.5, max_iter=2000)
    svm = lambda: SVC(C=4.0, kernel="rbf", gamma="scale", probability=True, random_state=seed)
    return {
        "LogReg_v1_raw": ("v1_raw", lambda: Pipeline([("scaler", StandardScaler()), ("clf", lr())])),
        "LogReg_v2":     ("v2",     lambda: Pipeline([("scaler", StandardScaler()), ("clf", lr())])),
        "RBF_SVM_v2":    ("v2",     lambda: Pipeline([("scaler", StandardScaler()), ("clf", svm())])),
        "ExtraTrees_v2": ("v2",     lambda: ExtraTreesClassifier(
            n_estimators=400, max_features="sqrt", min_samples_leaf=1, n_jobs=-1, random_state=seed
        )),
        "SoftVote_LR_SVM_v2": ("v2", lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", VotingClassifier(
                estimators=[("lr", lr()), ("svm", svm())],
                voting="soft",
                weights=[1.0, 1.2],
            )),
        ])),
    }


def load_dataset(dataset_dir, despike=True, drop_flagged=False, exclude_people=None):
    exclude = set(exclude_people or [])
    rows_meta, X_v1, X_v2, X_seq = [], [], [], []
    bad_files = 0
    dropped_flagged = 0

    for sign in sorted(os.listdir(dataset_dir)):
        sign_dir = os.path.join(dataset_dir, sign)
        if not os.path.isdir(sign_dir):
            continue
        for person in sorted(os.listdir(sign_dir)):
            if person in exclude:
                continue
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
                        bad_files += 1
                        continue
                    raw = df[COLS].to_numpy(dtype=np.float64)
                except Exception:
                    bad_files += 1
                    continue

                n_jumps = int(np.sum(np.abs(np.diff(raw[:, :5], axis=0)) > 30.0))
                if drop_flagged and n_jumps > 3:
                    dropped_flagged += 1
                    continue

                peak_bend = float(np.percentile(np.clip(raw[:, :5], 0.0, 100.0), 95))
                X_v1.append(extract_features(raw, despike=despike, mode="v1_raw"))
                X_v2.append(extract_features(raw, despike=despike, mode="v2"))
                X_seq.append(build_nn_sequence(raw, despike=despike))
                rows_meta.append({
                    "path": fpath,
                    "sign": sign,
                    "person": person,
                    "n_jumps": n_jumps,
                    "peak_bend": peak_bend,
                })

    meta = pd.DataFrame(rows_meta)
    if meta.empty:
        raise SystemExit(f"No valid CSV recordings found under {dataset_dir}")
    print(
        f"Loaded {len(meta)} files | {meta['person'].nunique()} people | "
        f"{meta['sign'].nunique()} signs | bad={bad_files} | dropped_flagged={dropped_flagged}"
    )
    return (
        meta,
        np.vstack(X_v1).astype(np.float32),
        np.vstack(X_v2).astype(np.float32),
        np.stack(X_seq, axis=0).astype(np.float32),
    )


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
            "peak_bend": float(meta.iloc[idx]["peak_bend"].mean()),
            "n": len(idx),
        })
    pdf = pd.DataFrame(per_p).sort_values("acc")
    ci_lo, ci_hi = bootstrap_ci(pdf["acc"].values)
    rho, pval = spearmanr(pdf["peak_bend"], pdf["acc"]) if len(pdf) >= 3 else (np.nan, np.nan)
    worst = pdf.iloc[0]
    summary = {
        "model": name,
        "LOPO_acc": round(acc, 4),
        "LOPO_macroF1": round(mf1, 4),
        "per_person_mean": round(float(pdf["acc"].mean()), 4),
        "ci_lo": round(ci_lo, 4),
        "ci_hi": round(ci_hi, 4),
        "worst_acc": round(float(worst["acc"]), 4),
        "worst_person": str(worst["person"]),
        "person_std": round(float(pdf["acc"].std(ddof=1)) if len(pdf) > 1 else 0.0, 4),
        "spearman_bend": round(float(rho), 3) if np.isfinite(rho) else np.nan,
        "spearman_p": round(float(pval), 4) if np.isfinite(pval) else np.nan,
    }
    return summary, pdf


def run_tabular_lopo(model_name, feat_mat, factory, y, people, n_classes):
    t0 = time.time()
    oof = np.zeros((len(y), n_classes), dtype=np.float32)
    for p in sorted(np.unique(people)):
        te_idx = np.flatnonzero(people == p)
        tr = people != p
        clf = factory()
        clf.fit(feat_mat[tr], y[tr])
        proba = clf.predict_proba(feat_mat[te_idx])
        cls = clf.classes_
        oof[np.ix_(te_idx, cls)] = proba
    print(f"  [{model_name}] done in {time.time() - t0:.1f}s")
    return oof


def try_import_torch():
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
        return torch, nn, DataLoader, TensorDataset
    except ImportError:
        return None


def make_grad_scaler(torch, use_cuda):
    if not use_cuda:
        return None
    if hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda")
        except TypeError:
            return torch.cuda.amp.GradScaler()
    return torch.cuda.amp.GradScaler()


def build_cnn_bigru_model(torch, nn, in_ch, n_classes):
    class CNN1DBiGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(in_ch, 64, kernel_size=5, padding=2, bias=False),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Conv1d(64, 96, kernel_size=5, padding=2, bias=False),
                nn.BatchNorm1d(96),
                nn.GELU(),
                nn.MaxPool1d(2),  # 150 -> 75
                nn.Dropout(0.20),
                nn.Conv1d(96, 96, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm1d(96),
                nn.GELU(),
            )
            self.gru = nn.GRU(
                input_size=96,
                hidden_size=64,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=0.25,
            )
            self.attn = nn.Sequential(
                nn.Linear(128, 64),
                nn.Tanh(),
                nn.Linear(64, 1),
            )
            self.head = nn.Sequential(
                nn.LayerNorm(128 * 2),
                nn.Dropout(0.30),
                nn.Linear(128 * 2, n_classes),
            )

        def forward(self, x):
            h = self.conv(x.transpose(1, 2)).transpose(1, 2)  # (B, 75, 96)
            h, _ = self.gru(h)                                # (B, 75, 128)
            w = torch.softmax(self.attn(h), dim=1)            # (B, 75, 1)
            attn_pool = (h * w).sum(dim=1)
            max_pool = h.max(dim=1).values
            return self.head(torch.cat([attn_pool, max_pool], dim=1))

    return CNN1DBiGRU()


def augment_batch(torch, xb):
    """
    On-the-fly physics-aware augmentation targeting low-amplitude wearers:
      - Random finger bend scale s in [0.30, 1.35] applied to ch 0..4,
        then recomputes window peak-normalized ch 5..9 consistently (float32).
      - Mild random time shift (±6 frames) and Gaussian jitter.
    """
    B, T, C = xb.shape
    out = xb.clone()
    device = xb.device

    do_scale = (torch.rand(B, 1, 1, device=device) < 0.70).float()
    scales = torch.empty(B, 1, 1, device=device).uniform_(0.30, 1.35)
    eff_scale = do_scale * scales + (1.0 - do_scale)
    f_raw = torch.clamp(out[:, :, :5] * eff_scale, 0.0, 1.0)
    out[:, :, :5] = f_raw
    p95 = torch.quantile(f_raw.reshape(B, -1), 0.95, dim=1, keepdim=True).unsqueeze(-1)
    denom = torch.clamp(p95, min=SCALE_FLOOR_PCT / 100.0)
    out[:, :, 5:10] = torch.clamp(f_raw / denom, 0.0, 1.5)

    shift = int(torch.randint(-6, 7, (1,)).item())
    if shift > 0:
        pad = out[:, :1, :].expand(B, shift, C)
        out = torch.cat([pad, out[:, :-shift, :]], dim=1)
    elif shift < 0:
        k = -shift
        pad = out[:, -1:, :].expand(B, k, C)
        out = torch.cat([out[:, k:, :], pad], dim=1)

    out[:, :, :5] = torch.clamp(out[:, :, :5] + 0.01 * torch.randn_like(out[:, :, :5]), 0.0, 1.0)
    out[:, :, 14:17] = out[:, :, 14:17] + 0.02 * torch.randn_like(out[:, :, 14:17])
    out[:, :, 17:20] = out[:, :, 17:20] + 0.03 * torch.randn_like(out[:, :, 17:20])
    return out


def run_nn_fold(torch, nn, DataLoader, TensorDataset, X_tr, y_tr, X_te, n_classes,
                epochs=35, batch_size=64, lr=2e-3, seed=42, device=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    # Standardize accel & gyro (ch 14..19) using training-fold stats only
    mu = X_tr[:, :, 14:].mean(axis=(0, 1), keepdims=True)
    sd = np.maximum(X_tr[:, :, 14:].std(axis=(0, 1), keepdims=True), 1e-5)

    Xtr_n = X_tr.copy()
    Xtr_n[:, :, 14:] = (Xtr_n[:, :, 14:] - mu) / sd
    Xte_n = X_te.copy()
    Xte_n[:, :, 14:] = (Xte_n[:, :, 14:] - mu) / sd

    ds = TensorDataset(torch.from_numpy(Xtr_n), torch.from_numpy(y_tr.astype(np.int64)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model = build_cnn_bigru_model(torch, nn, X_tr.shape[2], n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = make_grad_scaler(torch, use_cuda)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb = augment_batch(torch, xb.to(device))
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            if use_cuda:
                with torch.amp.autocast(device_type="cuda"):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sched.step()

    model.eval()
    probs_list = []
    with torch.no_grad():
        xt = torch.from_numpy(Xte_n).to(device)
        for i in range(0, len(xt), 128):
            probs_list.append(torch.softmax(model(xt[i:i + 128]), dim=1).cpu().numpy())
    return np.vstack(probs_list).astype(np.float32), model, mu, sd


def run_nn_lopo(X_seq, y, people, n_classes, epochs=35, batch_size=64, seed=42):
    mods = try_import_torch()
    if mods is None:
        print("  [CNN1D-BiGRU] PyTorch not installed -> skipping. Install with: pip install torch")
        return None
    torch, nn, DataLoader, TensorDataset = mods
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  [CNN1D-BiGRU] device={device} | epochs={epochs} | batch={batch_size}")

    unique_people = sorted(np.unique(people))
    oof = np.zeros((len(y), n_classes), dtype=np.float32)
    t_all = time.time()
    for fi, p in enumerate(unique_people, 1):
        te = people == p
        t0 = time.time()
        oof[te], _, _, _ = run_nn_fold(
            torch, nn, DataLoader, TensorDataset,
            X_seq[~te], y[~te], X_seq[te], n_classes,
            epochs=epochs, batch_size=batch_size, seed=seed + fi, device=device,
        )
        fold_acc = float(accuracy_score(y[te], np.argmax(oof[te], axis=1)))
        if fi == 1 or fi % 5 == 0 or fi == len(unique_people):
            eta = ((time.time() - t_all) / fi) * (len(unique_people) - fi)
            print(f"    fold {fi:2d}/{len(unique_people)} ({p:<10s}): acc={fold_acc:.3f} ({time.time()-t0:.1f}s | ETA {eta:.0f}s)")
    print(f"  [CNN1D-BiGRU] total time: {time.time() - t_all:.1f}s")
    return oof


def main():
    ap = argparse.ArgumentParser(description="Upgrade LOPO benchmark for NSL Smart Glove")
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--out-dir", default="upgrade_out")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--exclude", nargs="*", default=[], help="People to exclude for sensitivity run")
    ap.add_argument("--drop-flagged", action="store_true", help="Drop files with >3 finger jumps (>30%%)")
    ap.add_argument("--no-despike", action="store_true")
    ap.add_argument("--skip-nn", action="store_true", help="Run tabular models only")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--save-best", action="store_true", help="Fit on all data & save models/nsl_model.joblib")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    despike = not args.no_despike

    meta, X_v1, X_v2, X_seq = load_dataset(
        args.dataset, despike=despike, drop_flagged=args.drop_flagged, exclude_people=args.exclude
    )
    print(f"Features: v1_raw={X_v1.shape[1]} | v2_scale_inv={X_v2.shape[1]} | nn_seq={X_seq.shape[1:]}")

    le = LabelEncoder()
    y = le.fit_transform(meta["sign"].values)
    classes = list(le.classes_)
    people = meta["person"].values
    n_classes = len(classes)

    feat_map = {"v1_raw": X_v1, "v2": X_v2}
    tab_models = make_tabular_models(seed=args.seed)
    oof_dict, summaries, person_dfs = {}, [], {}

    print("\nRunning strict Leave-One-Person-Out (LOPO) benchmark...")
    for mname, (fmode, factory) in tab_models.items():
        oof = run_tabular_lopo(mname, feat_map[fmode], factory, y, people, n_classes)
        oof_dict[mname] = oof
        s, pdf = evaluate_oof(mname, oof, y, meta)
        summaries.append(s)
        person_dfs[mname] = pdf

    if not args.skip_nn:
        oof_nn = run_nn_lopo(
            X_seq, y, people, n_classes,
            epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
        )
        if oof_nn is not None:
            oof_dict["CNN1D_BiGRU"] = oof_nn
            s, pdf = evaluate_oof("CNN1D_BiGRU", oof_nn, y, meta)
            summaries.append(s)
            person_dfs["CNN1D_BiGRU"] = pdf

            hyb = 0.55 * oof_dict["SoftVote_LR_SVM_v2"] + 0.45 * oof_nn
            oof_dict["Hybrid_Tab_NN"] = hyb
            s, pdf = evaluate_oof("Hybrid_Tab_NN", hyb, y, meta)
            summaries.append(s)
            person_dfs["Hybrid_Tab_NN"] = pdf

    sum_df = pd.DataFrame(summaries).sort_values("LOPO_macroF1", ascending=False).reset_index(drop=True)
    print("\n" + "=" * 96)
    print("LOPO BENCHMARK RESULTS (strict leave-one-person-out, zero leakage)")
    print("=" * 96)
    print(sum_df.to_string(index=False))

    best_name = sum_df.iloc[0]["model"]
    base_df = person_dfs["LogReg_v1_raw"].set_index("person")
    comp_p = pd.DataFrame({"peak_bend": base_df["peak_bend"], "LogReg_v1_raw": base_df["acc"]})
    for mname in ("LogReg_v2", "RBF_SVM_v2", "SoftVote_LR_SVM_v2", "CNN1D_BiGRU", "Hybrid_Tab_NN"):
        if mname in person_dfs:
            comp_p[mname] = person_dfs[mname].set_index("person")["acc"]
    if best_name not in comp_p.columns:
        comp_p[best_name] = person_dfs[best_name].set_index("person")["acc"]
    comp_p["delta_best_vs_v1"] = (comp_p[best_name] - comp_p["LogReg_v1_raw"]).round(4)
    comp_p = comp_p.sort_values(best_name)
    print("\n" + "=" * 96)
    print(f"PER-PERSON ACCURACY (hardest first by {best_name})")
    print("=" * 96)
    print(comp_p.round(3).to_string())

    cols_to_show = list(dict.fromkeys(
        [m for m in ("LogReg_v1_raw", "LogReg_v2", "SoftVote_LR_SVM_v2", best_name) if m in oof_dict]
    ))
    sign_rows = []
    for c_idx, cname in enumerate(classes):
        row = {"sign": cname}
        for mname in cols_to_show:
            preds = np.argmax(oof_dict[mname], axis=1)
            row[mname] = round(float(f1_score(y == c_idx, preds == c_idx, zero_division=0)), 3)
        sign_rows.append(row)
    sign_df = pd.DataFrame(sign_rows).sort_values(best_name)
    print("\n" + "=" * 96)
    print("PER-SIGN F1 (weakest 10)")
    print("=" * 96)
    print(sign_df.head(10).to_string(index=False))

    sum_df.to_csv(os.path.join(args.out_dir, "comparison_summary.csv"), index=False)
    comp_p.to_csv(os.path.join(args.out_dir, "per_person_comparison.csv"))
    sign_df.to_csv(os.path.join(args.out_dir, "per_sign_f1_comparison.csv"), index=False)
    best_preds = np.argmax(oof_dict[best_name], axis=1)
    oof_out = meta.copy()
    oof_out["pred"] = [classes[i] for i in best_preds]
    oof_out["correct"] = oof_out["sign"] == oof_out["pred"]
    oof_out["conf"] = np.max(oof_dict[best_name], axis=1).round(4)
    oof_out.to_csv(os.path.join(args.out_dir, f"oof_predictions_{best_name}.csv"), index=False)
    print(f"\nSaved comparison CSVs to ./{args.out_dir}/")

    if args.save_best:
        os.makedirs(args.models_dir, exist_ok=True)
        v2_cands = sum_df[sum_df["model"].isin(["LogReg_v2", "RBF_SVM_v2", "ExtraTrees_v2", "SoftVote_LR_SVM_v2"])]
        best_tab_row = v2_cands.iloc[0]
        best_tab_name = best_tab_row["model"]
        _, factory = tab_models[best_tab_name]
        full_clf = factory()
        full_clf.fit(X_v2, y)

        bundle_path = os.path.join(args.models_dir, "nsl_model.joblib")
        joblib.dump({
            "model": full_clf,
            "model_name": best_tab_name,
            "classes": classes,
            "lopo_macro_f1": float(best_tab_row["LOPO_macroF1"]),
            "lopo_per_person_mean": float(best_tab_row["per_person_mean"]),
            "despike": despike,
            "feature_mode": "v2",
            "n_features": int(X_v2.shape[1]),
        }, bundle_path)
        print(
            f"Saved live_predict-compatible bundle: {bundle_path} "
            f"({best_tab_name}, macro-F1={best_tab_row['LOPO_macroF1']:.4f})"
        )

        if "CNN1D_BiGRU" in oof_dict:
            torch, nn, DataLoader, TensorDataset = try_import_torch()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            _, full_nn, mu, sd = run_nn_fold(
                torch, nn, DataLoader, TensorDataset,
                X_seq, y, X_seq[:2], n_classes,
                epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, device=device,
            )
            nn_path = os.path.join(args.models_dir, "nsl_cnn_bigru.pt")
            torch.save({
                "state_dict": full_nn.state_dict(),
                "classes": classes,
                "in_ch": int(X_seq.shape[2]),
                "mu_14_20": mu,
                "sd_14_20": sd,
                "despike": despike,
                "lopo_macro_f1": float(sum_df.loc[sum_df["model"] == "CNN1D_BiGRU", "LOPO_macroF1"].iloc[0]),
            }, nn_path)
            print(f"Saved PyTorch sequence model: {nn_path}")


if __name__ == "__main__":
    main()