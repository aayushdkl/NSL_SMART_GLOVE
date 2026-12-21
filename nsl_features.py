#!/usr/bin/env python3
"""
NSL Smart Glove Feature Engineering (v2 - backward-compatible with live_predict.py).

Exports:
  COLS              - exact 13 CSV column names from glove_firmware_v2.ino
  EXPECTED_FRAMES   - 150 (3.0 s @ 50 Hz)
  despike_window()  - removes isolated 1-2 frame wrap glitches on finger bends
  extract_features(window, despike=True, mode="v1_raw") -> 1D float64 vector
  build_nn_sequence(window, despike=True) -> (150, 20) float32 tensor for 1D-CNN/BiGRU
  get_feature_names(mode="v1_raw") -> list[str]
"""
import numpy as np

COLS = [
    "pinky", "ring", "middle", "index", "thumb",
    "pitch", "roll",
    "wax", "way", "waz",
    "wgx", "wgy", "wgz",
]
EXPECTED_FRAMES = 150
SAMPLE_RATE_HZ = 50.0

FINGER_NAMES = ["pinky", "ring", "middle", "index", "thumb"]
FINGER_PAIRS = [
    (0, 1, "pinky_ring"),
    (1, 2, "ring_mid"),
    (2, 3, "mid_index"),
    (3, 4, "index_thumb"),
    (3, 0, "index_pinky"),
    (4, 0, "thumb_pinky"),
]

# Surgical handshape pairs for v1_plus (targets ka <-> ma and similar finger-ratio pairs)
V1_PLUS_PAIRS = [
    (3, 2, "index_minus_mid"),
    (3, 1, "index_minus_ring"),
    (3, 0, "index_minus_pinky"),
    (4, 3, "thumb_minus_index"),
    (4, 2, "thumb_minus_mid"),
    (0, 1, "pinky_minus_ring"),
]

SCALE_FLOOR_PCT = 12.0
L1_SUM_FLOOR_PCT = 15.0


def _clean_and_resample(window):
    """Ensure float64 finite array of shape (EXPECTED_FRAMES, 13)."""
    X = np.asarray(window, dtype=np.float64).copy()
    if X.ndim != 2 or X.shape[1] != len(COLS):
        raise ValueError(f"Expected shape (T, {len(COLS)}), got {X.shape}")
    if X.shape[0] == 0:
        raise ValueError("Empty recording window")

    if not np.isfinite(X).all():
        idx = np.arange(X.shape[0])
        for c in range(X.shape[1]):
            col = X[:, c]
            good = np.isfinite(col)
            if good.any():
                X[:, c] = np.interp(idx, idx[good], col[good])
            else:
                X[:, c] = 0.0

    if X.shape[0] != EXPECTED_FRAMES:
        t_old = np.linspace(0.0, 1.0, X.shape[0])
        t_new = np.linspace(0.0, 1.0, EXPECTED_FRAMES)
        for c in (5, 6):
            X[:, c] = np.rad2deg(np.unwrap(np.deg2rad(X[:, c])))
        X_res = np.empty((EXPECTED_FRAMES, X.shape[1]), dtype=np.float64)
        for c in range(X.shape[1]):
            X_res[:, c] = np.interp(t_new, t_old, X[:, c])
        X = X_res

    return X


def despike_window(X, jump_thresh=28.0, neighbor_tol=18.0):
    """
    Suppress isolated 1-frame and 2-frame unphysical finger spikes (>28% jump
    in 20 ms that snaps back toward baseline). Preserves real fast curls.
    """
    out = X.copy()
    T = out.shape[0]
    if T < 5:
        return out

    for c in range(5):
        y = out[:, c]
        bad = np.zeros(T, dtype=bool)

        prev_y, curr_y, next_y = y[:-2], y[1:-1], y[2:]
        spike1 = (
            (np.abs(curr_y - prev_y) > jump_thresh)
            & (np.abs(curr_y - next_y) > jump_thresh)
            & (np.abs(prev_y - next_y) < neighbor_tol)
        )
        bad[1:-1] |= spike1

        if T >= 6:
            y0, y1, y2, y3 = y[:-3], y[1:-2], y[2:-1], y[3:]
            spike2 = (
                (np.abs(y1 - y0) > jump_thresh)
                & (np.abs(y2 - y3) > jump_thresh)
                & (np.abs(y0 - y3) < neighbor_tol)
            )
            bad[1:-2] |= spike2
            bad[2:-1] |= spike2

        if bad.any() and (~bad).sum() >= 2:
            idx = np.arange(T)
            out[:, c] = np.interp(idx, idx[~bad], y[~bad])

    out[:, :5] = np.clip(out[:, :5], 0.0, 100.0)
    return out


def _unwrap_deg(arr):
    return np.rad2deg(np.unwrap(np.deg2rad(arr)))


def _safe_corr(a, b):
    sa, sb = np.std(a), np.std(b)
    if sa < 1e-6 or sb < 1e-6:
        return 0.0
    return float(np.clip(np.corrcoef(a, b)[0, 1], -1.0, 1.0))


def _band_energy_ratios(sig, fs=SAMPLE_RATE_HZ):
    """Low (0.3-1.5 Hz) and mid (1.5-4.0 Hz) FFT power fractions of centered signal."""
    s = sig - np.mean(sig)
    spec = np.abs(np.fft.rfft(s)) ** 2
    total = float(np.sum(spec[1:]))
    if total < 1e-8:
        return 0.0, 0.0
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / fs)
    low = float(np.sum(spec[(freqs >= 0.3) & (freqs < 1.5)])) / total
    mid = float(np.sum(spec[(freqs >= 1.5) & (freqs <= 4.0)])) / total
    return low, mid


def _v1_raw_features(X):
    """Compact raw baseline feature vector (180 features)."""
    feats = []
    T = X.shape[0]
    s1, s2 = T // 3, (2 * T) // 3

    Xu = X.copy()
    Xu[:, 5] = _unwrap_deg(X[:, 5])
    Xu[:, 6] = _unwrap_deg(X[:, 6])

    for c in range(13):
        v = Xu[:, c]
        p10, p50, p90 = np.percentile(v, [10, 50, 90])
        feats.extend([
            float(np.mean(v)), float(np.std(v)),
            float(p10), float(p50), float(p90), float(p90 - p10),
            float(np.mean(v[:s1])), float(np.mean(v[s1:s2])), float(np.mean(v[s2:])),
            float(np.mean(v[-25:]) - np.mean(v[:25])),
        ])

    vel = np.diff(Xu, axis=0) * SAMPLE_RATE_HZ
    for c in (0, 1, 2, 3, 4, 5, 6, 10, 11, 12):
        av = np.abs(vel[:, c])
        feats.extend([
            float(np.mean(av)), float(np.std(vel[:, c])), float(np.percentile(av, 95)),
        ])

    acc = X[:, 7:10]
    acc_norm = np.linalg.norm(acc, axis=1)
    acc_unit = acc / np.maximum(acc_norm[:, None], 1e-6)
    feats.append(float(np.median(acc_norm)))
    for seg in (acc_unit[:s1], acc_unit[s1:s2], acc_unit[s2:]):
        m = np.mean(seg, axis=0)
        feats.extend([float(m[0]), float(m[1]), float(m[2])])

    gyro_norm = np.linalg.norm(X[:, 10:13], axis=1)
    feats.extend([
        float(np.mean(gyro_norm)), float(np.std(gyro_norm)),
        float(np.percentile(gyro_norm, 95)), float(np.mean(gyro_norm ** 2)),
    ])

    fsum = np.sum(np.clip(X[:, :5], 0.0, 100.0), axis=1)
    feats.extend([
        float(np.mean(fsum)), float(np.std(fsum)),
        float(np.percentile(fsum, 90)), float(np.max(fsum) - np.min(fsum)),
        _safe_corr(Xu[:, 5], Xu[:, 6]), _safe_corr(fsum, gyro_norm),
    ])
    return np.asarray(feats, dtype=np.float64)


def _v1_plus_handshape_block(X):
    """
    Surgical 14-feature inter-finger geometry block targeting ka <-> ma
    without bloating dimensionality.
    """
    f = np.clip(X[:, :5], 0.0, 100.0)
    f_mean = np.mean(f, axis=0)
    f_p90 = np.percentile(f, 90, axis=0)

    feats = []
    for a, b, _ in V1_PLUS_PAIRS:
        feats.append(float(f_mean[a] - f_mean[b]))
        feats.append(float(f_p90[a] - f_p90[b]))

    # Index curl relative to pinky+ring+middle (strongly separates ka vs ma)
    idx_ratio_mean = float(f_mean[3] / (f_mean[0] + f_mean[1] + f_mean[2] + L1_SUM_FLOOR_PCT))
    idx_ratio_p90 = float(f_p90[3] / (f_p90[0] + f_p90[1] + f_p90[2] + L1_SUM_FLOOR_PCT))
    feats.extend([idx_ratio_mean, idx_ratio_p90])
    return np.asarray(feats, dtype=np.float64)


def _v2_scale_invariant_block(X):
    """
    Deployable single-window scale-invariant finger & wrist shape block (92 features).
    Requires ZERO per-person oracle statistics at inference time.
    """
    feats = []
    T = X.shape[0]
    s1, s2 = T // 3, (2 * T) // 3
    f_raw = np.clip(X[:, :5], 0.0, 100.0)
    fsum = np.sum(f_raw, axis=1)

    p85_sum = np.percentile(fsum, 85)
    peak_mask = fsum >= p85_sum
    if not peak_mask.any():
        peak_mask = np.ones(T, dtype=bool)

    peak_global = float(np.percentile(f_raw, 95))
    scale_win = max(peak_global, SCALE_FLOOR_PCT)
    f_norm = np.clip(f_raw / scale_win, 0.0, 1.5)

    for c in range(5):
        v = f_norm[:, c]
        feats.extend([
            float(np.mean(v)), float(np.percentile(v, 90)), float(np.std(v)),
            float(np.mean(v[s1:s2])), float(np.mean(v[s2:])),
        ])

    peak_posture = np.mean(f_norm[peak_mask], axis=0)
    feats.extend([float(x) for x in peak_posture])

    peak_idx_norm = float(np.argmax(fsum)) / max(T - 1, 1)
    active_frac = float(np.mean(fsum >= 0.4 * max(np.percentile(fsum, 95), 25.0)))
    feats.extend([peak_idx_norm, active_frac])

    sum_denom = np.maximum(fsum, L1_SUM_FLOOR_PCT)[:, None]
    f_ratio = f_raw / sum_denom
    for c in range(5):
        feats.append(float(np.mean(f_ratio[:, c])))
        feats.append(float(np.mean(f_ratio[peak_mask, c])))
    feats.append(float(np.percentile(fsum, 90) / 500.0))

    f_sqrt = np.sqrt(f_raw / 100.0)
    for c in range(5):
        feats.append(float(np.mean(f_sqrt[:, c])))
        feats.append(float(np.percentile(f_sqrt[:, c], 90)))

    f_norm_mean = np.mean(f_norm, axis=0)
    for a, b, _ in FINGER_PAIRS:
        feats.append(float(peak_posture[a] - peak_posture[b]))
        feats.append(float(f_norm_mean[a] - f_norm_mean[b]))

    pitch_rad = np.deg2rad(X[:, 5])
    roll_rad = np.deg2rad(X[:, 6])
    for trig in (np.sin(pitch_rad), np.cos(pitch_rad), np.sin(roll_rad), np.cos(roll_rad)):
        feats.append(float(np.mean(trig)))
        feats.append(float(np.std(trig)))

    pu = _unwrap_deg(X[:, 5])
    ru = _unwrap_deg(X[:, 6])
    for u in (pu, ru):
        d = u - np.mean(u[:10])
        feats.extend([
            float(np.mean(d)), float(np.percentile(d, 10)),
            float(np.percentile(d, 90)), float(np.mean(d[-15:])),
        ])

    g_rms = np.sqrt(np.mean(X[:, 10:13] ** 2, axis=0))
    g_sum = float(np.sum(g_rms)) + 1e-6
    feats.extend([float(g_rms[0] / g_sum), float(g_rms[1] / g_sum), float(g_rms[2] / g_sum)])

    gyro_norm = np.linalg.norm(X[:, 10:13], axis=1)
    for sig in (pu, ru, gyro_norm, fsum / 5.0):
        lo, mid = _band_energy_ratios(sig)
        feats.extend([lo, mid])

    return np.asarray(feats, dtype=np.float64)


def extract_features(window, despike=True, mode="v1_raw"):
    """
    Extract feature vector from a (T, 13) sensor window.
    Modes:
      - 'v1_raw'  : 180 features
      - 'v1_plus' : 194 features (v1_raw + 14 inter-finger difference/ratio features)
      - 'v2'      : 272 features (v1_raw + 92 scale-invariant features)
    """
    X = _clean_and_resample(window)
    if despike:
        X = despike_window(X)
    else:
        X[:, :5] = np.clip(X[:, :5], 0.0, 100.0)

    v1 = _v1_raw_features(X)
    if mode == "v1_raw":
        out = v1
    elif mode == "v1_plus":
        out = np.concatenate([v1, _v1_plus_handshape_block(X)])
    elif mode == "v2":
        out = np.concatenate([v1, _v2_scale_invariant_block(X)])
    else:
        raise ValueError(f"Unknown feature mode: {mode}")

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def build_nn_sequence(window, despike=True):
    """
    Build clean (150, 20) float32 sequence for 1D-CNN / BiGRU:
      ch 0..4   : raw finger bends scaled to [0, 1]
      ch 5..9   : window peak-normalized fingers (scale-invariant handshape)
      ch 10..13 : sin(pitch), cos(pitch), sin(roll), cos(roll)
      ch 14..16 : wrist accel (ax, ay, az)
      ch 17..19 : wrist gyro (gx, gy, gz)
    """
    X = _clean_and_resample(window)
    if despike:
        X = despike_window(X)
    f_raw = np.clip(X[:, :5], 0.0, 100.0)
    f01 = f_raw / 100.0
    scale_win = max(float(np.percentile(f_raw, 95)), SCALE_FLOOR_PCT)
    f_norm = np.clip(f_raw / scale_win, 0.0, 1.5)

    pr = np.deg2rad(X[:, 5])
    rr = np.deg2rad(X[:, 6])
    ang = np.stack([np.sin(pr), np.cos(pr), np.sin(rr), np.cos(rr)], axis=1)

    seq = np.concatenate([f01, f_norm, ang, X[:, 7:10], X[:, 10:13]], axis=1)
    return np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def get_feature_names(mode="v1_raw"):
    """Human-readable feature names matching extract_features(..., mode=mode)."""
    names = []
    for col in COLS:
        for stat in ("mean", "std", "p10", "p50", "p90", "iqr80", "seg1", "seg2", "seg3", "delta"):
            names.append(f"raw_{col}_{stat}")
    for c in (0, 1, 2, 3, 4, 5, 6, 10, 11, 12):
        col = COLS[c]
        for stat in ("vel_abs_mean", "vel_std", "vel_abs_p95"):
            names.append(f"{col}_{stat}")
    names.append("acc_norm_med")
    for seg in ("seg1", "seg2", "seg3"):
        for ax in ("ux", "uy", "uz"):
            names.append(f"acc_{seg}_{ax}")
    for stat in ("mean", "std", "p95", "energy"):
        names.append(f"gyro_norm_{stat}")
    names.extend(["fsum_mean", "fsum_std", "fsum_p90", "fsum_range", "corr_pitch_roll", "corr_fsum_gyro"])

    if mode == "v1_raw":
        return names

    if mode == "v1_plus":
        for _, _, pname in V1_PLUS_PAIRS:
            names.extend([f"plus_{pname}_mean", f"plus_{pname}_p90"])
        names.extend(["plus_index_ratio_mean", "plus_index_ratio_p90"])
        return names

    for fn in FINGER_NAMES:
        for stat in ("mean", "p90", "std", "seg2", "seg3"):
            names.append(f"fnorm_{fn}_{stat}")
    for fn in FINGER_NAMES:
        names.append(f"fnorm_{fn}_peak_posture")
    names.extend(["peak_idx_norm", "active_frac"])
    for fn in FINGER_NAMES:
        names.extend([f"fratio_{fn}_mean", f"fratio_{fn}_peak"])
    names.append("active_sum_p90_norm")
    for fn in FINGER_NAMES:
        names.extend([f"fsqrt_{fn}_mean", f"fsqrt_{fn}_p90"])
    for _, _, pname in FINGER_PAIRS:
        names.extend([f"fdiff_{pname}_peak", f"fdiff_{pname}_mean"])
    for trig in ("sin_pitch", "cos_pitch", "sin_roll", "cos_roll"):
        names.extend([f"{trig}_mean", f"{trig}_std"])
    for ax in ("pitch_d", "roll_d"):
        for stat in ("mean", "p10", "p90", "end"):
            names.append(f"{ax}_{stat}")
    for ax in ("gx", "gy", "gz"):
        names.append(f"gyro_share_{ax}")
    for sig in ("pitch", "roll", "gyro_norm", "fmean"):
        names.extend([f"fft_{sig}_low", f"fft_{sig}_mid"])
    return names