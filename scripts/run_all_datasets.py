"""Pengolahan & audit menyeluruh seluruh 8 dataset e-nose menggunakan pustaka
DSP Python/Rust (enose_sps + enose_dsp) sesuai aturan audit SPEC.

Menghasilkan tabel CSV dan ringkasan JSON di folder results/:
  - dataset_inventory.csv
  - beef_time_audit.csv, beef_filter_tradeoff.csv, beef_cross_cut_filter.csv, beef_classification.csv
  - pork_audit.csv, pork_classification.csv
  - nh3h2_audit.csv, nh3h2_regression.csv
  - explosives_classification.csv, explosives_early_decision.csv
  - polymer_cycles.csv
  - staircase_classification.csv
  - calibration_audit.csv, calibration_silhouette.csv, calibration_classification.csv
  - fruit_all40_audit.csv, fruit_classification.csv
  - analysis_metrics.json
  - plot_cache.npz (data terhitung untuk scripts/make_figures.py)
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, silhouette_samples
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, LeaveOneOut, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from enose_sps import backend, dsp, loaders  # noqa: E402

RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)
BE = backend.get_backend("auto")  # Memakai Rust PyO3 bila tersedia


def eval_cv(X: np.ndarray, y: np.ndarray, cv, groups=None, clf_name: str = "knn", k: int = 5):
    accs = []
    f1s = []
    splits = cv.split(X, y, groups) if groups is not None else cv.split(X, y)
    for tr, te in splits:
        if clf_name == "knn":
            clf = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=min(k, len(tr))))
        elif clf_name == "lda":
            clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        elif clf_name == "rf":
            clf = RandomForestClassifier(n_estimators=150, random_state=42)
        else:
            raise ValueError(clf_name)
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, average="macro", zero_division=0))
    return float(np.mean(accs) * 100.0), float(np.std(accs) * 100.0), float(np.mean(f1s) * 100.0)


def extract_5_features_matrix(mat: np.ndarray, dt: float, n_base: int = 10) -> np.ndarray:
    """5 fitur e-nose per kanal (sesuai Modul Bab 5.1): mean, max_delta, min_delta, area, max_slope."""
    feats = []
    for c in range(mat.shape[1]):
        x = mat[:, c]
        xb = BE.baseline_correct(x, n_base, "difference")
        area = float(np.sum((xb[1:] + xb[:-1]) * 0.5) * dt) if len(xb) > 1 else 0.0
        slope = float(np.max(np.diff(xb) / dt)) if len(xb) > 1 else 0.0
        feats.extend([float(np.mean(x)), float(np.max(xb)), float(np.min(xb)), area, slope])
    return np.asarray(feats, dtype=np.float64)


def linear_detrend(x: np.ndarray) -> np.ndarray:
    n = len(x)
    t = np.arange(n, dtype=np.float64)
    t_c = t - t.mean()
    slope = float(np.dot(t_c, x - x.mean()) / np.dot(t_c, t_c))
    return x - (x.mean() + slope * t_c)


# ===========================================================================
# 1. BEEF CUTS (12 lembar, Ts = 60 s, 11 MQ)
# ===========================================================================
def analyze_beef(cache: dict) -> dict:
    print("[1/8] Mengolah dataset Beef cuts ...")
    recs = loaders.load_beef()
    time_rows = []
    cross_rows = []
    M_cross = 21
    h_cross = BE.moving_average_kernel(M_cross)
    pad = M_cross // 2

    for r in recs:
        mins = r.meta["minute"]
        dm = np.diff(mins)
        time_rows.append({
            "sheet_idx": r.meta["sheet_idx"],
            "sheet_name": r.meta["sheet_name"],
            "n_samples": len(mins),
            "n_channels": r.data.shape[1],
            "dt_min_min": float(dm.min()),
            "dt_max_min": float(dm.max()),
            "span_min": float(mins[-1] - mins[0]),
            "fs_hz": r.fs,
            "nyquist_cpm": 0.5,
            "n_missing": int(np.isnan(r.data).sum()),
        })
        mq135 = r.data[:, 0]  # MQ135
        y_val = BE.convolve(mq135, h_cross, "valid")
        x_int = mq135[pad:-pad]
        rough_x = float(np.std(np.diff(x_int)))
        rough_y = float(np.std(np.diff(y_val)))
        rms_diff = float(np.sqrt(np.mean((x_int - y_val) ** 2)))
        cross_rows.append({
            "sheet_idx": r.meta["sheet_idx"],
            "sheet_name": r.meta["sheet_name"],
            "roughness_raw": rough_x,
            "roughness_ma21": rough_y,
            "roughness_ratio": rough_y / rough_x,
            "rms_change": rms_diff,
        })

    pd.DataFrame(time_rows).to_csv(RES / "beef_time_audit.csv", index=False)
    df_cross = pd.DataFrame(cross_rows)
    df_cross.to_csv(RES / "beef_cross_cut_filter.csv", index=False)

    # Studi rinci trade-off filter pada 1.Inside-Outside kanal MQ135 (interior valid terpadan)
    x_io = recs[0].data[:, 0]
    x_tend = recs[3].data[:, 0]  # 4.Tenderloin MQ135 (untuk gambar Bab 2)
    trade_rows = []
    for M in [5, 11, 21, 51, 101]:
        h = BE.moving_average_kernel(M)
        p = M // 2
        y = BE.convolve(x_io, h, "valid")
        xi = x_io[p:-p]
        rr = float(np.std(np.diff(y)) / np.std(np.diff(xi)))
        rms = float(np.sqrt(np.mean((xi - y) ** 2)))
        snr = float(10.0 * np.log10(np.var(y) / max(np.var(xi - y), 1e-12)))
        # PSD pada interior yang sama (detrend linear, Hann, fs=1 sample/min)
        f_raw, P_raw = BE.periodogram(linear_detrend(xi), fs=1.0, win="hann", detrend=False)
        _, P_flt = BE.periodogram(linear_detrend(y), fs=1.0, win="hann", detrend=False)
        hf_mask = f_raw >= 0.05
        hf_atten_db = float(10.0 * np.log10(np.sum(P_flt[hf_mask]) / max(np.sum(P_raw[hf_mask]), 1e-30)))
        trade_rows.append({
            "filter": f"MA(M={M})",
            "window": M,
            "causal_delay_min": (M - 1) / 2.0,
            "interior_len": len(y),
            "roughness_ratio": round(rr, 5),
            "rms_change": round(rms, 5),
            "snr_est_db": round(snr, 2),
            "hf_power_change_db": round(hf_atten_db, 2),
        })
    # Tambah Gaussian sigma=10 dan Savitzky-Golay (21,3)
    hg = BE.gaussian_kernel(10.0)
    pg = len(hg) // 2
    yg = BE.convolve(x_io, hg, "valid")
    xg = x_io[pg:-pg]
    trade_rows.append({
        "filter": "Gaussian(sigma=10)",
        "window": len(hg),
        "causal_delay_min": (len(hg) - 1) / 2.0,
        "interior_len": len(yg),
        "roughness_ratio": round(float(np.std(np.diff(yg)) / np.std(np.diff(xg))), 5),
        "rms_change": round(float(np.sqrt(np.mean((xg - yg) ** 2))), 5),
        "snr_est_db": round(float(10.0 * np.log10(np.var(yg) / max(np.var(xg - yg), 1e-12))), 2),
        "hf_power_change_db": round(float(10.0 * np.log10(
            np.sum(BE.periodogram(linear_detrend(yg), 1.0, "hann", detrend=False)[1][
                BE.periodogram(linear_detrend(xg), 1.0, "hann", detrend=False)[0] >= 0.05])
            / max(np.sum(BE.periodogram(linear_detrend(xg), 1.0, "hann", detrend=False)[1][
                BE.periodogram(linear_detrend(xg), 1.0, "hann", detrend=False)[0] >= 0.05]), 1e-30)
        )), 2),
    })
    ysg = BE.savgol_filter(x_io, 21, 3, 0, 1.0)[10:-10]
    xsg = x_io[10:-10]
    trade_rows.append({
        "filter": "SavGol(w=21,p=3)",
        "window": 21,
        "causal_delay_min": 10.0,
        "interior_len": len(ysg),
        "roughness_ratio": round(float(np.std(np.diff(ysg)) / np.std(np.diff(xsg))), 5),
        "rms_change": round(float(np.sqrt(np.mean((xsg - ysg) ** 2))), 5),
        "snr_est_db": round(float(10.0 * np.log10(np.var(ysg) / max(np.var(xsg - ysg), 1e-12))), 2),
        "hf_power_change_db": round(float(10.0 * np.log10(
            np.sum(BE.periodogram(linear_detrend(ysg), 1.0, "hann", detrend=False)[1][
                BE.periodogram(linear_detrend(xsg), 1.0, "hann", detrend=False)[0] >= 0.05])
            / max(np.sum(BE.periodogram(linear_detrend(xsg), 1.0, "hann", detrend=False)[1][
                BE.periodogram(linear_detrend(xsg), 1.0, "hann", detrend=False)[0] >= 0.05]), 1e-30)
        )), 2),
    })
    pd.DataFrame(trade_rows).to_csv(RES / "beef_filter_tradeoff.csv", index=False)

    # Klasifikasi kualitas 4 kelas (MA 15 menit pada 11 kanal MQ):
    # Bandingkan Stratified 5-fold acak (kebocoran!) vs Leave-One-Cut-Out (jujur!)
    h15 = BE.moving_average_kernel(15)
    X_list, y_list, g_list, tvc_list = [], [], [], []
    for r in recs:
        filt = np.column_stack([BE.convolve(r.data[:, c], h15, "same") for c in range(r.data.shape[1])])
        # Ambil sampel tiap 5 menit (444 sampel/potongan -> 5328 total) agar representatif & cepat
        idx = np.arange(0, len(filt), 5)
        X_list.append(filt[idx])
        y_list.append(r.meta["quality_label"][idx])
        tvc_list.append(r.meta["tvc"][idx])
        g_list.append(np.full(len(idx), r.meta["sheet_idx"], dtype=int))
    X_all = np.vstack(X_list)
    y_all = np.concatenate(y_list)
    g_all = np.concatenate(g_list)
    tvc_all = np.concatenate(tvc_list)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    logo = LeaveOneGroupOut()
    cls_rows = []
    for scheme, cv, grp in [("Stratified-5fold (leaky)", skf, None), ("Leave-One-Cut-Out (valid)", logo, g_all)]:
        for model in ("knn", "lda"):
            acc, std, f1 = eval_cv(X_all, y_all, cv, groups=grp, clf_name=model, k=5)
            cls_rows.append({"scheme": scheme, "model": model.upper(), "acc_mean": round(acc, 2), "acc_std": round(std, 2), "macro_f1": round(f1, 2)})

    # Regresi TVC Leave-One-Cut-Out
    tvc_r2s, tvc_rmses = [], []
    for tr, te in logo.split(X_all, tvc_all, g_all):
        reg = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        reg.fit(X_all[tr], tvc_all[tr])
        p = reg.predict(X_all[te])
        tvc_r2s.append(r2_score(tvc_all[te], p))
        tvc_rmses.append(float(np.sqrt(mean_squared_error(tvc_all[te], p))))
    pd.DataFrame(cls_rows).to_csv(RES / "beef_classification.csv", index=False)

    # Simpan untuk figur
    cache["beef_tenderloin_mq135"] = x_tend
    cache["beef_io_mq135"] = x_io
    cache["beef_cross_ratios"] = df_cross["roughness_ratio"].to_numpy()
    cache["beef_tvc_io"] = recs[0].meta["tvc"]
    cache["beef_label_io"] = recs[0].meta["quality_label"]

    return {
        "n_sheets": len(recs),
        "n_samples_per_sheet": 2220,
        "median_roughness_ratio_ma21": round(float(df_cross["roughness_ratio"].median()), 4),
        "classification": cls_rows,
        "tvc_loco_r2_mean": round(float(np.mean(tvc_r2s)), 3),
        "tvc_loco_rmse_mean": round(float(np.mean(tvc_rmses)), 3),
    }


# ===========================================================================
# 2. PORK ADULTERATION (420 CSV, 7 komposisi, 8 MQ)
# ===========================================================================
def analyze_pork(cache: dict) -> dict:
    print("[2/8] Mengolah dataset Pork adulteration ...")
    recs = loaders.load_pork()

    audit_rows = []
    by_cls = {}
    for r in recs:
        by_cls.setdefault(r.label, []).append(r)
    for cls, group in sorted(by_cls.items()):
        lens = [r.data.shape[0] for r in group]
        diffs = np.concatenate([np.abs(np.diff(r.data[:, 0])) for r in group])
        nz = diffs[diffs > 0]
        audit_rows.append({
            "class": cls,
            "n_files": len(group),
            "n_rows_min": int(min(lens)),
            "n_rows_max": int(max(lens)),
            "mq2_mean": round(float(np.mean([r.data[:, 0].mean() for r in group])), 2),
            "mq2_zero_diff_frac": round(float(np.mean(diffs == 0)), 4),
            "mq2_median_nz_step": float(np.median(nz)) if len(nz) else 0.0,
        })
    pd.DataFrame(audit_rows).to_csv(RES / "pork_audit.csv", index=False)

    y = np.array([r.label for r in recs])
    reps = np.array([r.meta["rep"] for r in recs])
    rep_blocks = (reps - 1) // 12  # 5 blok ulangan berurutan untuk uji GroupKFold

    # Ekstraksi fitur: (A) mentah penuh, (B) SG(11,2) penuh, (C) dipotong seragam 60 sampel + SG(11,2), (D) DFT 12 bin/ch (60 sampel)
    X_raw_full, X_sg_full, X_sg_eq60, X_dft_eq60 = [], [], [], []
    for r in recs:
        mat = r.data  # (N, 8)
        X_raw_full.append(extract_5_features_matrix(mat, dt=2.0, n_base=5))
        sg = np.column_stack([BE.savgol_filter(mat[:, c], 11, 2, 0, 2.0) for c in range(8)])
        X_sg_full.append(extract_5_features_matrix(sg, dt=2.0, n_base=5))
        m60 = mat[:60]
        sg60 = np.column_stack([BE.savgol_filter(m60[:, c], 11, 2, 0, 2.0) for c in range(8)])
        X_sg_eq60.append(extract_5_features_matrix(sg60, dt=2.0, n_base=5))
        dft_f = []
        for c in range(8):
            xc = m60[:, c] - m60[:, c].mean()
            mag = np.abs(BE.fft(xc, 64))[:12]
            dft_f.extend(mag.tolist())
        X_dft_eq60.append(dft_f)

    X_raw_full = np.asarray(X_raw_full)
    X_sg_full = np.asarray(X_sg_full)
    X_sg_eq60 = np.asarray(X_sg_eq60)
    X_dft_eq60 = np.asarray(X_dft_eq60)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gkf = GroupKFold(n_splits=5)
    cls_rows = []
    for name, Xm, cv, grp in [
        ("Raw_full (60/120 rows)", X_raw_full, skf, None),
        ("SavGol(11,2)_full (60/120 rows)", X_sg_full, skf, None),
        ("SavGol(11,2)_equalized60 (Strat5)", X_sg_eq60, skf, None),
        ("SavGol(11,2)_equalized60 (RepBlock5)", X_sg_eq60, gkf, rep_blocks),
        ("DFT_12bin_equalized60 (Strat5)", X_dft_eq60, skf, None),
    ]:
        for model in ("knn", "lda"):
            acc, std, f1 = eval_cv(Xm, y, cv, groups=grp, clf_name=model, k=5)
            cls_rows.append({"variant": name, "model": model.upper(), "acc_mean": round(acc, 2), "acc_std": round(std, 2), "macro_f1": round(f1, 2)})
    pd.DataFrame(cls_rows).to_csv(RES / "pork_classification.csv", index=False)

    # PCA untuk figur
    pca_raw = PCA(n_components=2).fit(StandardScaler().fit_transform(X_raw_full))
    Z_raw = pca_raw.transform(StandardScaler().fit_transform(X_raw_full))
    pca_sg = PCA(n_components=2).fit(StandardScaler().fit_transform(X_sg_eq60))
    Z_sg = pca_sg.transform(StandardScaler().fit_transform(X_sg_eq60))
    cache["pork_sample_mq2"] = recs[0].data[:, 0]
    cache["pork_pca_raw"] = Z_raw
    cache["pork_pca_raw_var"] = pca_raw.explained_variance_ratio_
    cache["pork_pca_sg60"] = Z_sg
    cache["pork_pca_sg60_var"] = pca_sg.explained_variance_ratio_
    cache["pork_labels"] = y

    return {
        "n_files": len(recs),
        "length_discrepancy": "S010 and S090 have 120 rows; other 5 classes have 60 rows",
        "classification": cls_rows,
    }


# ===========================================================================
# 3. NH3/H2 MIXTURE (35 campuran x 1501, regresi LOO, pertahankan duplikat & (180,2))
# ===========================================================================
def analyze_nh3h2(cache: dict) -> dict:
    print("[3/8] Mengolah dataset NH3/H2 mixture ...")
    csv_path = loaders.DEFAULT_DATA_ROOT / "NH3H2 Gas mixture dataset for Electronic Nose system" / "Private Dataset mix NH3H2.csv"
    df_raw = pd.read_csv(csv_path)
    total_rows = len(df_raw)
    total_missing = int(df_raw.isna().sum().sum())
    total_dups = int(df_raw.duplicated().sum())

    recs = loaders.load_nh3h2()
    audit_rows = []
    X_feat = []
    Y_conc = []
    for r in recs:
        # SG(21,2) + log(1 + max_delta) + area (per Modul Bab 5.3)
        fvec = []
        for c in range(r.data.shape[1]):
            s = BE.savgol_filter(r.data[:, c], 21, 2, 0, 1.0)
            sb = BE.baseline_correct(s, 30, "difference")
            peak = float(np.max(np.abs(sb)))
            area = float(np.sum((sb[1:] + sb[:-1]) * 0.5))
            ss_val = float(np.mean(sb[-150:]))
            fvec.extend([np.log1p(peak), area / 1500.0, ss_val])
        X_feat.append(fvec)
        Y_conc.append([r.meta["gas_a"], r.meta["gas_b"]])
        audit_rows.append({
            "mix_id": r.meta["mix_id"],
            "gas_a_nh3": r.meta["gas_a"],
            "gas_b_h2": r.meta["gas_b"],
            "n_rows": r.data.shape[0],
            "n_duplicates_in_group": r.meta["n_duplicates_in_group"],
            "note": "retained_verbatim_no_autocorrect" if (r.meta["gas_a"] == 180 and r.meta["gas_b"] == 2) else "",
        })
    pd.DataFrame(audit_rows).to_csv(RES / "nh3h2_audit.csv", index=False)

    X_feat = np.asarray(X_feat)
    Y_conc = np.asarray(Y_conc)

    # Leave-One-Out Ridge regression (optimal alpha dipilih via LOO grid transparan)
    loo = LeaveOneOut()
    best_alpha, best_r2, best_pred = 1.0, -1e9, None
    for alpha in [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]:
        preds = np.zeros_like(Y_conc)
        for tr, te in loo.split(X_feat):
            m = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            m.fit(X_feat[tr], Y_conc[tr])
            preds[te] = m.predict(X_feat[te])
        score = 0.5 * (r2_score(Y_conc[:, 0], preds[:, 0]) + r2_score(Y_conc[:, 1], preds[:, 1]))
        if score > best_r2:
            best_r2, best_alpha, best_pred = score, alpha, preds

    r2_a = float(r2_score(Y_conc[:, 0], best_pred[:, 0]))
    r2_b = float(r2_score(Y_conc[:, 1], best_pred[:, 1]))
    rmse_a = float(np.sqrt(mean_squared_error(Y_conc[:, 0], best_pred[:, 0])))
    rmse_b = float(np.sqrt(mean_squared_error(Y_conc[:, 1], best_pred[:, 1])))
    mae_a = float(mean_absolute_error(Y_conc[:, 0], best_pred[:, 0]))
    mae_b = float(mean_absolute_error(Y_conc[:, 1], best_pred[:, 1]))

    # Uji ketahanan terhadap derau sintetis (+5% std) pada LOO
    rng = np.random.default_rng(7)
    X_noisy = X_feat + 0.05 * np.std(X_feat, axis=0) * rng.standard_normal(X_feat.shape)
    preds_n = np.zeros_like(Y_conc)
    for tr, te in loo.split(X_noisy):
        m = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha))
        m.fit(X_noisy[tr], Y_conc[tr])
        preds_n[te] = m.predict(X_noisy[te])
    r2_a_n = float(r2_score(Y_conc[:, 0], preds_n[:, 0]))
    r2_b_n = float(r2_score(Y_conc[:, 1], preds_n[:, 1]))

    reg_df = pd.DataFrame({
        "mix_id": [r.meta["mix_id"] for r in recs],
        "true_nh3": Y_conc[:, 0],
        "pred_nh3": np.round(best_pred[:, 0], 3),
        "true_h2": Y_conc[:, 1],
        "pred_h2": np.round(best_pred[:, 1], 3),
    })
    reg_df.to_csv(RES / "nh3h2_regression.csv", index=False)

    cache["nh3_true"] = Y_conc
    cache["nh3_pred"] = best_pred
    cache["nh3_sample"] = recs[15].data  # campuran representatif

    return {
        "total_rows": total_rows,
        "missing_cells": total_missing,
        "duplicate_rows_preserved": total_dups,
        "n_mixtures": len(recs),
        "rows_per_mixture": 1501,
        "retained_pair_180_2": True,
        "ridge_alpha": best_alpha,
        "loo_r2_nh3": round(r2_a, 4),
        "loo_r2_h2": round(r2_b, 4),
        "loo_rmse_nh3": round(rmse_a, 2),
        "loo_rmse_h2": round(rmse_b, 2),
        "loo_mae_nh3": round(mae_a, 2),
        "loo_mae_h2": round(mae_b, 2),
        "noisy5pct_r2_nh3": round(r2_a_n, 4),
        "noisy5pct_r2_h2": round(r2_b_n, 4),
    }


# ===========================================================================
# 4. MIXED EXPLOSIVES (420 x 6 MOX x 300 s, biner)
# ===========================================================================
def analyze_explosives(cache: dict) -> dict:
    print("[4/8] Mengolah dataset Mixed explosives ...")
    recs = loaders.load_explosives()
    y = np.array([1 if r.label == "Explosives" else 0 for r in recs])

    # Uji pergeseran puncak kausal vs filtfilt (Butterworth orde 4, fc=0.03 Hz)
    b, a = BE.butter(4, 0.03, fs=1.0, kind="lowpass")
    shifts_causal, shifts_ff = [], []
    X_sg_time, X_ff_time = [], []
    X_dft_bins = {K: [] for K in [4, 8, 16, 32, 64]}
    example_idx = 3  # sampel Explosives pertama

    for idx, r in enumerate(recs):
        # Cek pergeseran puncak pada MOX4 (indeks 3)
        raw_m4 = BE.baseline_correct(r.data[:, 3], 10, "difference")
        c_m4 = BE.lfilter(b, a, raw_m4)
        f_m4 = BE.filtfilt(b, a, raw_m4)
        tp_raw = int(np.argmax(np.abs(raw_m4)))
        tp_c = int(np.argmax(np.abs(c_m4)))
        tp_f = int(np.argmax(np.abs(f_m4)))
        shifts_causal.append(tp_c - tp_raw)
        shifts_ff.append(tp_f - tp_raw)
        if idx == example_idx:
            cache["exp_mox4_raw"] = raw_m4
            cache["exp_mox4_causal"] = c_m4
            cache["exp_mox4_filtfilt"] = f_m4

        # Fitur SG(15,2) waktu & filtfilt waktu
        sg_mat = np.column_stack([BE.savgol_filter(r.data[:, c], 15, 2, 0, 1.0) for c in range(6)])
        ff_mat = np.column_stack([BE.filtfilt(b, a, r.data[:, c]) for c in range(6)])
        X_sg_time.append(extract_5_features_matrix(sg_mat, dt=1.0, n_base=10))
        X_ff_time.append(extract_5_features_matrix(ff_mat, dt=1.0, n_base=10))

        # Fitur bin DFT per kanal
        mags = [np.abs(BE.fft(r.data[:, c] - r.data[:, c].mean(), 512)) for c in range(6)]
        for K in X_dft_bins:
            X_dft_bins[K].append(np.concatenate([m[:K] for m in mags]))

    X_sg_time = np.asarray(X_sg_time)
    X_ff_time = np.asarray(X_ff_time)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cls_rows = []
    for name, Xm in [
        ("SG_time_5feat_per_ch", X_sg_time),
        ("Butter4_filtfilt_5feat_per_ch", X_ff_time),
        *[(f"DFT_{K}bins_per_ch", np.asarray(X_dft_bins[K])) for K in [4, 8, 16, 32, 64]],
    ]:
        for model in ("knn", "lda"):
            acc, std, f1 = eval_cv(Xm, y, skf, clf_name=model, k=5)
            cls_rows.append({"features": name, "model": model.upper(), "acc_mean": round(acc, 2), "acc_std": round(std, 2), "macro_f1": round(f1, 2)})
    pd.DataFrame(cls_rows).to_csv(RES / "explosives_classification.csv", index=False)

    # Kurva keputusan dini (T = 30..300 s) + kompensasi dinamik orde-1 (tau = 6 s)
    early_rows = []
    tau = 6.0
    for T in [30, 60, 90, 120, 180, 240, 300]:
        Xw_raw, Xw_comp = [], []
        for r in recs:
            sub = r.data[:T, :]
            Xw_raw.append(extract_5_features_matrix(sub, dt=1.0, n_base=5))
            # Kompensasi dinamik: y_comp = y + tau * dy/dt (turunan Savitzky-Golay)
            w_sg = min(11, T if T % 2 == 1 else T - 1)
            comp = np.column_stack([
                sub[:, c] + tau * BE.savgol_filter(sub[:, c], w_sg, 2, 1, 1.0)
                for c in range(6)
            ])
            Xw_comp.append(extract_5_features_matrix(comp, dt=1.0, n_base=5))
        acc_r, std_r, _ = eval_cv(np.asarray(Xw_raw), y, skf, clf_name="knn", k=5)
        acc_c, std_c, _ = eval_cv(np.asarray(Xw_comp), y, skf, clf_name="knn", k=5)
        early_rows.append({
            "horizon_s": T,
            "raw_knn_acc": round(acc_r, 2),
            "raw_knn_std": round(std_r, 2),
            "dyncomp_knn_acc": round(acc_c, 2),
            "dyncomp_knn_std": round(std_c, 2),
        })
    pd.DataFrame(early_rows).to_csv(RES / "explosives_early_decision.csv", index=False)

    return {
        "n_samples": len(recs),
        "n_explosives": int(y.sum()),
        "n_no_explosives": int((1 - y).sum()),
        "median_causal_peak_shift_s": float(np.median(shifts_causal)),
        "median_filtfilt_peak_shift_s": float(np.median(shifts_ff)),
        "classification": cls_rows,
        "early_decision": early_rows,
    }


# ===========================================================================
# 5. POLYMER VAPOUR ARRAY (3800 x 56, Ts = 30 s, 47 siklus)
# ===========================================================================
def analyze_polymer(cache: dict) -> dict:
    print("[5/8] Mengolah dataset Polymer vapour array ...")
    rec = loaders.load_polymer()[0]
    s1 = rec.data[:, 0]  # IDA1_Sensor1
    t_h = rec.time / 3600.0

    # Turunan beda pusat vs Savitzky-Golay (w=9, p=2, d=1, dt=30 s)
    d_central = np.gradient(s1, 30.0)
    d_sg = BE.savgol_filter(s1, 9, 2, 1, 30.0)

    # Deteksi siklus 80-sampel & korelasi silang ternormalisasi (matched filter)
    # Templat diambil dari siklus ke-9 (indeks 640..720, amplitudo jelas)
    tpl = s1[640:720] - np.mean(s1[640:720])
    sig = s1 - np.mean(s1)
    xc = BE.xcorr(sig, tpl)
    # Normalisasi lokal sliding energy untuk korelasi silang ternormalisasi
    lags = np.arange(-(len(tpl) - 1), len(sig))
    # Ambil indeks mulai t >= 0 (lag 0..N-80)
    valid_mask = (lags >= 0) & (lags <= len(sig) - len(tpl))
    xc_valid = xc[valid_mask]
    win_energy = np.array([np.linalg.norm(s1[i:i + len(tpl)] - np.mean(s1[i:i + len(tpl)])) for i in range(len(xc_valid))])
    ncc = xc_valid / np.maximum(win_energy * np.linalg.norm(tpl), 1e-12)

    # Ringkasan 47 siklus penuh (80 sampel = 40 menit per siklus)
    n_cycles = rec.data.shape[0] // 80
    cyc_rows = []
    for k in range(n_cycles):
        seg = rec.data[k * 80:(k + 1) * 80, :]
        # Relatif terhadap 5 sampel awal siklus
        r0 = np.mean(seg[:5, :], axis=0)
        rel = (seg - r0) / np.where(np.abs(r0) > 1e-9, r0, 1.0)
        peak_s1 = float(np.max(np.abs(rel[:, 0])))
        mean_peak_all = float(np.mean(np.max(np.abs(rel), axis=0)))
        area_s1 = float(np.sum(np.abs(rel[:, 0])) * 30.0)
        onset_local = int(np.argmax(d_sg[k * 80:k * 80 + 40]))
        cyc_rows.append({
            "cycle": k + 1,
            "start_hour": round(k * 80 * 30.0 / 3600.0, 3),
            "onset_sample": k * 80 + onset_local,
            "ida1_s1_peak_rel": round(peak_s1, 5),
            "array_mean_peak_rel": round(mean_peak_all, 5),
            "ida1_s1_area_s": round(area_s1, 3),
            "ncc_at_start": round(float(ncc[k * 80]) if k * 80 < len(ncc) else 0.0, 4),
        })
    df_cyc = pd.DataFrame(cyc_rows)
    df_cyc.to_csv(RES / "polymer_cycles.csv", index=False)

    # STFT (nperseg=128, noverlap=96, fs=1/30 Hz)
    f_stft, t_stft, Z_stft = BE.stft(s1 - s1.mean(), fs=1.0 / 30.0, win="hann", nperseg=128, noverlap=96)

    cache["poly_t_h"] = t_h
    cache["poly_s1"] = s1
    cache["poly_d_central"] = d_central
    cache["poly_d_sg"] = d_sg
    cache["poly_ncc"] = ncc
    cache["poly_stft_f"] = f_stft
    cache["poly_stft_t_h"] = t_stft / 3600.0
    cache["poly_stft_mag"] = np.abs(Z_stft)

    return {
        "n_samples": rec.data.shape[0],
        "n_channels": rec.data.shape[1],
        "duration_hours": round(rec.data.shape[0] * 30.0 / 3600.0, 2),
        "n_full_cycles": n_cycles,
        "noise_reduction_deriv_ratio": round(float(np.std(d_sg) / np.std(d_central)), 3),
        "median_cycle_ncc": round(float(df_cyc["ncc_at_start"].median()), 3),
        "max_ida1_s1_rel_response": round(float(df_cyc["ida1_s1_peak_rel"].max()), 4),
    }


# ===========================================================================
# 6. STAIRCASE THERMAL MODULATION OB (99 x 30 MOS x 15 tegangan pemanas)
# ===========================================================================
def analyze_staircase(cache: dict) -> dict:
    print("[6/8] Mengolah dataset Staircase thermal modulation OB ...")
    recs = loaders.load_staircase()
    y = np.array([r.meta["odor_class"] for r in recs])

    X_raw, X_deriv, X_dft, X_comb = [], [], [], []
    for r in recs:
        mat = r.data  # (15, 30) sepanjang tegangan 2.6..5.4 V, dV=0.2 V
        raw_v = mat.T.ravel()  # 450-D
        der_mat = np.column_stack([BE.savgol_filter(mat[:, c], 5, 2, 1, 0.2) for c in range(30)])
        der_v = der_mat.T.ravel()  # 450-D
        dft_v = np.concatenate([np.abs(BE.fft(mat[:, c] - mat[:, c].mean(), 15))[:8] for c in range(30)])  # 240-D
        X_raw.append(raw_v)
        X_deriv.append(der_v)
        X_dft.append(dft_v)
        X_comb.append(np.concatenate([raw_v, der_v]))

    X_raw = np.asarray(X_raw)
    X_deriv = np.asarray(X_deriv)
    X_dft = np.asarray(X_dft)
    X_comb = np.asarray(X_comb)

    # Stratified 9-fold (tepat 1 ulangan per bau per lipatan uji)
    skf9 = StratifiedKFold(n_splits=9, shuffle=True, random_state=42)
    cls_rows = []
    for name, Xm in [
        ("Raw_450D (voltage profile)", X_raw),
        ("SavGol_dR_dV_450D (w=5,p=2)", X_deriv),
        ("Voltage_DFT_240D (8 bins/ch)", X_dft),
        ("Combined_Raw+dR_dV_900D", X_comb),
    ]:
        for model in ("knn", "lda"):
            acc, std, f1 = eval_cv(Xm, y, skf9, clf_name=model, k=3)
            cls_rows.append({"representation": name, "model": model.upper(), "acc_mean": round(acc, 2), "acc_std": round(std, 2), "macro_f1": round(f1, 2)})
    pd.DataFrame(cls_rows).to_csv(RES / "staircase_classification.csv", index=False)

    cache["ob_voltages"] = recs[0].time
    cache["ob_sample"] = recs[0].data[:, :6]
    cache["ob_sample_deriv"] = np.column_stack([BE.savgol_filter(recs[0].data[:, c], 5, 2, 1, 0.2) for c in range(6)])

    return {
        "n_samples": len(recs),
        "n_classes": 11,
        "replicates_per_class": 9,
        "axis": "heater_voltage_2.6_to_5.4V_step_0.2V",
        "classification": cls_rows,
    }


# ===========================================================================
# 7. CALIBRATION CHEMICALS (419 TXT, 2 batch, 14 bahan kimia, drift & silhouette)
# ===========================================================================
def analyze_calibration(cache: dict) -> dict:
    print("[7/8] Mengolah dataset Calibration chemicals (419 berkas, 2 batch) ...")
    recs = loaders.load_calibration()

    audit_rows = []
    for r in recs:
        audit_rows.append({
            "name": r.name,
            "batch": r.meta["batch"],
            "chemical": r.label,
            "conc_ppm": r.meta["conc_ppm"],
            "n_samples": r.data.shape[0],
            "count_lt_neg1000": r.meta["count_lt_neg1000"],
            "frac_lt_neg1000": round(r.meta["frac_lt_neg1000"], 6),
            "sah_repeated_frac": round(r.meta["sah_frac"], 4),
            "filename_quirk": r.meta["filename_quirk"],
            "invalid_gt1pct": r.meta["invalid"],
        })
    df_aud = pd.DataFrame(audit_rows)
    df_aud.to_csv(RES / "calibration_audit.csv", index=False)

    n_total = len(recs)
    n_invalid = int(df_aud["invalid_gt1pct"].sum())
    n_dropout = int(((df_aud["count_lt_neg1000"] > 0) & (~df_aud["invalid_gt1pct"])).sum())
    mean_sah = float(df_aud["sah_repeated_frac"].mean())

    # Simpan contoh dropout impulsif & contoh sample-and-hold untuk figur
    dropout_candidates = [r for r in recs if (not r.meta["invalid"]) and r.meta["count_lt_neg1000"] >= 10]
    if dropout_candidates:
        drec = dropout_candidates[0]
        # Cari kanal dengan nilai <-1000 terbanyak
        c_best = int(np.argmax(np.sum(drec.data < -1000, axis=0)))
        cache["cal_dropout_raw"] = drec.data[:, c_best]
        cache["cal_dropout_ch"] = f"{drec.name}:{drec.channels[c_best]}"
    clean_b1 = [r for r in recs if r.meta["batch"] == "batch1_Dec2021" and not r.meta["invalid"]]
    cache["cal_sah_g01"] = clean_b1[0].data[:300, :3]  # 300 s baseline, 3 kanal

    # Ekstrak fitur pada 413 berkas valid (Raw vs Hampel(k=4, 3sigma) + SG(15, 2))
    valid_recs = [r for r in recs if not r.meta["invalid"]]
    X_raw_list, X_clean_list, y_chem, batches, concs = [], [], [], [], []
    for r in valid_recs:
        # Gunakan 39 kanal gas -> 5 fitur/kanal = 195 dimensi
        X_raw_list.append(extract_5_features_matrix(r.data, dt=1.0, n_base=30))
        cln = np.empty_like(r.data)
        for c in range(r.data.shape[1]):
            h_sig = BE.hampel(r.data[:, c], 4, 3.0)
            cln[:, c] = BE.savgol_filter(h_sig, 15, 2, 0, 1.0)
        X_clean_list.append(extract_5_features_matrix(cln, dt=1.0, n_base=30))
        y_chem.append(r.label)
        batches.append(r.meta["batch"])
        concs.append(r.meta["conc_ppm"])

    X_raw = np.asarray(X_raw_list)
    X_clean = np.asarray(X_clean_list)
    y_chem = np.asarray(y_chem)
    batches = np.asarray(batches)

    b1 = batches == "batch1_Dec2021"
    b2 = batches == "batch2_Apr2022"
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    cls_rows = []
    for tag, Xm in [("Batch1_Raw_5fold", X_raw[b1]), ("Batch1_Hampel+SG_5fold", X_clean[b1])]:
        for model in ("knn", "lda"):
            acc, std, f1 = eval_cv(Xm, y_chem[b1], skf, clf_name=model, k=5)
            cls_rows.append({"experiment": tag, "model": model.upper(), "acc_mean": round(acc, 2), "acc_std": round(std, 2), "macro_f1": round(f1, 2)})

    # Transfer lintas batch (Latih Batch 1 -> Uji Batch 2) TANPA koreksi drift
    for model, clf in [
        ("KNN", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))),
        ("LDA", make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))),
    ]:
        clf.fit(X_clean[b1], y_chem[b1])
        pred = clf.predict(X_clean[b2])
        cls_rows.append({
            "experiment": "CrossBatch_B1_to_B2_uncorrected",
            "model": model,
            "acc_mean": round(float(accuracy_score(y_chem[b2], pred) * 100.0), 2),
            "acc_std": 0.0,
            "macro_f1": round(float(f1_score(y_chem[b2], pred, average="macro", zero_division=0) * 100.0), 2),
        })

    # Koefisien Silhouette antar-batch per bahan kimia (Eq. 5.1) di ruang fitur terstandar
    Z_all = StandardScaler().fit_transform(X_clean)
    sil_rows = []
    for chem in sorted(set(y_chem)):
        m = y_chem == chem
        b_lbl = (batches[m] == "batch2_Apr2022").astype(int)
        if len(np.unique(b_lbl)) == 2:
            s_vals = silhouette_samples(Z_all[m], b_lbl)
            sil_rows.append({
                "chemical": chem,
                "n_batch1": int(np.sum(b_lbl == 0)),
                "n_batch2": int(np.sum(b_lbl == 1)),
                "silhouette_interbatch": round(float(np.mean(s_vals)), 4),
            })
    df_sil = pd.DataFrame(sil_rows).sort_values("silhouette_interbatch", ascending=True).reset_index(drop=True)
    df_sil.to_csv(RES / "calibration_silhouette.csv", index=False)

    # Kompensasi drift berbasis gas acuan (menggeser rata-rata fitur Batch 2 dengan offset/skala gas acuan)
    low_drift_chem = df_sil.iloc[0]["chemical"]
    high_drift_chem = df_sil.iloc[-1]["chemical"]
    for ref_tag, ref_chem in [("LowestDriftRef", low_drift_chem), ("HighestDriftRef", high_drift_chem)]:
        m1 = b1 & (y_chem == ref_chem)
        m2 = b2 & (y_chem == ref_chem)
        # Koreksi pergeseran aditif (mean shift) pada ruang fitur terstandar berbasis gas acuan
        mu1 = X_clean[m1].mean(axis=0)
        mu2 = X_clean[m2].mean(axis=0)
        X_b2_corr = X_clean[b2] + (mu1 - mu2)
        # Uji pada 13 bahan kimia SELAIN gas acuan (evaluasi bebas kebocoran!)
        eval_mask = y_chem[b2] != ref_chem
        clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        clf.fit(X_clean[b1], y_chem[b1])
        pred_c = clf.predict(X_b2_corr[eval_mask])
        cls_rows.append({
            "experiment": f"CrossBatch_DriftComp_{ref_tag}({ref_chem})",
            "model": "LDA",
            "acc_mean": round(float(accuracy_score(y_chem[b2][eval_mask], pred_c) * 100.0), 2),
            "acc_std": 0.0,
            "macro_f1": round(float(f1_score(y_chem[b2][eval_mask], pred_c, average="macro", zero_division=0) * 100.0), 2),
        })

    pd.DataFrame(cls_rows).to_csv(RES / "calibration_classification.csv", index=False)

    # PCA 2D lintas batch (untuk figur)
    pca_cal = PCA(n_components=2).fit(Z_all)
    cache["cal_pca_xy"] = pca_cal.transform(Z_all)
    cache["cal_pca_var"] = pca_cal.explained_variance_ratio_
    cache["cal_pca_chem"] = y_chem
    cache["cal_pca_batch"] = batches

    return {
        "n_files_total": n_total,
        "n_invalid_gt1pct": n_invalid,
        "n_dropout_le1pct": n_dropout,
        "n_valid_analyzed": len(valid_recs),
        "mean_sah_repeated_frac": round(mean_sah, 4),
        "lowest_drift_chemical": low_drift_chem,
        "lowest_drift_silhouette": float(df_sil.iloc[0]["silhouette_interbatch"]),
        "highest_drift_chemical": high_drift_chem,
        "highest_drift_silhouette": float(df_sil.iloc[-1]["silhouette_interbatch"]),
        "classification": cls_rows,
    }


# ===========================================================================
# 8. FRUIT / VEGETABLE QUALITY (40 CSV, 18.174 baris, audit timestamp & fusi multimodal)
# ===========================================================================
def analyze_fruit(cache: dict) -> dict:
    print("[8/8] Mengolah dataset Fruit/Vegetable quality (40 CSV) ...")
    tables = loaders.load_fruit_raw_tables()
    aud_rows = []
    by_comm: dict[str, dict[str, pd.DataFrame]] = {}
    apple_mq135_dt = None

    for item in tables:
        df = item["df"]
        comm, sens, cat = item["commodity"], item["sensor"], item["category"]
        by_comm.setdefault(comm, {})[sens] = df
        # Audit selisih timestamp mentah antar baris & per objek
        ts_raw = df["timestamp"].sort_values()
        dt_raw = ts_raw.diff().dt.total_seconds().dropna().to_numpy()
        obj_dts = []
        n_sessions = 0
        for _, g in df.groupby("object_id"):
            gs = g["timestamp"].sort_values()
            d = gs.diff().dt.total_seconds().dropna().to_numpy()
            if len(d):
                obj_dts.append(d)
                n_sessions += 1 + int(np.sum(d > 3600.0))
            else:
                n_sessions += 1
        dt_obj = np.concatenate(obj_dts) if obj_dts else np.array([0.0])
        if comm == "Apple" and sens == "mq135":
            apple_mq135_dt = df["timestamp"].diff().dt.total_seconds().dropna().to_numpy()
        aud_rows.append({
            "category": cat,
            "commodity": comm,
            "sensor": sens,
            "label_col": item.get("label_col", "label"),
            "n_rows": len(df),
            "n_objects": int(df["object_id"].nunique()),
            "n_sessions_gap1h": n_sessions,
            "labels": ";".join(f"{k}:{v}" for k, v in sorted(df["label"].value_counts().items())),
            "dt_raw_min_s": round(float(dt_raw.min()), 1) if len(dt_raw) else 0.0,
            "dt_raw_median_s": round(float(np.median(dt_raw)), 1) if len(dt_raw) else 0.0,
            "dt_raw_max_s": round(float(dt_raw.max()), 1) if len(dt_raw) else 0.0,
            "dt_obj_median_s": round(float(np.median(dt_obj)), 1),
            "dt_obj_max_s": round(float(dt_obj.max()), 1),
        })
    df_aud = pd.DataFrame(aud_rows)
    df_aud.to_csv(RES / "fruit_all40_audit.csv", index=False)

    # Fusi multimodal (Gas MQ4, MQ135, TGS2602 + 6 kanal NIR AS7263) per (komoditas, object_id)
    # Mencocokkan tiap pembacaan NIR dengan pembacaan gas OBJEK YANG SAMA terdekat (<= 30 menit, TANPA interpolasi lintas objek)
    fused_rows = []
    for comm, smap in sorted(by_comm.items()):
        if not {"as7263", "mq4", "mq135", "tgs2602"}.issubset(smap.keys()):
            continue
        nir_df = smap["as7263"]
        gas_dfs = {s: smap[s] for s in ("mq4", "mq135", "tgs2602")}
        for obj_id, ngrp in nir_df.groupby("object_id"):
            g_obj = {s: d[d["object_id"] == obj_id].sort_values("timestamp") for s, d in gas_dfs.items()}
            for _, row in ngrp.iterrows():
                if row["label"] not in ("Unripe", "Ripe", "Rotten"):
                    continue
                t = row["timestamp"]
                vals = {f"NIR_ch{i}": float(row[f"NIR_ch{i}"]) for i in range(1, 7)}
                ok = True
                for s in ("mq4", "mq135", "tgs2602"):
                    gd = g_obj[s]
                    if gd.empty:
                        ok = False
                        break
                    dt_sec = np.abs((gd["timestamp"] - t).dt.total_seconds().to_numpy())
                    # Ambil semua sampel gas objek sama dalam jendela +-1800 s (30 menit)
                    win = dt_sec <= 1800.0
                    col = s.upper()
                    if np.any(win):
                        vals[f"{col}_mean"] = float(gd.loc[win, col].mean())
                        vals[f"{col}_std"] = float(gd.loc[win, col].std(ddof=0))
                    else:
                        ok = False
                        break
                if ok and not any(np.isnan(v) for v in vals.values()):
                    vals["commodity"] = comm
                    vals["object_id"] = f"{comm}_{obj_id}"
                    vals["label"] = row["label"]
                    fused_rows.append(vals)

    df_fused = pd.DataFrame(fused_rows)
    gas_cols = ["MQ4_mean", "MQ4_std", "MQ135_mean", "MQ135_std", "TGS2602_mean", "TGS2602_std"]
    nir_cols = [f"NIR_ch{i}" for i in range(1, 7)]
    y_fr = df_fused["label"].to_numpy()
    grp_fr = df_fused["object_id"].to_numpy()
    gkf = GroupKFold(n_splits=5)

    cls_rows = []
    for mod_name, cols in [("Gas_only (3 MOS)", gas_cols), ("NIR_only (6 ch AS7263)", nir_cols), ("Fused_Gas+NIR (12 feat)", gas_cols + nir_cols)]:
        Xm = df_fused[cols].to_numpy(dtype=np.float64)
        for model in ("knn", "lda", "rf"):
            acc, std, f1 = eval_cv(Xm, y_fr, gkf, groups=grp_fr, clf_name=model, k=5)
            cls_rows.append({"modality": mod_name, "model": model.upper(), "acc_mean": round(acc, 2), "acc_std": round(std, 2), "macro_f1": round(f1, 2)})
    pd.DataFrame(cls_rows).to_csv(RES / "fruit_classification.csv", index=False)

    if apple_mq135_dt is not None:
        cache["fruit_apple_mq135_dt"] = apple_mq135_dt

    return {
        "n_csv_files": len(tables),
        "total_rows": int(df_aud["n_rows"].sum()),
        "n_commodities": int(df_aud["commodity"].nunique()),
        "apple_mq135_dt_min_s": float(np.min(apple_mq135_dt)) if apple_mq135_dt is not None else 0.0,
        "apple_mq135_dt_median_s": float(np.median(apple_mq135_dt)) if apple_mq135_dt is not None else 0.0,
        "apple_mq135_dt_max_s": float(np.max(apple_mq135_dt)) if apple_mq135_dt is not None else 0.0,
        "n_fused_aligned_samples": len(df_fused),
        "n_fused_objects": int(df_fused["object_id"].nunique()),
        "classification": cls_rows,
    }


def main():
    cache: dict = {}
    metrics = {
        "backend_used": "rust_pyo3" if backend.HAS_RUST_PYO3 else "python_numpy",
        "beef": analyze_beef(cache),
        "pork": analyze_pork(cache),
        "nh3h2": analyze_nh3h2(cache),
        "explosives": analyze_explosives(cache),
        "polymer": analyze_polymer(cache),
        "staircase": analyze_staircase(cache),
        "calibration": analyze_calibration(cache),
        "fruit": analyze_fruit(cache),
    }

    # Ringkasan inventaris 8 dataset
    inv = [
        {"dataset": "1. Beef cuts", "recordings": 12, "channels": 11, "median_N": 2220, "axis_sampling": "Ts = 60 s (1/60 Hz)", "audit_status": "Seragam; dilarang gabung lembar untuk FFT; wajib Leave-One-Cut-Out"},
        {"dataset": "2. Pork adulteration", "recordings": 420, "channels": "8 MQ (+2 env)", "median_N": 60, "axis_sampling": "Ts = 2 s (0.5 Hz)", "audit_status": "Kuantisasi ADC kasar; S010 & S090 panjang 120 baris (lainnya 60)"},
        {"dataset": "3. NH3/H2 mixture", "recordings": 35, "channels": 10, "median_N": 1501, "axis_sampling": "Indeks tersimpan (tanpa Ts)", "audit_status": "34 duplikat & (180,2) dipertahankan; DFT dalam cycles/sample; regresi LOO"},
        {"dataset": "4. Mixed explosives", "recordings": 420, "channels": "6 MOX (ch0 suhu dibuang)", "median_N": 300, "axis_sampling": "Ts = 1 s (1 Hz)", "audit_status": "Transien cepat; filter kausal geser t_peak -> wajib filtfilt"},
        {"dataset": "5. Polymer vapour array", "recordings": "1 (47 siklus)", "channels": 56, "median_N": 3800, "axis_sampling": "Ts = 30 s (1/30 Hz)", "audit_status": "Aliran 31.67 jam (80 sampel/siklus); turunan SG + matched filter + STFT"},
        {"dataset": "6. Staircase thermal OB", "recordings": 99, "channels": 30, "median_N": 15, "axis_sampling": "Tegangan 2.6-5.4 V (dV=0.2 V)", "audit_status": "Bukan deret waktu; profil 15 tegangan pemanas; Stratified 9-fold"},
        {"dataset": "7. Calibration chemicals", "recordings": 419, "channels": "39 gas (+7 env)", "median_N": 1454, "axis_sampling": "Ts = 1 s (1 Hz)", "audit_status": "6 berkas >1% saturasi (-5000) dikeluarkan; S&H ~14-25%; drift berat antar-batch"},
        {"dataset": "8. Fruit/Vegetable quality", "recordings": "40 CSV (18174 baris)", "channels": "3 MOS + 6 NIR (ch1-6)", "median_N": "Irregular", "axis_sampling": "Timestamp UTC tak seragam", "audit_status": "Dilarang FFT global & interpolasi lintas objek; fusi per objek GroupKFold"},
    ]
    pd.DataFrame(inv).to_csv(RES / "dataset_inventory.csv", index=False)

    with open(RES / "analysis_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    np.savez_compressed(RES / "plot_cache.npz", **cache)

    print("\n=== RINGKASAN UTAMA 8 DATASET ===")
    print(json.dumps({
        "backend": metrics["backend_used"],
        "beef_loco_lda": next(x for x in metrics["beef"]["classification"] if "Cut" in x["scheme"] and x["model"] == "LDA"),
        "beef_leaky_knn": next(x for x in metrics["beef"]["classification"] if "leaky" in x["scheme"] and x["model"] == "KNN"),
        "pork_sg_eq60_lda": next(x for x in metrics["pork"]["classification"] if "equalized60 (Strat5)" in x["variant"] and x["model"] == "LDA"),
        "nh3h2_r2": (metrics["nh3h2"]["loo_r2_nh3"], metrics["nh3h2"]["loo_r2_h2"]),
        "explosives_dft32_knn": next(x for x in metrics["explosives"]["classification"] if x["features"] == "DFT_32bins_per_ch" and x["model"] == "KNN"),
        "polymer_cycles": metrics["polymer"]["n_full_cycles"],
        "staircase_best": max(metrics["staircase"]["classification"], key=lambda x: x["acc_mean"]),
        "calib_invalid": metrics["calibration"]["n_invalid_gt1pct"],
        "calib_b1_lda": next(x for x in metrics["calibration"]["classification"] if x["experiment"] == "Batch1_Hampel+SG_5fold" and x["model"] == "LDA"),
        "calib_cross_uncorr": next(x for x in metrics["calibration"]["classification"] if x["experiment"] == "CrossBatch_B1_to_B2_uncorrected" and x["model"] == "LDA"),
        "calib_cross_comp": next(x for x in metrics["calibration"]["classification"] if "LowestDriftRef" in x["experiment"]),
        "fruit_fused_rf": next(x for x in metrics["fruit"]["classification"] if "Fused" in x["modality"] and x["model"] == "RF"),
    }, indent=2))


if __name__ == "__main__":
    main()
