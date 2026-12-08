"""Menghasilkan 12 figur publikasi (300 DPI) di report/figures/ dari hasil audit & cache.

Jalankan setelah scripts/benchmark.py dan scripts/run_all_datasets.py.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from enose_sps import backend, dsp, loaders  # noqa: E402

RES = ROOT / "results"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BE = backend.get_backend("auto")

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def _minmax(arr: np.ndarray) -> np.ndarray:
    lo = np.nanmin(arr, axis=0, keepdims=True)
    hi = np.nanmax(arr, axis=0, keepdims=True)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    return (arr - lo) / span


def fig01_eight_datasets_overview():
    """Satu rekaman representatif dari masing-masing 8 dataset (6 kanal pertama, skala [0,1])."""
    beef = loaders.load_beef()[0]
    pork = loaders.load_pork()[0]
    nh3 = loaders.load_nh3h2()[15]
    exp = loaders.load_explosives()[3]
    poly = loaders.load_polymer()[0]
    ob = loaders.load_staircase()[0]
    cal = next(r for r in loaders.load_calibration() if not r.meta["invalid"])
    fruit = loaders.load_fruit()[0]

    panels = [
        ("1. Beef cuts (1.Inside-Outside)", beef.time / 60.0, beef.data[:, :6], "Waktu (menit)"),
        ("2. Pork adulteration (S000)", np.arange(len(pork.time)), pork.data[:, :6], "Indeks sampel (Ts=2 s)"),
        ("3. NH3/H2 mixture (Mix #16)", nh3.time, nh3.data[:, :6], "Indeks tersimpan (tanpa Ts)"),
        ("4. Mixed explosives (MOX1-6)", exp.time, exp.data[:, :6], "Waktu (detik)"),
        ("5. Polymer vapour array", poly.time / 3600.0, poly.data[:, :6], "Waktu (jam)"),
        ("6. Staircase thermal OB", ob.time, ob.data[:, :6], "Tegangan pemanas (V)"),
        ("7. Calibration chemicals (valid)", cal.time, cal.data[:, :6], "Waktu (detik)"),
        ("8. Fruit quality (Apple MQ135)", fruit.time / 3600.0, fruit.data[:, :1], "Waktu tak seragam (jam)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 5.8))
    for ax, (title, x, y, xl) in zip(axes.ravel(), panels):
        ys = _minmax(y)
        for c in range(ys.shape[1]):
            if "Fruit" in title:
                ax.plot(x, ys[:, c], ".-", markersize=2.5, lw=0.8, alpha=0.85)
            else:
                ax.plot(x, ys[:, c], lw=0.9, alpha=0.85)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(xl)
        ax.set_ylim(-0.05, 1.05)
    axes[0, 0].set_ylabel("Skala min-max [0, 1]")
    axes[1, 0].set_ylabel("Skala min-max [0, 1]")
    fig.suptitle("Ringkasan Visual Delapan Dataset E-Nose (Hingga 6 Kanal Pertama)", fontsize=11, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG / "fig01_eight_datasets_overview.png")
    plt.close(fig)


def fig02_benchmark():
    df = pd.read_csv(RES / "benchmark.csv")
    labels = [f"{r['op']}\n(N={r['n']})" for _, r in df.iterrows()]
    x = np.arange(len(df))
    w = 0.27

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))
    ax1.bar(x - w, df["python_us"], w, label="Python/NumPy", color="#4C72B0")
    ax1.bar(x, df["rust_pyo3_us"], w, label="Rust (PyO3)", color="#DD8452")
    ax1.bar(x + w, df["rust_native_us"], w, label="Rust Native CLI", color="#55A868")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right")
    ax1.set_ylabel("Waktu rata-rata (µs, skala log)")
    ax1.set_title("Waktu Eksekusi Rata-Rata (Lebih Kecil Lebih Baik)")
    ax1.legend()

    colors = ["#55A868" if s >= 1.0 else "#C44E52" for s in df["speedup_pyo3"]]
    bars = ax2.barh(x, df["speedup_pyo3"], color=colors, alpha=0.9, label="Speedup PyO3 vs Python")
    ax2.axvline(1.0, color="black", ls="--", lw=1.0)
    ax2.set_xscale("log")
    ax2.set_yticks(x)
    ax2.set_yticklabels([r["op"] for _, r in df.iterrows()])
    ax2.invert_yaxis()
    ax2.set_xlabel("Faktor percepatan Rust PyO3 / Python (skala log)")
    ax2.set_title("Percepatan Rust PyO3 terhadap Python/NumPy")
    for bar, s in zip(bars, df["speedup_pyo3"]):
        ax2.text(s * 1.08, bar.get_y() + bar.get_height() / 2, f"{s:.2f}x", va="center", fontsize=8)
    ax2.set_xlim(0.3, max(df["speedup_pyo3"]) * 2.6)
    fig.tight_layout()
    fig.savefig(FIG / "fig02_benchmark_python_vs_rust.png")
    plt.close(fig)


def fig03_beef(cache):
    x_tend = cache["beef_tenderloin_mq135"]
    x_io = cache["beef_io_mq135"]
    df_cross = pd.read_csv(RES / "beef_cross_cut_filter.csv")
    t = np.arange(len(x_tend))

    y_ma15 = BE.convolve(x_tend, BE.moving_average_kernel(15), "same")
    y_ma61 = BE.convolve(x_tend, BE.moving_average_kernel(61), "same")
    y_g10 = BE.convolve(x_tend, BE.gaussian_kernel(10.0), "same")

    # PSD pada interior yang sama (M=21, 1.Inside-Outside)
    h21 = BE.moving_average_kernel(21)
    y21 = BE.convolve(x_io, h21, "valid")
    x_int = x_io[10:-10]
    def ldet(v):
        tt = np.arange(len(v), dtype=float); tc = tt - tt.mean()
        return v - (v.mean() + np.dot(tc, v - v.mean()) / np.dot(tc, tc) * tc)
    f1, P1 = BE.periodogram(ldet(x_int), fs=1.0, win="hann", detrend=False)
    f2, P2 = BE.periodogram(ldet(y21), fs=1.0, win="hann", detrend=False)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.0))
    ax1.plot(t, x_tend, color="#BBBBBB", lw=0.7, label="Mentah MQ135")
    ax1.plot(t, y_ma15, lw=1.1, label="MA (M=15)")
    ax1.plot(t, y_ma61, lw=1.2, label="MA (M=61)")
    ax1.plot(t, y_g10, lw=1.1, ls="--", label="Gaussian (σ=10)")
    ax1.set_title("Penghalusan Tenderloin MQ135")
    ax1.set_xlabel("Waktu (menit)")
    ax1.set_ylabel("Resistansi MQ135 (unit berkas)")
    ax1.legend()

    ax2.semilogy(f1[1:], P1[1:], lw=0.8, color="#888888", label="Mentah (interior 2200)")
    ax2.semilogy(f2[1:], P2[1:], lw=1.1, color="#C44E52", label="MA M=21 (valid)")
    ax2.set_title("PSD Interior Sama (1.Inside-Outside)")
    ax2.set_xlabel("Frekuensi (cycles/min)")
    ax2.set_ylabel("PSD (unit² / cycles/min)")
    ax2.legend()

    idx = df_cross["sheet_idx"].to_numpy()
    rr = df_cross["roughness_ratio"].to_numpy()
    med = float(np.median(rr))
    ax3.bar(idx, rr, color="#4C72B0", alpha=0.85)
    ax3.axhline(med, color="#C44E52", ls="--", lw=1.2, label=f"Median = {med:.4f}")
    ax3.set_xticks(idx)
    ax3.set_title("Rasio Roughness MA M=21 Lintas 12 Potongan")
    ax3.set_xlabel("Indeks lembar potongan daging (1–12)")
    ax3.set_ylabel("Rasio roughness std(Δy)/std(Δx)")
    ax3.legend()

    fig.tight_layout()
    fig.savefig(FIG / "fig03_beef_smoothing_psd.png")
    plt.close(fig)


def fig04_pork(cache):
    x = cache["pork_sample_mq2"]
    Z_raw = cache["pork_pca_raw"]
    v_raw = cache["pork_pca_raw_var"] * 100
    Z_sg = cache["pork_pca_sg60"]
    v_sg = cache["pork_pca_sg60_var"] * 100
    y = cache["pork_labels"]

    xc = x - x.mean()
    f_r, P_r = BE.periodogram(xc, fs=0.5, win="rect", nfft=512, detrend=False)
    f_h, P_h = BE.periodogram(xc, fs=0.5, win="hann", nfft=512, detrend=False)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.1))
    ax1.step(np.arange(len(x)) * 2.0, x, where="post", color="#4C72B0", lw=1.2, label="MQ2 (ADC count)")
    ax1.set_title("Kuantisasi Kasar Pork (S000_1, N=60)")
    ax1.set_xlabel("Waktu (detik, Ts=2 s)")
    ax1.set_ylabel("Keluaran ADC")
    ax1_in = ax1.inset_axes([0.42, 0.14, 0.54, 0.42])
    ax1_in.semilogy(f_r[1:], P_r[1:], lw=0.8, label="Rect")
    ax1_in.semilogy(f_h[1:], P_h[1:], lw=0.9, label="Hann")
    ax1_in.set_title("PSD (nfft=512)", fontsize=7)
    ax1_in.tick_params(labelsize=6)
    ax1_in.legend(fontsize=6, loc="upper right")

    classes = sorted(set(y.tolist()))
    cmap = plt.get_cmap("tab10")
    for i, c in enumerate(classes):
        m = y == c
        ax2.scatter(Z_raw[m, 0], Z_raw[m, 1], s=14, alpha=0.75, color=cmap(i), label=c)
        ax3.scatter(Z_sg[m, 0], Z_sg[m, 1], s=14, alpha=0.75, color=cmap(i), label=c)
    ax2.set_title("PCA Fitur Mentah Penuh (60/120 baris)")
    ax2.set_xlabel(f"PC1 ({v_raw[0]:.1f}%)")
    ax2.set_ylabel(f"PC2 ({v_raw[1]:.1f}%)")
    ax3.set_title("PCA SavGol(11,2) Seragam 60 Sampel")
    ax3.set_xlabel(f"PC1 ({v_sg[0]:.1f}%)")
    ax3.set_ylabel(f"PC2 ({v_sg[1]:.1f}%)")
    ax3.legend(title="Kelas", ncol=2, fontsize=7, title_fontsize=7, loc="best")

    fig.tight_layout()
    fig.savefig(FIG / "fig04_pork_quantization_pca.png")
    plt.close(fig)


def fig05_nh3h2(cache, metrics):
    Y = cache["nh3_true"]
    P = cache["nh3_pred"]
    m = metrics["nh3h2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    mask_180 = (Y[:, 0] == 180) & (Y[:, 1] == 2)
    ax1.scatter(Y[~mask_180, 0], Y[~mask_180, 1], s=42, color="#4C72B0", label="34 campuran lain")
    ax1.scatter(Y[mask_180, 0], Y[mask_180, 1], s=85, color="#C44E52", marker="D", label="Tercatat (180, 2) dipertahankan")
    ax1.annotate("(180, 2)\n(tidak dikoreksi otomatis)", xy=(180, 2), xytext=(195, 55),
                 arrowprops=dict(arrowstyle="->", color="#C44E52"), fontsize=8, color="#C44E52")
    ax1.set_title("Peta 35 Kondisi Campuran NH3/H2")
    ax1.set_xlabel("Gas A / NH3 (unit sumber)")
    ax1.set_ylabel("Gas B / H2 (unit sumber)")
    ax1.legend()

    ax2.scatter(Y[:, 0], P[:, 0], s=36, alpha=0.85, color="#4C72B0",
                label=f"NH3 (R²={m['loo_r2_nh3']:.3f}, RMSE={m['loo_rmse_nh3']:.1f})")
    ax2.scatter(Y[:, 1], P[:, 1], s=36, alpha=0.85, marker="^", color="#DD8452",
                label=f"H2  (R²={m['loo_r2_h2']:.3f}, RMSE={m['loo_rmse_h2']:.1f})")
    ax2.plot([0, 360], [0, 360], "k--", lw=1.0, label="Garis ideal y = x")
    ax2.set_title("Regresi Ridge Leave-One-Out (35 Campuran)")
    ax2.set_xlabel("Konsentrasi terukur (unit sumber)")
    ax2.set_ylabel("Konsentrasi prediksi LOO")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(FIG / "fig05_nh3h2_audit_regression.png")
    plt.close(fig)


def fig06_explosives(cache):
    # Pilih sampel Explosives dengan puncak tunggal tajam agar pergeseran fasa +14 s tampak jelas
    exp_recs = loaders.load_explosives()
    b, a = BE.butter(4, 0.03, fs=1.0, kind="lowpass")
    raw = cau = ff = None
    for r in exp_recs:
        if r.label != "Explosives":
            continue
        x0 = BE.baseline_correct(r.data[:, 3], 10, "difference")
        c0 = BE.lfilter(b, a, x0)
        f0 = BE.filtfilt(b, a, x0)
        tr, tc, tf = int(np.argmax(x0)), int(np.argmax(c0)), int(np.argmax(f0))
        if 35 <= tr <= 120 and 8 <= (tc - tr) <= 22 and abs(tf - tr) <= 3 and x0[tr] > 50:
            raw, cau, ff = x0, c0, f0
            break
    if raw is None:
        raw, cau, ff = cache["exp_mox4_raw"], cache["exp_mox4_causal"], cache["exp_mox4_filtfilt"]
    df_cls = pd.read_csv(RES / "explosives_classification.csv")
    df_early = pd.read_csv(RES / "explosives_early_decision.csv")
    t = np.arange(len(raw))

    tp_r, tp_c, tp_f = int(np.argmax(raw)), int(np.argmax(cau)), int(np.argmax(ff))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.1))
    ax1.plot(t, raw, color="#AAAAAA", lw=0.9, label=f"Mentah (t_peak={tp_r} s)")
    ax1.plot(t, cau, color="#C44E52", lw=1.2, label=f"Kausal Butter-4 (t_peak={tp_c} s)")
    ax1.plot(t, ff, color="#4C72B0", lw=1.2, ls="--", label=f"Zero-phase filtfilt (t_peak={tp_f} s)")
    ax1.set_title("Efek Fasa Filter pada Transien MOX4")
    ax1.set_xlabel("Waktu (detik)")
    ax1.set_ylabel("Respons ΔMOX4")
    ax1.legend(fontsize=7.5)

    dft_sub = df_cls[df_cls["features"].str.startswith("DFT_")].copy()
    dft_sub["K"] = dft_sub["features"].str.extract(r"DFT_(\d+)").astype(int)
    for mdl, col, mk in [("KNN", "#4C72B0", "o"), ("LDA", "#DD8452", "s")]:
        s = dft_sub[dft_sub["model"] == mdl].sort_values("K")
        ax2.errorbar(s["K"], s["acc_mean"], yerr=s["acc_std"], marker=mk, lw=1.2, capsize=3, color=col, label=f"DFT ({mdl})")
    sg_knn = df_cls[(df_cls["features"] == "SG_time_5feat_per_ch") & (df_cls["model"] == "KNN")]["acc_mean"].iloc[0]
    ax2.axhline(sg_knn, color="#55A868", ls="--", lw=1.1, label=f"SG domain waktu k-NN ({sg_knn:.1f}%)")
    ax2.set_title("Fitur Bin DFT vs Domain Waktu")
    ax2.set_xlabel("Jumlah bin DFT K per kanal")
    ax2.set_ylabel("Akurasi CV 5-lipat (%)")
    ax2.legend(fontsize=7.5)

    ax3.errorbar(df_early["horizon_s"], df_early["raw_knn_acc"], yerr=df_early["raw_knn_std"],
                 marker="o", lw=1.2, capsize=3, color="#4C72B0", label="Tanpa kompensasi")
    ax3.errorbar(df_early["horizon_s"], df_early["dyncomp_knn_acc"], yerr=df_early["dyncomp_knn_std"],
                 marker="s", lw=1.2, capsize=3, color="#C44E52", label="Kompensasi dinamik (τ=6 s)")
    ax3.set_title("Kurva Keputusan Dini (k-NN 5-lipat)")
    ax3.set_xlabel("Lama pengamatan T (detik)")
    ax3.set_ylabel("Akurasi (%)")
    ax3.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIG / "fig06_explosives_phase_early.png")
    plt.close(fig)


def fig07_polymer(cache):
    t_h = cache["poly_t_h"]
    s1 = cache["poly_s1"]
    dc = cache["poly_d_central"]
    dsg = cache["poly_d_sg"]
    ncc = cache["poly_ncc"]
    f_s = cache["poly_stft_f"] * 3600.0  # cycles/hour
    t_s = cache["poly_stft_t_h"]
    Z_s = cache["poly_stft_mag"]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11.5, 7.6), sharex=False)
    ax1.plot(t_h, s1 / 1e3, lw=0.9, color="#4C72B0", label="Resistansi IDA1_Sensor1 (kΩ)")
    ax1.set_ylabel("Resistansi (kΩ)", color="#4C72B0")
    ax1b = ax1.twinx()
    ax1b.plot(np.arange(len(ncc)) * 30.0 / 3600.0, ncc, lw=0.8, color="#C44E52", alpha=0.65, label="NCC matched filter")
    ax1b.set_ylabel("Korelasi silang ternorm.", color="#C44E52")
    ax1b.set_ylim(-1.05, 1.15)
    ax1.set_title("Polymer Array (31,7 jam, 47 siklus): Sinyal IDA1_S1 & Matched Filter")
    ax1.set_xlabel("Waktu (jam)")

    zoom = t_h <= 6.0
    ax2.plot(t_h[zoom], dc[zoom], color="#BBBBBB", lw=0.8, label="Turunan beda pusat")
    ax2.plot(t_h[zoom], dsg[zoom], color="#DD8452", lw=1.2, label="Turunan Savitzky–Golay (w=9, p=2)")
    ax2.set_title("Deteksi Awal Paparan (Zoom 6 Jam Pertama)")
    ax2.set_xlabel("Waktu (jam)")
    ax2.set_ylabel("dR/dt (Ω/s)")
    ax2.legend()

    im = ax3.pcolormesh(t_s, f_s, 20 * np.log10(np.maximum(Z_s, 1e-6)), shading="auto", cmap="viridis")
    ax3.set_title("Spektrogram STFT IDA1_Sensor1 (Hann, nperseg=128, overlap=96)")
    ax3.set_xlabel("Waktu (jam)")
    ax3.set_ylabel("Frekuensi (siklus/jam)")
    ax3.set_ylim(0, 20)
    cbar = fig.colorbar(im, ax=ax3, pad=0.01)
    cbar.set_label("Magnitudo (dB)")

    fig.tight_layout()
    fig.savefig(FIG / "fig07_polymer_onset_stft.png")
    plt.close(fig)


def fig08_staircase(cache):
    V = cache["ob_voltages"]
    S = cache["ob_sample"]
    dS = cache["ob_sample_deriv"]
    df_cls = pd.read_csv(RES / "staircase_classification.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.3))
    for c in range(6):
        ax1.plot(V, S[:, c], "o-", lw=1.1, markersize=3.5, label=f"S{c+1:02d}")
    ax1.set_title("Profil Tegangan Pemanas (Sampel #1, 6 Sensor)")
    ax1.set_xlabel("Tegangan pemanas (V, ΔV = 0,2 V)")
    ax1.set_ylabel("Respons sensor")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.5)
    ax1_in = ax1.inset_axes([0.53, 0.48, 0.44, 0.44])
    for c in range(3):
        ax1_in.plot(V, dS[:, c], lw=0.9)
    ax1_in.set_title("Turunan SG dR/dV", fontsize=7)
    ax1_in.tick_params(labelsize=6)

    reps = df_cls["representation"].unique()
    x = np.arange(len(reps))
    w = 0.35
    knn_v = [df_cls[(df_cls["representation"] == r) & (df_cls["model"] == "KNN")]["acc_mean"].iloc[0] for r in reps]
    knn_e = [df_cls[(df_cls["representation"] == r) & (df_cls["model"] == "KNN")]["acc_std"].iloc[0] for r in reps]
    lda_v = [df_cls[(df_cls["representation"] == r) & (df_cls["model"] == "LDA")]["acc_mean"].iloc[0] for r in reps]
    lda_e = [df_cls[(df_cls["representation"] == r) & (df_cls["model"] == "LDA")]["acc_std"].iloc[0] for r in reps]
    ax2.bar(x - w / 2, knn_v, w, yerr=knn_e, capsize=3, label="k-NN (k=3)", color="#4C72B0")
    ax2.bar(x + w / 2, lda_v, w, yerr=lda_e, capsize=3, label="LDA", color="#DD8452")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Mentah\n450-D", "SG dR/dV\n450-D", "DFT Tegangan\n240-D", "Gabungan\n900-D"])
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Akurasi Stratified 9-Fold (%)")
    ax2.set_title("Klasifikasi 11 Bau (9 Ulangan/Kelas)")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(FIG / "fig08_staircase_thermal_ob.png")
    plt.close(fig)


def fig09_calibration_anomalies(cache):
    # Cari kanal dengan dropout impulsif sejati (-5000, durasi singkat <= 3 sampel berturut-turut)
    raw_drop = cache["cal_dropout_raw"]
    c0 = 200
    for r in loaders.load_calibration():
        if r.meta["invalid"]:
            continue
        found = False
        for c in range(r.data.shape[1]):
            col = r.data[:, c]
            idx = np.where(col < -4000)[0]
            if 1 <= len(idx) <= 5 and 60 <= idx[0] <= len(col) - 180:
                raw_drop = col
                c0 = int(idx[0])
                found = True
                break
        if found:
            break
    sah = cache["cal_sah_g01"]
    s0 = max(0, min(c0 - 60, len(raw_drop) - 240))
    seg = raw_drop[s0:s0 + 240]
    t = np.arange(len(seg))
    y_ma = BE.convolve(seg, BE.moving_average_kernel(9), "same")
    y_med = BE.median_filter(seg, 9)
    y_hamp = BE.hampel(seg, 4, 3.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2))
    ax1.plot(t, seg, color="#AAAAAA", lw=0.9, label="Mentah (dropout impulsif)")
    ax1.plot(t, y_ma, color="#DD8452", lw=1.1, label="MA (M=9, menyebarkan spike)")
    ax1.plot(t, y_med, color="#4C72B0", lw=1.2, label="Median (k=9)")
    ax1.plot(t, y_hamp, color="#55A868", lw=1.1, ls="--", label="Hampel (k=4, 3σ)")
    ax1.set_title("Penanganan Dropout Impulsif (Potongan 240 s)")
    ax1.set_xlabel("Waktu relatif (detik)")
    ax1.set_ylabel("Respons sensor")
    ax1.legend(fontsize=7.5)

    for c, col in enumerate(["#4C72B0", "#DD8452", "#55A868"]):
        fw, Pw = BE.welch(sah[:, c], fs=1.0, win="hann", nperseg=128)
        ax2.semilogy(fw[1:], Pw[1:], lw=1.1, color=col, label=f"G0{c+1}")
    ax2.set_title("PSD Welch Baseline 300 s & Efek Sample-and-Hold")
    ax2.set_xlabel("Frekuensi (Hz)")
    ax2.set_ylabel("PSD (unit²/Hz)")
    ax2.legend(loc="lower left")
    ax2_in = ax2.inset_axes([0.46, 0.50, 0.50, 0.44])
    ax2_in.step(np.arange(40), sah[:40, 0], where="post", color="#4C72B0", lw=1.0)
    ax2_in.set_title("40 sampel awal G01 (nilai ditahan)", fontsize=7)
    ax2_in.tick_params(labelsize=6)

    fig.tight_layout()
    fig.savefig(FIG / "fig09_calibration_dropout_sah.png")
    plt.close(fig)


def fig10_calibration_drift(cache):
    xy = cache["cal_pca_xy"]
    var = cache["cal_pca_var"] * 100
    chems = cache["cal_pca_chem"]
    batches = cache["cal_pca_batch"]
    df_sil = pd.read_csv(RES / "calibration_silhouette.csv").sort_values("silhouette_interbatch")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    show_chems = sorted(set(chems.tolist()))[:8]
    cmap = plt.get_cmap("tab10")
    for i, ch in enumerate(show_chems):
        m1 = (chems == ch) & (batches == "batch1_Dec2021")
        m2 = (chems == ch) & (batches == "batch2_Apr2022")
        ax1.scatter(xy[m1, 0], xy[m1, 1], s=22, marker="o", alpha=0.8, color=cmap(i), label=ch)
        ax1.scatter(xy[m2, 0], xy[m2, 1], s=26, marker="^", alpha=0.8, edgecolors="k", linewidths=0.4, color=cmap(i))
    # Batasi tampilan persentil 1..99 agar pencilan ekstrem tidak merusak skala
    ax1.set_xlim(np.percentile(xy[:, 0], 1) - 1, np.percentile(xy[:, 0], 99) + 1)
    ax1.set_ylim(np.percentile(xy[:, 1], 1) - 1, np.percentile(xy[:, 1], 99) + 1)
    ax1.set_title("PCA Antar-Batch: Des 2021 (○) vs Apr 2022 (△)")
    ax1.set_xlabel(f"PC1 ({var[0]:.1f}%)")
    ax1.set_ylabel(f"PC2 ({var[1]:.1f}%)")
    ax1.legend(ncol=2, fontsize=7, loc="best")

    y_pos = np.arange(len(df_sil))
    cols = ["#55A868" if v < 0.15 else ("#DD8452" if v < 0.35 else "#C44E52") for v in df_sil["silhouette_interbatch"]]
    ax2.barh(y_pos, df_sil["silhouette_interbatch"], color=cols, alpha=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(df_sil["chemical"])
    ax2.set_xlabel("Koefisien Silhouette antar-batch (tinggi = drift besar)")
    ax2.set_title("Peringkat Drift Antar-Batch (14 Bahan Kimia)")
    for i, v in enumerate(df_sil["silhouette_interbatch"]):
        ax2.text(max(v, 0) + 0.01, i, f"{v:.3f}", va="center", fontsize=7.5)
    ax2.set_xlim(min(0.0, df_sil["silhouette_interbatch"].min() - 0.05), df_sil["silhouette_interbatch"].max() + 0.12)

    fig.tight_layout()
    fig.savefig(FIG / "fig10_calibration_drift_silhouette.png")
    plt.close(fig)


def fig11_fruit(cache):
    dt = cache["fruit_apple_mq135_dt"]
    df_cls = pd.read_csv(RES / "fruit_classification.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))
    ax1.plot(np.arange(len(dt)), dt, ".", markersize=2.5, alpha=0.75, color="#4C72B0")
    ax1.set_yscale("symlog", linthresh=10.0)
    ax1.axhline(np.median(dt), color="#C44E52", ls="--", lw=1.1, label=f"Median = {np.median(dt):.0f} s")
    ax1.set_title(f"Audit Δt Apple MQ135 (Min={dt.min():.0f} s, Maks={dt.max():.0f} s)")
    ax1.set_xlabel("Indeks pasangan baris berurutan")
    ax1.set_ylabel("Selisih timestamp Δt (detik, symlog)")
    ax1.legend()

    mods = df_cls["modality"].unique()
    x = np.arange(len(mods))
    w = 0.25
    for idx, (mdl, col) in enumerate([("KNN", "#4C72B0"), ("LDA", "#DD8452"), ("RF", "#55A868")]):
        vals = [df_cls[(df_cls["modality"] == m) & (df_cls["model"] == mdl)]["acc_mean"].iloc[0] for m in mods]
        errs = [df_cls[(df_cls["modality"] == m) & (df_cls["model"] == mdl)]["acc_std"].iloc[0] for m in mods]
        ax2.bar(x + (idx - 1) * w, vals, w, yerr=errs, capsize=3, color=col, label=mdl)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Gas saja\n(3 MOS)", "NIR saja\n(6 ch AS7263)", "Fusi Gas+NIR\n(12 fitur)"])
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Akurasi GroupKFold per Objek (%)")
    ax2.set_title("Klasifikasi Kematangan Buah/Sayur (Tanpa Kebocoran Objek)")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(FIG / "fig11_fruit_timestamp_fusion.png")
    plt.close(fig)


def fig12_filter_responses():
    """Perbandingan magnitudo & group delay 4 filter lowpass (fc=0.05 Hz, fs=1 Hz)."""
    fs = 1.0
    fc = 0.05
    filters = [
        ("MA (M=21)", BE.moving_average_kernel(21), np.array([1.0]), "#4C72B0"),
        ("FIR Hamming (41 tap)", BE.fir_design(41, fc, fs, "lowpass", "hamming"), np.array([1.0]), "#55A868"),
        ("Butterworth orde 2", *BE.butter(2, fc, fs, "lowpass"), "#DD8452"),
        ("Butterworth orde 6", *BE.butter(6, fc, fs, "lowpass"), "#C44E52"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.1))
    for name, b, a, col in filters:
        f, H = BE.freqz(b, a, n=512, fs=fs)
        mag = np.abs(H)
        ax1.plot(f, 20 * np.log10(np.maximum(mag, 1e-6)), lw=1.3, color=col, label=name)
        phase = np.unwrap(np.angle(H))
        w = 2 * np.pi * f / fs
        gd = -np.gradient(phase, w)
        gd_masked = np.where((mag > 0.08) & (gd > 0.0) & (gd < 35.0), gd, np.nan)
        ax2.plot(f, gd_masked, lw=1.3, color=col, label=name)

    ax1.axvline(fc, color="k", ls=":", lw=1.0, label="fc = 0,05 Hz")
    ax1.axhline(-3.0, color="gray", ls="--", lw=0.8)
    ax1.set_ylim(-65, 3)
    ax1.set_xlim(0, 0.25)
    ax1.set_title("Respons Magnitudo Empat Filter Low-Pass")
    ax1.set_xlabel("Frekuensi (Hz)")
    ax1.set_ylabel("Magnitudo (dB)")
    ax1.legend(fontsize=7.5)

    ax2.axvline(fc, color="k", ls=":", lw=1.0)
    ax2.set_xlim(0, 0.25)
    ax2.set_ylim(0, 35)
    ax2.set_title("Group Delay (Fase Linear vs IIR Non-Linear)")
    ax2.set_xlabel("Frekuensi (Hz)")
    ax2.set_ylabel("Group delay (sampel)")
    ax2.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIG / "fig12_filter_design_responses.png")
    plt.close(fig)


def make_gui_screenshots():
    """Hasilkan 2 tangkapan layar headless E-Nose Signal Lab (Bab 6 Modul)."""
    app_script = ROOT / "python" / "gui" / "app.py"
    if not app_script.exists():
        return
    jobs = [
        (
            FIG / "fig_gui_python_explosives.png",
            ROOT / "sample_data" / "explosives__exp_003_Explosives.csv",
            "python",
            "MOX1",
        ),
        (
            FIG / "fig_gui_rust_calibration.png",
            ROOT / "sample_data" / "calibration__jiaozhun_20211210-anqi-50ppm-1.csv",
            "rust",
            "G01",
        ),
    ]
    for out_png, csv_path, eng, ch in jobs:
        env = os.environ.copy()
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["QT_QUICK_BACKEND"] = "software"
        env["QSG_RHI_BACKEND"] = "software"
        env["ENOSE_SCREENSHOT"] = str(out_png)
        cmd = [
            sys.executable,
            str(app_script),
            str(csv_path),
            "--engine", eng,
            "--channel", ch,
            "--baseline", "none",
            "--filter", "butter_lowpass",
            "--cutoff", "0.10",
            "--order", "4",
            "--zero-phase",
            "--window", "hann",
        ]
        subprocess.run(cmd, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL, check=True)


def main():
    metrics = json.loads((RES / "analysis_metrics.json").read_text(encoding="utf-8"))
    cache = np.load(RES / "plot_cache.npz", allow_pickle=True)
    fig01_eight_datasets_overview()
    fig02_benchmark()
    fig03_beef(cache)
    fig04_pork(cache)
    fig05_nh3h2(cache, metrics)
    fig06_explosives(cache)
    fig07_polymer(cache)
    fig08_staircase(cache)
    fig09_calibration_anomalies(cache)
    fig10_calibration_drift(cache)
    fig11_fruit(cache)
    fig12_filter_responses()
    make_gui_screenshots()
    figs = sorted(FIG.glob("fig*.png"))
    print(f"Berhasil menghasilkan {len(figs)} figur di {FIG}:")
    for p in figs:
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
