"""Ekspor data numerik terhitung dari ke-8 dataset e-nose + benchmark ke
results/gnuplot_data/ untuk paket skrip visualisasi Gnuplot (gnuplot/*.gp).

Seluruh berkas berformat teks kolom spasi/tab bersih dengan baris header
komentar diawali '#' serta satuan sumbu jujur sesuai audit metadata.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from enose_sps import backend, loaders  # noqa: E402

RES = ROOT / "results"
OUT = RES / "gnuplot_data"
BE = backend.get_backend("auto")


def _write_dat(path: Path, comments: list[str], col_names: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for c in comments:
            f.write(f"# {c}\n")
        f.write("# " + "\t".join(col_names) + "\n")
        for r in rows:
            formatted = []
            for v in r:
                if isinstance(v, (float, np.floating)):
                    if np.isnan(v) or np.isinf(v):
                        formatted.append("NaN")
                    else:
                        formatted.append(f"{float(v):.8g}")
                elif isinstance(v, (int, np.integer)):
                    formatted.append(str(int(v)))
                else:
                    formatted.append(str(v).replace(" ", "_"))
            f.write("\t".join(formatted) + "\n")


def export_01_beef(cache) -> None:
    x_tend = np.asarray(cache["beef_tenderloin_mq135"], dtype=np.float64)
    t_min = np.arange(len(x_tend), dtype=np.float64)
    h15 = BE.moving_average_kernel(15)
    h61 = BE.moving_average_kernel(61)
    hg10 = BE.gaussian_kernel(10.0)

    y_ma15 = BE.convolve(x_tend, h15, "same")
    y_ma61 = BE.convolve(x_tend, h61, "same")
    y_g10 = BE.convolve(x_tend, hg10, "same")

    _write_dat(
        OUT / "01_beef_signal.dat",
        [
            "Dataset 1: Beef cuts (4.Tenderloin, kanal MQ135, N=2220, Ts=60 s / 1 menit)",
            "Catatan audit: mode 'same' terpusat (non-kausal); tepi (M-1)/2 sampel dipengaruhi batas nol.",
        ],
        ["minute", "raw_mq135", "ma15", "ma61", "gauss_sigma10"],
        [[t_min[i], x_tend[i], y_ma15[i], y_ma61[i], y_g10[i]] for i in range(len(x_tend))],
    )

    f_cpm, H15 = BE.freqz(h15, np.array([1.0]), n=512, fs=1.0)
    _, H61 = BE.freqz(h61, np.array([1.0]), n=512, fs=1.0)
    _, Hg10 = BE.freqz(hg10, np.array([1.0]), n=512, fs=1.0)
    m15, m61, mg10 = np.abs(H15), np.abs(H61), np.abs(Hg10)
    db15 = np.maximum(20.0 * np.log10(np.maximum(m15, 1e-6)), -80.0)
    db61 = np.maximum(20.0 * np.log10(np.maximum(m61, 1e-6)), -80.0)
    dbg10 = np.maximum(20.0 * np.log10(np.maximum(mg10, 1e-6)), -80.0)

    _write_dat(
        OUT / "01_beef_kernel_spectrum.dat",
        [
            "Spektrum magnitudo kernel penghalus |H(f)| pada fs = 1 sampel/menit (Nyquist = 0.5 cycles/min)",
        ],
        ["freq_cpm", "ma15_db", "ma61_db", "gauss10_db", "ma15_lin", "ma61_lin", "gauss10_lin"],
        [[f_cpm[i], db15[i], db61[i], dbg10[i], m15[i], m61[i], mg10[i]] for i in range(len(f_cpm))],
    )


def _onesided_amp(sig: np.ndarray, win_name: str, nfft: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(sig)
    w = BE.window(win_name, n, sym=False)
    w_sum = float(np.sum(w))
    X = BE.fft(sig * w, nfft)[: nfft // 2 + 1]
    amp = np.abs(X) / max(w_sum, 1e-15)
    if nfft % 2 == 0:
        amp[1:-1] *= 2.0
    else:
        amp[1:] *= 2.0
    db = np.maximum(20.0 * np.log10(np.maximum(amp, 1e-12)), -90.0)
    return amp, db


def export_02_pork(cache) -> None:
    x = np.asarray(cache["pork_sample_mq2"], dtype=np.float64)
    fs = 0.5  # Ts = 2 s
    t_s = np.arange(len(x), dtype=np.float64) / fs
    y_sg = BE.savgol_filter(x, 11, 2, 0, 2.0)

    _write_dat(
        OUT / "02_pork_signal.dat",
        [
            "Dataset 2: Pork adulteration (S000_1, kanal MQ2, N=60, Ts=2 s, fs=0.5 Hz)",
            "Kuantisasi ADC kasar (langkah 1 count).",
        ],
        ["time_s", "mq2_adc", "mq2_savgol11"],
        [[t_s[i], x[i], y_sg[i]] for i in range(len(x))],
    )

    xc = x - np.mean(x)
    # Bin DFT asli N=60 (tanpa zero-padding)
    X60 = BE.dft(xc)[: len(xc) // 2 + 1]
    amp60 = np.abs(X60) / len(xc)
    amp60[1:-1] *= 2.0  # DC dan Nyquist (N=60 genap) TIDAK digandakan
    f60 = np.arange(len(amp60), dtype=np.float64) * fs / len(xc)
    db60 = np.maximum(20.0 * np.log10(np.maximum(amp60, 1e-12)), -90.0)
    _write_dat(
        OUT / "02_pork_dft60.dat",
        [
            "Bin DFT diskret asli N=60 (resolusi fisik df = fs/N = 0.008333 Hz); DC & Nyquist tidak digandakan.",
        ],
        ["freq_hz", "amp_rect60", "db_rect60"],
        [[f60[i], amp60[i], db60[i]] for i in range(len(f60))],
    )

    # Zero-padding Nfft=512: interpolasi selubung DTFT (Rect vs Hann)
    nfft = 512
    f512 = np.arange(nfft // 2 + 1, dtype=np.float64) * fs / nfft
    amp_r, db_r = _onesided_amp(xc, "rect", nfft)
    amp_h, db_h = _onesided_amp(xc, "hann", nfft)
    _write_dat(
        OUT / "02_pork_zeropad_window.dat",
        [
            "Perbandingan zero-padding Nfft=512 (interpolasi spektral, bukan tambahan resolusi fisik) dan jendela Rect vs Hann.",
            "Amplitudo satu sisi: bin DC (k=0) dan Nyquist (k=Nfft/2) tidak digandakan.",
        ],
        ["freq_hz", "amp_rect512", "amp_hann512", "db_rect512", "db_hann512"],
        [[f512[i], amp_r[i], amp_h[i], db_r[i], db_h[i]] for i in range(len(f512))],
    )


def export_03_explosives(cache) -> None:
    exp_recs = loaders.load_explosives()
    b, a = BE.butter(4, 0.03, fs=1.0, kind="lowpass")
    raw = cau = ff = None
    picked_name = "exp_003_Explosives"
    for r in exp_recs:
        if r.label != "Explosives":
            continue
        x0 = BE.baseline_correct(r.data[:, 3], 10, "difference")
        c0 = BE.lfilter(b, a, x0)
        f0 = BE.filtfilt(b, a, x0)
        tr, tc, tf = int(np.argmax(x0)), int(np.argmax(c0)), int(np.argmax(f0))
        if 35 <= tr <= 120 and 8 <= (tc - tr) <= 22 and abs(tf - tr) <= 3 and x0[tr] > 50:
            raw, cau, ff = x0, c0, f0
            picked_name = r.name
            break
    if raw is None:
        raw = np.asarray(cache["exp_mox4_raw"], dtype=np.float64)
        cau = np.asarray(cache["exp_mox4_causal"], dtype=np.float64)
        ff = np.asarray(cache["exp_mox4_filtfilt"], dtype=np.float64)

    tau = 6.0
    dy_sg = BE.savgol_filter(raw, 11, 2, 1, 1.0)
    dyn_comp = raw + tau * dy_sg
    t_s = np.arange(len(raw), dtype=np.float64)
    tr, tc, tf = int(np.argmax(raw)), int(np.argmax(cau)), int(np.argmax(ff))

    _write_dat(
        OUT / "03_explosives_mox4.dat",
        [
            f"Dataset 4: Mixed explosives ({picked_name}, kanal MOX4, fs=1 Hz, N=300 s)",
            f"Waktu puncak: t_peak_raw={tr} s, t_peak_causal={tc} s (+{tc-tr} s), t_peak_filtfilt={tf} s ({tf-tr:+d} s)",
            "Kompensasi dinamik orde-1: y_comp = y + tau * dy/dt (tau = 6 s, turunan SG w=11,p=2).",
        ],
        ["time_s", "raw_mox4", "causal_butter4", "filtfilt_butter4", "dyncomp_tau6"],
        [[t_s[i], raw[i], cau[i], ff[i], dyn_comp[i]] for i in range(len(raw))],
    )

    df_early = pd.read_csv(RES / "explosives_early_decision.csv")
    _write_dat(
        OUT / "03_explosives_early.dat",
        [
            "Kurva keputusan dini k-NN 5-fold CV (T = 30..300 s) tanpa vs dengan kompensasi dinamik tau=6 s",
        ],
        ["horizon_s", "raw_knn_acc", "raw_knn_std", "dyncomp_knn_acc", "dyncomp_knn_std"],
        df_early[["horizon_s", "raw_knn_acc", "raw_knn_std", "dyncomp_knn_acc", "dyncomp_knn_std"]].values.tolist(),
    )


def export_04_polymer(cache) -> None:
    t_h = np.asarray(cache["poly_t_h"], dtype=np.float64)
    s1 = np.asarray(cache["poly_s1"], dtype=np.float64)
    dc = np.asarray(cache["poly_d_central"], dtype=np.float64)
    dsg = np.asarray(cache["poly_d_sg"], dtype=np.float64)
    ncc = np.asarray(cache["poly_ncc"], dtype=np.float64)

    ncc_padded = np.full(len(t_h), np.nan, dtype=np.float64)
    ncc_padded[: len(ncc)] = ncc

    _write_dat(
        OUT / "04_polymer_full.dat",
        [
            "Dataset 5: Polymer vapour array (IDA1_Sensor1, N=3800, Ts=30 s, durasi 31.67 jam, 47 siklus)",
        ],
        ["time_h", "res_kohm", "d_central_ohm_s", "d_savgol_ohm_s", "ncc_matched"],
        [[t_h[i], s1[i] / 1000.0, dc[i], dsg[i], ncc_padded[i]] for i in range(len(t_h))],
    )

    zoom = np.where(t_h <= 6.0)[0]
    _write_dat(
        OUT / "04_polymer_zoom6h.dat",
        [
            "Zoom 6 jam pertama IDA1_Sensor1 untuk perbandingan turunan Savitzky-Golay (w=9,p=2,d=1) vs beda pusat.",
        ],
        ["time_h", "res_kohm", "d_central_ohm_s", "d_savgol_ohm_s", "ncc_matched"],
        [[t_h[i], s1[i] / 1000.0, dc[i], dsg[i], ncc_padded[i]] for i in zoom],
    )


def export_05_staircase(cache) -> None:
    V = np.asarray(cache["ob_voltages"], dtype=np.float64)
    S = np.asarray(cache["ob_sample"], dtype=np.float64)       # (15, 6)
    dS = np.asarray(cache["ob_sample_deriv"], dtype=np.float64)  # (15, 6)

    rows = []
    for i in range(len(V)):
        rows.append([V[i], *S[i, :6].tolist(), *dS[i, :6].tolist()])

    _write_dat(
        OUT / "05_staircase_thermal.dat",
        [
            "Dataset 6: Staircase thermal modulation OB (Sampel #1, 15 tegangan pemanas 2.6..5.4 V, dV=0.2 V)",
            "PENTING: Sumbu independen adalah tegangan pemanas (V), BUKAN waktu!",
        ],
        [
            "voltage_V",
            "S01", "S02", "S03", "S04", "S05", "S06",
            "dS01_dV", "dS02_dV", "dS03_dV", "dS04_dV", "dS05_dV", "dS06_dV",
        ],
        rows,
    )


def export_06_calibration(cache) -> None:
    raw_drop = np.asarray(cache["cal_dropout_raw"], dtype=np.float64)
    c0 = 200
    src_info = str(cache.get("cal_dropout_ch", "calibration_sample"))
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
                src_info = f"{r.name}:{r.channels[c]}"
                found = True
                break
        if found:
            break

    s0 = max(0, min(c0 - 60, len(raw_drop) - 240))
    seg = raw_drop[s0 : s0 + 240]
    t_rel = np.arange(len(seg), dtype=np.float64)
    y_ma = BE.convolve(seg, BE.moving_average_kernel(9), "same")
    y_med = BE.median_filter(seg, 9)
    y_hamp = BE.hampel(seg, 4, 3.0)

    _write_dat(
        OUT / "06_calibration_dropout.dat",
        [
            f"Dataset 7: Calibration chemicals — potongan 240 s dengan dropout impulsif -5000 ({src_info})",
            "Perbandingan MA (M=9, menyebarkan spike) vs Median (k=9) vs Hampel (k=4, 3*sigma).",
        ],
        ["time_rel_s", "raw", "ma9", "median9", "hampel_k4"],
        [[t_rel[i], seg[i], y_ma[i], y_med[i], y_hamp[i]] for i in range(len(seg))],
    )

    df_sil = pd.read_csv(RES / "calibration_silhouette.csv").sort_values("silhouette_interbatch").reset_index(drop=True)
    _write_dat(
        OUT / "06_calibration_silhouette.dat",
        [
            "Peringkat koefisien Silhouette antar-batch (Des 2021 vs Apr 2022) untuk 14 bahan kimia (413 berkas valid)",
        ],
        ["rank", "chemical", "silhouette_interbatch", "n_batch1", "n_batch2"],
        [
            [idx + 1, row["chemical"], row["silhouette_interbatch"], row["n_batch1"], row["n_batch2"]]
            for idx, row in df_sil.iterrows()
        ],
    )


def export_07_nh3h2(cache) -> None:
    recs = loaders.load_nh3h2()
    # Pilih Mix #16 (180, 2) yang dipertahankan utuh sesuai audit
    rec16 = next((r for r in recs if r.meta["mix_id"] == 16), recs[15])
    idx = np.arange(rec16.data.shape[0], dtype=np.float64)
    mat = rec16.data[:, :6]

    _write_dat(
        OUT / "07_nh3h2_curves.dat",
        [
            f"Dataset 3: NH3/H2 Gas mixture ({rec16.name}, label: {rec16.label}, N=1501 baris tersimpan)",
            "PENTING: Sumbu horizontal adalah indeks baris tersimpan (tanpa Ts / tanpa satuan waktu yang direka).",
        ],
        ["stored_row_idx", "S01", "S02", "S03", "S04", "S05", "S06"],
        [[int(idx[i]), *mat[i].tolist()] for i in range(len(idx))],
    )

    df_reg = pd.read_csv(RES / "nh3h2_regression.csv")
    _write_dat(
        OUT / "07_nh3h2_regression.dat",
        [
            "Hasil regresi Ridge Leave-One-Out (alpha=0.5) pada 35 campuran NH3 dan H2 (satuan konsentrasi unit sumber)",
        ],
        ["mix_id", "true_nh3", "pred_nh3", "true_h2", "pred_h2"],
        df_reg[["mix_id", "true_nh3", "pred_nh3", "true_h2", "pred_h2"]].values.tolist(),
    )


def export_08_fruit(cache) -> None:
    dt = np.asarray(cache["fruit_apple_mq135_dt"], dtype=np.float64)
    # Seluruh dt Apple MQ135 bernilai positif (min=33 s, median=68 s, max=254640 s)
    pos_idx = np.arange(1, len(dt) + 1, dtype=int)
    _write_dat(
        OUT / "08_fruit_apple_dt.dat",
        [
            "Dataset 8: Fruit/vegetable quality (Apple MQ135, 1229 selisih timestamp berurutan)",
            f"Min dt = {dt.min():.1f} s, Median dt = {np.median(dt):.1f} s, Max dt = {dt.max():.1f} s ({dt.max()/3600.0:.2f} jam).",
            "Membuktikan pencuplikan sangat tidak seragam sehingga FFT uniform global dilarang diterapkan langsung.",
        ],
        ["pair_idx", "dt_s", "dt_min"],
        [[pos_idx[i], dt[i], dt[i] / 60.0] for i in range(len(dt))],
    )

    df_aud = pd.read_csv(RES / "fruit_all40_audit.csv")
    mq135_aud = df_aud[df_aud["sensor"] == "mq135"].reset_index(drop=True)
    _write_dat(
        OUT / "08_fruit_mq135_commodities.dat",
        [
            "Ringkasan median vs maksimum selisih timestamp dt (detik) kanal MQ135 lintas 10 komoditas",
        ],
        ["idx", "commodity", "dt_obj_median_s", "dt_obj_max_s", "n_rows"],
        [
            [i + 1, r["commodity"], max(float(r["dt_obj_median_s"]), 1.0), max(float(r["dt_obj_max_s"]), 1.0), r["n_rows"]]
            for i, r in mq135_aud.iterrows()
        ],
    )


def export_09_benchmark() -> None:
    df = pd.read_csv(RES / "benchmark.csv")
    pretty_map = {
        "convolve_M101": "Convolve_MA(101)",
        "fft_radix2": "FFT_Radix2",
        "dft_direct": "DFT_Direct(512)",
        "lfilter_butter4": "lfilter_Butter4",
        "filtfilt_butter4": "filtfilt_Butter4",
        "median_k9": "Median(k=9)",
        "hampel_k9": "Hampel(k=9)",
    }
    rows = []
    for i, r in df.iterrows():
        lbl = pretty_map.get(str(r["op"]), str(r["op"]))
        rows.append([
            i + 1,
            lbl,
            int(r["n"]),
            float(r["python_us"]),
            float(r["rust_pyo3_us"]),
            float(r["rust_native_us"]),
            float(r["speedup_pyo3"]),
            float(r["speedup_native"]),
        ])
    _write_dat(
        OUT / "09_benchmark.dat",
        [
            "Perbandingan waktu komputasi rata-rata (mikrodetik) Python/NumPy vs Rust (PyO3) vs Rust Native CLI",
            "Diambil langsung dari results/benchmark.csv (N=4096, kecuali DFT langsung N=512).",
        ],
        ["idx", "op_label", "n", "python_us", "rust_pyo3_us", "rust_native_us", "speedup_pyo3", "speedup_native"],
        rows,
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (RES / "gnuplot_figures").mkdir(parents=True, exist_ok=True)
    _ = json.loads((RES / "analysis_metrics.json").read_text(encoding="utf-8"))
    cache = np.load(RES / "plot_cache.npz", allow_pickle=True)

    export_01_beef(cache)
    export_02_pork(cache)
    export_03_explosives(cache)
    export_04_polymer(cache)
    export_05_staircase(cache)
    export_06_calibration(cache)
    export_07_nh3h2(cache)
    export_08_fruit(cache)
    export_09_benchmark()

    files = sorted(OUT.glob("*.dat"))
    print(f"Berhasil mengekspor {len(files)} berkas data Gnuplot ke {OUT}:")
    for p in files:
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
