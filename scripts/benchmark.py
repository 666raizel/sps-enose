"""Benchmark waktu eksekusi rata-rata Python/NumPy vs Rust (PyO3 & native CLI).

Sesuai SPEC Bagian 4:
  N = 4096 (dan N = 512 untuk DFT langsung) untuk:
  1. Konvolusi M = 101
  2. FFT radix-2
  3. DFT langsung (N = 512)
  4. lfilter Butterworth orde 4
  5. filtfilt Butterworth orde 4
  6. Median k = 9
  7. Hampel k = 9

Hasil disimpan ke results/benchmark.csv.
"""
from __future__ import annotations

import csv
import io
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from enose_sps import backend, dsp  # noqa: E402


def make_signal(n: int) -> np.ndarray:
    """Sinyal deterministik identik dengan enose-cli bench."""
    s = 12345
    out = np.empty(n, dtype=np.float64)
    mask = (1 << 64) - 1
    for i in range(n):
        s = (s * 6364136223846793005 + 1442695040888963407) & mask
        u = (s >> 11) / float(1 << 53) - 0.5
        v = 1.0 - np.exp(-i / 300.0) + 0.1 * np.sin(0.05 * i) + 0.05 * u
        if i % 397 == 0:
            v += 2.0
        out[i] = v
    return out


def time_us(fn, reps: int) -> float:
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) * 1e6 / reps


def main():
    N = 4096
    N_DFT = 512
    reps_py = 30
    reps_rs = 100

    x = make_signal(N)
    xd = make_signal(N_DFT)
    h = dsp.moving_average_kernel(101)
    b, a = dsp.butter(4, 0.05, fs=1.0, kind="lowpass")

    rs = backend.get_backend("rust")

    # Jalankan juga native Rust via enose-cli bench agar overhead FFI PyO3 terlihat jelas
    native_map: dict[str, float] = {}
    if backend.HAS_RUST_CLI:
        cli_out = backend.run_cli(["bench", "--n", str(N), "--ndft", str(N_DFT), "--reps", str(reps_rs)])
        for row in csv.DictReader(io.StringIO(cli_out)):
            native_map[row["op"]] = float(row["rust_native_us"])

    cases = [
        ("convolve_M101", N,
         lambda: dsp.convolve(x, h, "same"),
         lambda: rs.convolve(x, h, "same"),
         reps_py, reps_rs),
        ("fft_radix2", N,
         lambda: dsp.fft(x, N),
         lambda: rs.fft(x, N),
         reps_py, reps_rs),
        ("dft_direct", N_DFT,
         lambda: dsp.dft(xd),
         lambda: rs.dft(xd),
         15, 30),
        ("lfilter_butter4", N,
         lambda: dsp.lfilter(b, a, x),
         lambda: rs.lfilter(b, a, x),
         reps_py, reps_rs),
        ("filtfilt_butter4", N,
         lambda: dsp.filtfilt(b, a, x),
         lambda: rs.filtfilt(b, a, x),
         reps_py, reps_rs),
        ("median_k9", N,
         lambda: dsp.median_filter(x, 9),
         lambda: rs.median_filter(x, 9),
         reps_py, reps_rs),
        ("hampel_k9", N,
         lambda: dsp.hampel(x, 9, 3.0),
         lambda: rs.hampel(x, 9, 3.0),
         reps_py, reps_rs),
    ]

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_csv = results_dir / "benchmark.csv"

    rows = []
    print(f"{'Operasi':<18} {'N':>5} {'Python(us)':>12} {'RustPyO3(us)':>13} {'RustNat(us)':>12} {'SpeedupPyO3':>12} {'SpeedupNat':>11}")
    print("-" * 88)
    for op, n_sz, f_py, f_rs, rp, rr in cases:
        # Cek kesetaraan sekalian
        np.testing.assert_allclose(f_rs(), f_py(), rtol=1e-5, atol=1e-8)
        t_py = time_us(f_py, rp)
        t_rs = time_us(f_rs, rr)
        t_nat = native_map.get(op, t_rs)
        sp_pyo3 = t_py / t_rs
        sp_nat = t_py / t_nat
        rows.append({
            "op": op,
            "n": n_sz,
            "python_us": round(t_py, 3),
            "rust_pyo3_us": round(t_rs, 3),
            "rust_native_us": round(t_nat, 3),
            "python_ms": round(t_py / 1000.0, 4),
            "rust_pyo3_ms": round(t_rs / 1000.0, 4),
            "rust_native_ms": round(t_nat / 1000.0, 4),
            "speedup_pyo3": round(sp_pyo3, 2),
            "speedup_native": round(sp_nat, 2),
        })
        print(f"{op:<18} {n_sz:>5} {t_py:>12.2f} {t_rs:>13.2f} {t_nat:>12.2f} {sp_pyo3:>11.2f}x {sp_nat:>10.2f}x")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nTersimpan: {out_csv}")


if __name__ == "__main__":
    main()
