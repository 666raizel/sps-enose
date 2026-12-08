"""enose_sps.pipeline -- pipeline DSP terpadu per kanal, per rekaman, dan GUI.

1. ``process_channel`` / ``process_recording``:
   Hampel (hapus spike) -> Butterworth low-pass filtfilt (fase nol)
   -> koreksi baseline -> ekstraksi 9 fitur respons.
2. ``run``:
   Rantai interaktif GUI E-Nose Signal Lab (Bab 6 Modul) yang mendukung 11 opsi
   filter (`none`, `moving_average`, `gaussian`, `savgol`, `fir_lowpass`,
   `fir_highpass`, `fir_bandstop`, `butter_lowpass`, `butter_highpass`,
   `median`, `hampel`), 4 mode baseline (`none`, `difference`, `relative`,
   `fractional`), 4 jendela spektrum (`rect`, `hann`, `hamming`, `blackman`),
   opsi fase-nol (`filtfilt`) vs kausal (`lfilter`), serta kesetaraan penuh
   antara mesin `Python (NumPy)` dan `Rust (PyO3)`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from . import dsp as py_dsp
from .backend import HAS_RUST_PYO3, get_backend

FILTER_ITEMS: Tuple[Tuple[str, str], ...] = (
    ("none", "None (pass-through)"),
    ("moving_average", "Moving average (FIR)"),
    ("gaussian", "Gaussian kernel (FIR)"),
    ("savgol", "Savitzky-Golay polynomial"),
    ("fir_lowpass", "Windowed FIR low-pass"),
    ("fir_highpass", "Windowed FIR high-pass"),
    ("fir_bandstop", "Windowed FIR band-stop"),
    ("butter_lowpass", "Butterworth IIR low-pass"),
    ("butter_highpass", "Butterworth IIR high-pass"),
    ("median", "Median filter (non-linear)"),
    ("hampel", "Hampel outlier filter"),
)

FILTER_KEYS: Tuple[str, ...] = tuple(k for k, _ in FILTER_ITEMS)
BASELINE_MODES: Tuple[str, ...] = ("none", "difference", "relative", "fractional")
SPECTRUM_WINDOWS: Tuple[str, ...] = ("rect", "hann", "hamming", "blackman")


@dataclass
class PipelineConfig:
    hampel_k: int = 3
    nsigma: float = 3.0
    cutoff: float = 0.0
    order: int = 4
    n_base: int = 10
    baseline_mode: str = "difference"


def process_channel(
    x,
    fs: float,
    cfg: PipelineConfig | None = None,
    backend: str = "python",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Proses satu kanal sinyal e-nose dan kembalikan (sinyal_terproses, dict_fitur)."""
    if cfg is None:
        cfg = PipelineConfig()
    x = np.ascontiguousarray(x, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("process_channel: input harus 1-D tidak kosong")

    if backend == "rust" or (backend == "auto" and HAS_RUST_PYO3):
        be = get_backend("rust")
        return be.process_channel(
            x, fs,
            hampel_k=cfg.hampel_k, nsigma=cfg.nsigma,
            cutoff=cfg.cutoff, order=cfg.order,
            n_base=cfg.n_base, baseline_mode=cfg.baseline_mode,
        )

    be = py_dsp
    y = x.copy()
    if cfg.hampel_k > 0 and len(y) > 2 * cfg.hampel_k:
        y = be.hampel(y, cfg.hampel_k, cfg.nsigma)
    padlen = 3 * (cfg.order + 1)
    if cfg.cutoff > 0.0 and cfg.cutoff < fs / 2.0 and cfg.order > 0 and len(y) > padlen:
        b, a = be.butter(cfg.order, cfg.cutoff, fs, "lowpass")
        y = be.filtfilt(b, a, y)
    y = be.baseline_correct(y, cfg.n_base, cfg.baseline_mode)
    feats = be.response_features(y, 1.0 / fs)
    return y, feats


def process_recording(
    data_2d: np.ndarray,
    channels: list[str],
    fs: float,
    cfg: PipelineConfig | None = None,
    backend: str = "auto",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Proses matriks sinyal (N, C) dan kembalikan (Y_proc, flat_feature_dict)."""
    if cfg is None:
        cfg = PipelineConfig()
    N, C = data_2d.shape
    Y = np.empty((N, C), dtype=np.float64)
    all_feats: Dict[str, float] = {}
    for c, name in enumerate(channels):
        yc, fc = process_channel(data_2d[:, c], fs, cfg, backend=backend)
        Y[:, c] = yc
        for fk, fv in fc.items():
            all_feats[f"{name}__{fk}"] = fv
    return Y, all_feats


def _apply_linear_py(b: np.ndarray, a: np.ndarray, x: np.ndarray, zero_phase: bool) -> np.ndarray:
    n = len(x)
    if zero_phase and n > 3:
        padlen = min(3 * max(len(a), len(b)), n - 2)
        return py_dsp.filtfilt(b, a, x, padlen=padlen)
    return py_dsp.lfilter(b, a, x)


def _onesided_amp_db_py(x: np.ndarray, w: np.ndarray, w_sum: float, nfft: int) -> np.ndarray:
    X = py_dsp.fft(x * w, nfft)[: nfft // 2 + 1]
    amp = np.abs(X) / w_sum
    if nfft % 2 == 0:
        amp[1:-1] *= 2.0
    else:
        amp[1:] *= 2.0
    db = 20.0 * np.log10(np.maximum(amp, 1e-12))
    return np.maximum(db, -100.0)


def run(
    x,
    fs: float,
    baseline: str = "none",
    n_base: int = 10,
    filt: str = "butter_lowpass",
    size: int = 15,
    cutoff: float = 0.10,
    order: int = 4,
    sigma: float = 3.0,
    zero_phase: bool = True,
    spec_win: str = "hann",
    backend: str = "python",
) -> Dict[str, object]:
    """Jalankan pipeline interaktif GUI E-Nose Signal Lab pada sinyal 1-D.

    Parameter ``cutoff`` adalah fraksi Nyquist di dalam (0, 1).
    Mengembalikan dict berisi ``raw_base``, ``filtered``, ``spec_f``, ``spec_x``,
    ``spec_y``, ``resp_f``, ``resp_db``, ``features``, ``spectral_centroid_bin``,
    ``snr_db``, ``taps_b``, ``taps_a``, dan ``elapsed_ms``.
    """
    x_arr = np.ascontiguousarray(x, dtype=np.float64)
    if x_arr.ndim != 1 or len(x_arr) < 2:
        raise ValueError("pipeline.run: panjang sinyal minimal 2 sampel")
    if fs <= 0.0:
        raise ValueError("pipeline.run: fs harus > 0")

    bname = backend.lower()
    use_rust = bname == "rust" or (bname == "auto" and HAS_RUST_PYO3)

    t0 = time.perf_counter()
    if use_rust:
        be = get_backend("rust")
        out = be.run_pipeline(
            x_arr, fs=fs, baseline=baseline, n_base=n_base,
            filt=filt, size=size, cutoff=cutoff, order=order,
            sigma=sigma, zero_phase=zero_phase, spec_win=spec_win,
        )
        out["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
        out["backend"] = "rust"
        return out

    n = len(x_arr)
    y_base = py_dsp.baseline_correct(x_arr, max(1, int(n_base)), baseline)
    nyq = fs * 0.5
    c = min(max(float(cutoff), 0.005), 0.98)
    ord_i = min(max(int(order), 1), 10)
    sig = min(max(float(sigma), 0.2), 100.0)
    size_i = max(1, int(size))
    fkey = filt.lower()

    linear = True
    resp_passes = 1.0
    if fkey == "none":
        b = np.array([1.0])
        a = np.array([1.0])
        y_filt = y_base.copy()
        taps_b, taps_a = 1, 1
    elif fkey == "moving_average":
        m = min(max(1, size_i), n)
        b = py_dsp.moving_average_kernel(m)
        a = np.array([1.0])
        y_filt = y_base.copy() if m == 1 else _apply_linear_py(b, a, y_base, zero_phase)
        resp_passes = 2.0 if (zero_phase and m > 1 and n > 3) else 1.0
        taps_b, taps_a = len(b), 1
    elif fkey == "gaussian":
        b = py_dsp.gaussian_kernel(sig, 4.0)
        a = np.array([1.0])
        y_filt = _apply_linear_py(b, a, y_base, zero_phase)
        resp_passes = 2.0 if (zero_phase and n > 3) else 1.0
        taps_b, taps_a = len(b), 1
    elif fkey == "savgol":
        w = max(3, size_i | 1)
        if w > n:
            w = n if n % 2 == 1 else (n - 1)
        if w < 3:
            b = np.array([1.0])
            a = np.array([1.0])
            y_filt = y_base.copy()
            taps_b, taps_a = 1, 1
        else:
            p = min(ord_i, w - 1)
            b = py_dsp.savgol_coeffs(w, p, 0, 1.0)
            a = np.array([1.0])
            if zero_phase:
                y_filt = py_dsp.savgol_filter(y_base, w, p, 0, 1.0)
            else:
                y_filt = py_dsp.lfilter(b, a, y_base)
            taps_b, taps_a = len(b), 1
    elif fkey in ("fir_lowpass", "fir_highpass", "fir_bandstop"):
        nt = max(3, size_i | 1)
        if fkey == "fir_lowpass":
            b = py_dsp.fir_design(nt, c * nyq, fs=fs, kind="lowpass", win="hamming")
        elif fkey == "fir_highpass":
            b = py_dsp.fir_design(nt, c * nyq, fs=fs, kind="highpass", win="hamming")
        else:
            half_bw = min(0.08, 0.45 * min(c, 1.0 - c))
            b = py_dsp.fir_design(
                nt, [(c - half_bw) * nyq, (c + half_bw) * nyq],
                fs=fs, kind="bandstop", win="hamming",
            )
        a = np.array([1.0])
        y_filt = _apply_linear_py(b, a, y_base, zero_phase)
        resp_passes = 2.0 if (zero_phase and n > 3) else 1.0
        taps_b, taps_a = nt, 1
    elif fkey in ("butter_lowpass", "butter_highpass"):
        bkind = "lowpass" if fkey == "butter_lowpass" else "highpass"
        b, a = py_dsp.butter(ord_i, c * nyq, fs=fs, kind=bkind)
        y_filt = _apply_linear_py(b, a, y_base, zero_phase)
        resp_passes = 2.0 if (zero_phase and n > 3) else 1.0
        taps_b, taps_a = len(b), len(a)
    elif fkey == "median":
        k = max(3, size_i | 1)
        if k > n:
            k = n if n % 2 == 1 else max(1, n - 1)
        b = np.array([], dtype=np.float64)
        a = np.array([], dtype=np.float64)
        y_filt = py_dsp.median_filter(y_base, k)
        linear = False
        taps_b, taps_a = k, 0
    elif fkey == "hampel":
        max_k = max(1, (n - 1) // 2)
        k = min(max(1, size_i // 2), max_k)
        b = np.array([], dtype=np.float64)
        a = np.array([], dtype=np.float64)
        y_filt = py_dsp.hampel(y_base, k, sig)
        linear = False
        taps_b, taps_a = 2 * k + 1, 0
    else:
        raise ValueError(f"pipeline.run: filter tidak dikenal: {filt}")

    nfft = max(64, py_dsp.next_pow2(n))
    w_fft = py_dsp.window(spec_win, n, sym=False)
    w_sum = max(float(np.sum(w_fft)), 1e-15)
    spec_f = np.arange(nfft // 2 + 1, dtype=np.float64) * fs / nfft
    spec_x = _onesided_amp_db_py(y_base, w_fft, w_sum, nfft)
    spec_y = _onesided_amp_db_py(y_filt, w_fft, w_sum, nfft)

    if linear:
        resp_f, H = py_dsp.freqz(b, a, n=256, fs=fs)
        resp_db = np.maximum(resp_passes * 20.0 * np.log10(np.maximum(np.abs(H), 1e-12)), -120.0)
    else:
        resp_f = np.array([], dtype=np.float64)
        resp_db = np.array([], dtype=np.float64)

    feats = py_dsp.response_features(y_filt, 1.0 / fs)
    nfft_c = py_dsp.next_pow2(n)
    Yk = np.abs(py_dsp.fft(y_filt - np.mean(y_filt), nfft_c)[: nfft_c // 2 + 1])
    c_den = float(np.sum(Yk))
    centroid_bin = float(np.sum(np.arange(len(Yk), dtype=np.float64) * Yk) / c_den) if c_den > 0.0 else 0.0

    var_f = float(np.var(y_filt))
    var_r = float(np.var(y_base - y_filt))
    if var_r <= 1e-30:
        snr_db = 120.0
    elif var_f <= 1e-30:
        snr_db = -120.0
    else:
        snr_db = float(10.0 * np.log10(var_f / var_r))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "raw_base": y_base,
        "filtered": y_filt,
        "spec_f": spec_f,
        "spec_x": spec_x,
        "spec_y": spec_y,
        "resp_f": resp_f,
        "resp_db": resp_db,
        "features": feats,
        "spectral_centroid_bin": centroid_bin,
        "snr_db": snr_db,
        "taps_b": taps_b,
        "taps_a": taps_a,
        "elapsed_ms": elapsed_ms,
        "backend": "python",
    }
