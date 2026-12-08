"""Kontrak pengujian kesetaraan numerik: NumPy (enose_sps.dsp) vs SciPy vs Rust (enose_dsp).

Toleransi wajib sesuai SPEC: rtol=1e-5, atol=1e-8.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.ndimage as nd
import scipy.signal as ss

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from enose_sps import backend, dsp, pipeline  # noqa: E402

RTOL = 1e-5
ATOL = 1e-8


@pytest.fixture(scope="module")
def signals():
    rng = np.random.default_rng(42)
    t = np.arange(512, dtype=np.float64)
    # Respons e-nose sintetis: eksponensial + sinus + derau + spike
    clean = 2.0 + 3.5 * (1.0 - np.exp(-t / 60.0)) + 0.3 * np.sin(2 * np.pi * 0.04 * t)
    noisy = clean + 0.15 * rng.standard_normal(512)
    spiky = noisy.copy()
    spiky[[40, 120, 260, 410]] += np.array([6.0, -5.5, 7.0, -6.0])
    short = rng.standard_normal(128)
    kernel = rng.standard_normal(21)
    return {
        "clean": clean,
        "noisy": noisy,
        "spiky": spiky,
        "short": short,
        "kernel": kernel,
    }


@pytest.fixture(scope="module")
def rust():
    assert backend.HAS_RUST_PYO3, "Binding PyO3 enose_dsp harus terpasang untuk uji silang"
    return backend.get_backend("rust")


def _assert_close(a, b, msg: str = ""):
    np.testing.assert_allclose(a, b, rtol=RTOL, atol=ATOL, err_msg=msg)


# ===========================================================================
# 1. Konvolusi (Materi 1)
# ===========================================================================
@pytest.mark.parametrize("mode", ["full", "same", "valid"])
def test_convolve_numpy_scipy_rust(signals, rust, mode):
    x, h = signals["noisy"], signals["kernel"]
    ref = ss.convolve(x, h, mode=mode, method="direct")
    py = dsp.convolve(x, h, mode=mode)
    rs = rust.convolve(x, h, mode=mode)
    _assert_close(py, ref, f"py vs scipy convolve({mode})")
    _assert_close(rs, py, f"rust vs py convolve({mode})")


def test_convolve_algebraic_properties(signals, rust):
    x = signals["short"]
    h = np.array([1.0, -1.0, 2.0])
    # Contoh analitis manual x=[1,2,3], h=[1,-1,2] -> [1, 1, 3, 1, 6]
    _assert_close(dsp.convolve([1, 2, 3], h, "full"), [1.0, 1.0, 3.0, 1.0, 6.0])
    _assert_close(rust.convolve([1, 2, 3], h, "full"), [1.0, 1.0, 3.0, 1.0, 6.0])
    # Identitas impuls & komutatif
    delta = np.array([1.0])
    _assert_close(dsp.convolve(x, delta, "full"), x)
    _assert_close(dsp.convolve(x, h, "full"), dsp.convolve(h, x, "full"))
    _assert_close(rust.convolve(x, h, "full"), rust.convolve(h, x, "full"))


def test_kernels_ma_gaussian(rust):
    for M in [1, 5, 15, 61]:
        py = dsp.moving_average_kernel(M)
        rs = rust.moving_average_kernel(M)
        assert abs(py.sum() - 1.0) < 1e-12
        _assert_close(rs, py, f"MA M={M}")

    for sigma in [1.0, 2.5, 10.0]:
        py = dsp.gaussian_kernel(sigma)
        rs = rust.gaussian_kernel(sigma)
        r = int(4.0 * sigma + 0.5)
        ref = ss.windows.gaussian(2 * r + 1, sigma)
        ref /= ref.sum()
        _assert_close(py, ref, f"gaussian py vs scipy sigma={sigma}")
        _assert_close(rs, py, f"gaussian rust vs py sigma={sigma}")


@pytest.mark.parametrize("w,p,d,dt", [(5, 2, 0, 1.0), (11, 3, 0, 1.0), (15, 3, 1, 0.5), (21, 4, 2, 2.0)])
def test_savgol_numpy_scipy_rust(signals, rust, w, p, d, dt):
    x = signals["noisy"]
    c_ref = ss.savgol_coeffs(w, p, deriv=d, delta=dt)
    c_py = dsp.savgol_coeffs(w, p, d, dt)
    c_rs = rust.savgol_coeffs(w, p, d, dt)
    _assert_close(c_py, c_ref, "savgol_coeffs py vs scipy")
    _assert_close(c_rs, c_py, "savgol_coeffs rust vs py")

    y_ref = ss.savgol_filter(x, w, p, deriv=d, delta=dt, mode="interp")
    y_py = dsp.savgol_filter(x, w, p, d, dt)
    y_rs = rust.savgol_filter(x, w, p, d, dt)
    _assert_close(y_py, y_ref, "savgol_filter py vs scipy")
    _assert_close(y_rs, y_py, "savgol_filter rust vs py")


def test_xcorr_numpy_scipy_rust(signals, rust):
    x, y = signals["short"], signals["kernel"]
    ref = ss.correlate(x, y, mode="full", method="direct")
    py = dsp.xcorr(x, y)
    rs = rust.xcorr(x, y)
    _assert_close(py, ref, "xcorr py vs scipy")
    _assert_close(rs, py, "xcorr rust vs py")


# ===========================================================================
# 2. Spektral (Materi 2)
# ===========================================================================
def test_dft_fft_ifft_parseval(signals, rust):
    # Analitis 4-titik [1, 0, -1, 0] -> [0, 2, 0, 2]
    _assert_close(dsp.dft([1, 0, -1, 0]), [0, 2, 0, 2])
    _assert_close(rust.dft([1, 0, -1, 0]), [0, 2, 0, 2])

    x128 = signals["short"]
    ref = np.fft.fft(x128)
    _assert_close(dsp.dft(x128), ref, "dft py vs numpy")
    _assert_close(rust.dft(x128), ref, "dft rust vs numpy")

    # Teorema Parseval
    X = dsp.fft(x128, 128)
    _assert_close(np.sum(np.abs(x128) ** 2), np.sum(np.abs(X) ** 2) / len(x128), "Parseval")

    for nfft in [128, 256, 100, 127, 512]:
        ref_f = np.fft.fft(x128, n=nfft)
        py_f = dsp.fft(x128, nfft)
        rs_f = rust.fft(x128, nfft)
        _assert_close(py_f, ref_f, f"fft py nfft={nfft}")
        _assert_close(rs_f, py_f, f"fft rust nfft={nfft}")

        py_i = dsp.ifft(py_f)
        rs_i = rust.ifft(rs_f)
        _assert_close(py_i, np.fft.ifft(ref_f), f"ifft py nfft={nfft}")
        _assert_close(rs_i, py_i, f"ifft rust nfft={nfft}")


def test_goertzel_numpy_scipy_rust(signals, rust):
    x = signals["short"]
    X = np.fft.fft(x)
    for k in [0, 1, 7, 32, 64, 127]:
        py = dsp.goertzel(x, k)
        rs = rust.goertzel(x, k)
        _assert_close(py, X[k], f"goertzel py k={k}")
        _assert_close(rs, py, f"goertzel rust k={k}")


@pytest.mark.parametrize("wname,sc_name", [
    ("rect", "boxcar"),
    ("hann", "hann"),
    ("hamming", "hamming"),
    ("blackman", "blackman"),
])
@pytest.mark.parametrize("N,sym", [(64, True), (64, False), (63, True), (63, False)])
def test_window_numpy_scipy_rust(rust, wname, sc_name, N, sym):
    ref = ss.get_window(sc_name, N, fftbins=not sym)
    py = dsp.window(wname, N, sym=sym)
    rs = rust.window(wname, N, sym=sym)
    _assert_close(py, ref, f"window py {wname} N={N} sym={sym}")
    _assert_close(rs, py, f"window rust {wname} N={N} sym={sym}")


@pytest.mark.parametrize("win,nfft", [("rect", None), ("hann", 512), ("hamming", 1024)])
def test_periodogram_numpy_scipy_rust(signals, rust, win, nfft):
    x = signals["noisy"]
    sc_win = "boxcar" if win == "rect" else win
    f_ref, P_ref = ss.periodogram(x, fs=2.0, window=sc_win, nfft=nfft)
    f_py, P_py = dsp.periodogram(x, fs=2.0, win=win, nfft=nfft)
    f_rs, P_rs = rust.periodogram(x, fs=2.0, win=win, nfft=nfft)
    _assert_close(f_py, f_ref)
    _assert_close(P_py, P_ref, f"periodogram py vs scipy ({win})")
    _assert_close(f_rs, f_py)
    _assert_close(P_rs, P_py, f"periodogram rust vs py ({win})")


@pytest.mark.parametrize("win,nperseg,noverlap,nfft", [
    ("hann", 128, None, None),
    ("hamming", 100, 30, 256),
    ("blackman", 64, 48, 128),
])
def test_welch_numpy_scipy_rust(signals, rust, win, nperseg, noverlap, nfft):
    x = signals["noisy"]
    f_ref, P_ref = ss.welch(x, fs=4.0, window=win, nperseg=nperseg, noverlap=noverlap, nfft=nfft)
    f_py, P_py = dsp.welch(x, fs=4.0, win=win, nperseg=nperseg, noverlap=noverlap, nfft=nfft)
    f_rs, P_rs = rust.welch(x, fs=4.0, win=win, nperseg=nperseg, noverlap=noverlap, nfft=nfft)
    _assert_close(f_py, f_ref)
    _assert_close(P_py, P_ref, "welch py vs scipy")
    _assert_close(f_rs, f_py)
    _assert_close(P_rs, P_py, "welch rust vs py")


@pytest.mark.parametrize("nperseg,noverlap", [(64, 32), (100, 75)])
def test_stft_numpy_scipy_rust(signals, rust, nperseg, noverlap):
    x = signals["noisy"]
    f_ref, t_ref, Z_ref = ss.stft(x, fs=2.0, window="hann", nperseg=nperseg, noverlap=noverlap)
    f_py, t_py, Z_py = dsp.stft(x, fs=2.0, win="hann", nperseg=nperseg, noverlap=noverlap)
    f_rs, t_rs, Z_rs = rust.stft(x, fs=2.0, win="hann", nperseg=nperseg, noverlap=noverlap)
    _assert_close(f_py, f_ref)
    _assert_close(t_py, t_ref)
    _assert_close(Z_py, Z_ref, "stft py vs scipy")
    _assert_close(f_rs, f_py)
    _assert_close(t_rs, t_py)
    _assert_close(Z_rs, Z_py, "stft rust vs py")


# ===========================================================================
# 3. Filter Digital (Materi 3)
# ===========================================================================
@pytest.mark.parametrize("numtaps,cutoff,fs,kind,win,pz", [
    (51, 0.2, 2.0, "lowpass", "hamming", True),
    (51, 10.0, 100.0, "highpass", "hann", False),
    (50, [5.0, 15.0], 100.0, "bandpass", "hamming", False),
    (51, [5.0, 15.0], 100.0, "bandstop", "blackman", True),
])
def test_fir_design_numpy_scipy_rust(rust, numtaps, cutoff, fs, kind, win, pz):
    ref = ss.firwin(numtaps, cutoff, fs=fs, pass_zero=pz, window=win)
    py = dsp.fir_design(numtaps, cutoff, fs=fs, kind=kind, win=win)
    rs = rust.fir_design(numtaps, cutoff, fs=fs, kind=kind, win=win)
    _assert_close(py, ref, f"fir_design py {kind}")
    _assert_close(rs, py, f"fir_design rust {kind}")


@pytest.mark.parametrize("kind,cutoff", [
    ("lowpass", 5.0),
    ("highpass", 5.0),
    ("bandpass", [3.0, 10.0]),
    ("bandstop", [3.0, 10.0]),
])
@pytest.mark.parametrize("order", [1, 2, 4])
def test_butter_numpy_scipy_rust(rust, kind, cutoff, order):
    b_ref, a_ref = ss.butter(order, cutoff, btype=kind, fs=50.0)
    b_py, a_py = dsp.butter(order, cutoff, fs=50.0, kind=kind)
    b_rs, a_rs = rust.butter(order, cutoff, fs=50.0, kind=kind)
    _assert_close(b_py, b_ref, f"butter b py {kind} o={order}")
    _assert_close(a_py, a_ref, f"butter a py {kind} o={order}")
    _assert_close(b_rs, b_py, f"butter b rust {kind} o={order}")
    _assert_close(a_rs, a_py, f"butter a rust {kind} o={order}")


def test_lfilter_zi_filtfilt_freqz(signals, rust):
    x = signals["noisy"]
    b, a = dsp.butter(4, 0.08, fs=1.0, kind="lowpass")

    # lfilter tanpa zi
    y_ref = ss.lfilter(b, a, x)
    y_py = dsp.lfilter(b, a, x)
    y_rs = rust.lfilter(b, a, x)
    _assert_close(y_py, y_ref, "lfilter py vs scipy")
    _assert_close(y_rs, y_py, "lfilter rust vs py")

    # lfilter_zi & lfilter dengan zi
    zi_ref = ss.lfilter_zi(b, a)
    zi_py = dsp.lfilter_zi(b, a)
    zi_rs = rust.lfilter_zi(b, a)
    _assert_close(zi_py, zi_ref, "lfilter_zi py vs scipy")
    _assert_close(zi_rs, zi_py, "lfilter_zi rust vs py")

    yz_ref, zf_ref = ss.lfilter(b, a, x, zi=zi_ref * x[0])
    yz_py, zf_py = dsp.lfilter(b, a, x, zi=zi_py * x[0])
    yz_rs, zf_rs = rust.lfilter(b, a, x, zi=zi_rs * x[0])
    _assert_close(yz_py, yz_ref, "lfilter(zi) py vs scipy")
    _assert_close(zf_py, zf_ref, "lfilter zf py vs scipy")
    _assert_close(yz_rs, yz_py, "lfilter(zi) rust vs py")
    _assert_close(zf_rs, zf_py, "lfilter zf rust vs py")

    # filtfilt IIR & FIR
    ff_ref = ss.filtfilt(b, a, x)
    ff_py = dsp.filtfilt(b, a, x)
    ff_rs = rust.filtfilt(b, a, x)
    _assert_close(ff_py, ff_ref, "filtfilt IIR py vs scipy")
    _assert_close(ff_rs, ff_py, "filtfilt IIR rust vs py")

    hf = dsp.fir_design(31, 0.2, fs=2.0)
    _assert_close(dsp.filtfilt(hf, [1.0], x), ss.filtfilt(hf, [1.0], x), "filtfilt FIR py vs scipy")
    _assert_close(rust.filtfilt(hf, [1.0], x), dsp.filtfilt(hf, [1.0], x), "filtfilt FIR rust vs py")

    # freqz
    w_ref, H_ref = ss.freqz(b, a, worN=512, fs=10.0)
    w_py, H_py = dsp.freqz(b, a, n=512, fs=10.0)
    w_rs, H_rs = rust.freqz(b, a, n=512, fs=10.0)
    _assert_close(w_py, w_ref)
    _assert_close(H_py, H_ref, "freqz py vs scipy")
    _assert_close(w_rs, w_py)
    _assert_close(H_rs, H_py, "freqz rust vs py")


@pytest.mark.parametrize("k", [3, 5, 9])
def test_median_and_hampel(signals, rust, k):
    x = signals["spiky"]
    # median vs scipy.ndimage
    m_ref = nd.median_filter(x, size=k, mode="nearest")
    m_py = dsp.median_filter(x, k)
    m_rs = rust.median_filter(x, k)
    _assert_close(m_py, m_ref, f"median py k={k}")
    _assert_close(m_rs, m_py, f"median rust k={k}")

    # hampel py vs rust & deteksi spike
    h_py = dsp.hampel(x, k, nsigma=3.0)
    h_rs = rust.hampel(x, k, nsigma=3.0)
    _assert_close(h_rs, h_py, f"hampel rust vs py k={k}")
    # Spike pada indeks 40, 120, 260, 410 harus teredam jauh
    for idx in [40, 120, 260, 410]:
        assert abs(h_py[idx] - signals["clean"][idx]) < 1.0


# ===========================================================================
# 4. Khusus E-Nose & Pipeline Lengkap + CLI
# ===========================================================================
@pytest.mark.parametrize("mode", ["none", "difference", "relative", "fractional", "ratio", "log"])
def test_baseline_correct(signals, rust, mode):
    x = signals["clean"]
    py = dsp.baseline_correct(x, 20, mode=mode)
    rs = rust.baseline_correct(x, 20, mode=mode)
    _assert_close(rs, py, f"baseline_correct {mode}")


@pytest.mark.parametrize("fkey", list(pipeline.FILTER_KEYS))
@pytest.mark.parametrize("zero_phase", [True, False])
def test_gui_pipeline_run_all_filters_py_vs_rust(signals, fkey, zero_phase):
    x = signals["spiky"]
    out_py = pipeline.run(
        x, fs=2.0, baseline="difference", n_base=15,
        filt=fkey, size=15, cutoff=0.18, order=4, sigma=2.5,
        zero_phase=zero_phase, spec_win="hann", backend="python",
    )
    out_rs = pipeline.run(
        x, fs=2.0, baseline="difference", n_base=15,
        filt=fkey, size=15, cutoff=0.18, order=4, sigma=2.5,
        zero_phase=zero_phase, spec_win="hann", backend="rust",
    )
    for arr_key in ("raw_base", "filtered", "spec_f", "spec_x", "spec_y", "resp_f", "resp_db"):
        _assert_close(out_rs[arr_key], out_py[arr_key], f"pipeline.run {fkey} zp={zero_phase} [{arr_key}]")
    for fk in dsp.FEATURE_NAMES:
        _assert_close(out_rs["features"][fk], out_py["features"][fk], f"pipeline.run {fkey} feat {fk}")
    _assert_close(out_rs["spectral_centroid_bin"], out_py["spectral_centroid_bin"], f"centroid_bin {fkey}")
    _assert_close(out_rs["snr_db"], out_py["snr_db"], f"snr_db {fkey}")
    assert out_rs["taps_b"] == out_py["taps_b"]
    assert out_rs["taps_a"] == out_py["taps_a"]


def test_response_features_and_full_pipeline(signals, rust):
    x = signals["spiky"]
    y0 = dsp.baseline_correct(x, 20, "relative")
    f_py = dsp.response_features(y0, dt=0.5)
    f_rs = rust.response_features(y0, dt=0.5)
    assert tuple(f_py.keys()) == dsp.FEATURE_NAMES
    for k in dsp.FEATURE_NAMES:
        _assert_close(f_rs[k], f_py[k], f"feature {k}")

    # Pipeline lengkap (Hampel -> Butterworth filtfilt -> baseline -> 9 fitur)
    cfg = pipeline.PipelineConfig(
        hampel_k=4, nsigma=3.0, cutoff=0.1, order=4, n_base=20, baseline_mode="relative"
    )
    yp, fp = pipeline.process_channel(x, fs=2.0, cfg=cfg, backend="python")
    yr, fr = pipeline.process_channel(x, fs=2.0, cfg=cfg, backend="rust")
    _assert_close(yr, yp, "pipeline sinyal rust vs python")
    for k in dsp.FEATURE_NAMES:
        _assert_close(fr[k], fp[k], f"pipeline fitur {k} rust vs python")


def test_enose_cli_end_to_end(tmp_path, signals):
    assert backend.HAS_RUST_CLI, "Binary enose-cli harus sudah terkompilasi"
    csv_in = tmp_path / "sample.csv"
    t = np.arange(len(signals["spiky"])) * 0.5
    lines = ["# dataset=synth; name=test; label=A; fs=2.0", "time_s,S1,S2"]
    for ti, s1, s2 in zip(t, signals["spiky"], signals["clean"]):
        lines.append(f"{ti},{s1:.10f},{s2:.10f}")
    csv_in.write_text("\n".join(lines) + "\n", encoding="utf-8")

    info = backend.run_cli(["info", str(csv_in)])
    assert "fs (Hz)" in info and "2" in info

    feat_csv = tmp_path / "feats.csv"
    backend.run_cli([
        "features", str(csv_in),
        "--hampel", "4", "--nsigma", "3.0", "--cutoff", "0.1",
        "--order", "4", "--nbase", "20", "--mode", "relative",
        "--out", str(feat_csv),
    ])
    rows = feat_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 3  # header + S1 + S2
    vals_s1 = [float(v) for v in rows[1].split(",")[1:]]
    cfg = pipeline.PipelineConfig(hampel_k=4, nsigma=3.0, cutoff=0.1, order=4, n_base=20, baseline_mode="relative")
    _, fp = pipeline.process_channel(signals["spiky"], fs=2.0, cfg=cfg, backend="python")
    _assert_close(vals_s1, [fp[k] for k in dsp.FEATURE_NAMES], "CLI features vs Python")


def test_gui_backend_contract_and_export(tmp_path):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from gui import app as gui_app

    assert gui_app.QML_IMPORT_NAME == "com.its.enose"
    assert gui_app.QML_IMPORT_MAJOR_VERSION == 1

    be = gui_app.Backend()
    sdir = ROOT / "sample_data"
    sample_csv = sdir / "explosives__exp_003_Explosives.csv"
    assert be.openFile(str(sample_csv))
    assert be.fileName == "explosives__exp_003_Explosives.csv"
    assert "MOX1" in be.channels
    assert be.fs == 1.0

    be.setEngine("Python (NumPy)")
    be.process(0, "difference", "butter_lowpass", 15, 0.10, 4, 3.0, True, "hann")
    filt_py = np.asarray(be.filtData, dtype=np.float64)

    be.setEngine("Rust (PyO3)")
    be.process(0, "difference", "butter_lowpass", 15, 0.10, 4, 3.0, True, "hann")
    filt_rs = np.asarray(be.filtData, dtype=np.float64)
    _assert_close(filt_rs, filt_py, "GUI Backend filtData Rust vs Python")
    assert "compute time (ms)" in be.featureText
    assert len(be.specF) > 10 and len(be.respF) == 256

    out_csv = tmp_path / "gui_exported.csv"
    assert be.saveCsv(str(out_csv))
    lines = out_csv.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "time_s,raw,baseline,filtered"
    assert len(lines) == 301
