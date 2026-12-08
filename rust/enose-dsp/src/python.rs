//! Binding PyO3 (`maturin build --release -F python`).
//!
//! Input array diterima lewat buffer protocol (float64 kontigu), output
//! dikembalikan sebagai `bytes` little-endian float64 (kompleks = re,im
//! berselang) agar konversi murah; pembungkus Python ada di
//! `enose_sps.backend`.
use crate::complex::C64;
use crate::{conv, features, filters, pipeline, spectral};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn err(e: String) -> PyErr {
    PyValueError::new_err(e)
}

fn vec_in(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let buf = PyBuffer::<f64>::get(obj)?;
    buf.to_vec(obj.py())
}

fn cvec_in(obj: &Bound<'_, PyAny>) -> PyResult<Vec<C64>> {
    let v = vec_in(obj)?;
    if v.len() % 2 != 0 {
        return Err(PyValueError::new_err("array kompleks berselang harus panjang genap"));
    }
    Ok(v.chunks_exact(2).map(|c| C64::new(c[0], c[1])).collect())
}

fn bytes_out<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyBytes> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    PyBytes::new(py, &out)
}

fn cbytes_out<'py>(py: Python<'py>, v: &[C64]) -> Bound<'py, PyBytes> {
    let mut out = Vec::with_capacity(v.len() * 16);
    for x in v {
        out.extend_from_slice(&x.re.to_le_bytes());
        out.extend_from_slice(&x.im.to_le_bytes());
    }
    PyBytes::new(py, &out)
}

// ---------------- Materi 1 ----------------
#[pyfunction]
fn convolve<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, h: &Bound<'py, PyAny>, mode: &str) -> PyResult<Bound<'py, PyBytes>> {
    let r = conv::convolve(&vec_in(x)?, &vec_in(h)?, mode).map_err(err)?;
    Ok(bytes_out(py, &r))
}

#[pyfunction]
fn moving_average_kernel(py: Python<'_>, m: usize) -> PyResult<Bound<'_, PyBytes>> {
    Ok(bytes_out(py, &conv::moving_average_kernel(m).map_err(err)?))
}

#[pyfunction]
#[pyo3(signature = (sigma, truncate=4.0))]
fn gaussian_kernel(py: Python<'_>, sigma: f64, truncate: f64) -> PyResult<Bound<'_, PyBytes>> {
    Ok(bytes_out(py, &conv::gaussian_kernel(sigma, truncate).map_err(err)?))
}

#[pyfunction]
fn savgol_coeffs(py: Python<'_>, w: usize, p: usize, d: usize, dt: f64) -> PyResult<Bound<'_, PyBytes>> {
    Ok(bytes_out(py, &conv::savgol_coeffs(w, p, d, dt).map_err(err)?))
}

#[pyfunction]
fn savgol_filter<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, w: usize, p: usize, d: usize, dt: f64) -> PyResult<Bound<'py, PyBytes>> {
    Ok(bytes_out(py, &conv::savgol_filter(&vec_in(x)?, w, p, d, dt).map_err(err)?))
}

#[pyfunction]
fn xcorr<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, y: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
    Ok(bytes_out(py, &conv::xcorr(&vec_in(x)?, &vec_in(y)?).map_err(err)?))
}

// ---------------- Materi 2 ----------------
#[pyfunction]
fn dft<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
    Ok(cbytes_out(py, &spectral::dft(&vec_in(x)?)))
}

#[pyfunction]
fn dft_c<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
    Ok(cbytes_out(py, &spectral::dft_complex(&cvec_in(x)?)))
}

#[pyfunction]
#[pyo3(signature = (x, nfft=None))]
fn fft<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, nfft: Option<usize>) -> PyResult<Bound<'py, PyBytes>> {
    Ok(cbytes_out(py, &spectral::fft(&vec_in(x)?, nfft).map_err(err)?))
}

#[pyfunction]
#[pyo3(signature = (x, nfft=None))]
fn fft_c<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, nfft: Option<usize>) -> PyResult<Bound<'py, PyBytes>> {
    Ok(cbytes_out(py, &spectral::fft_complex(&cvec_in(x)?, nfft).map_err(err)?))
}

#[pyfunction]
fn ifft<'py>(py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
    Ok(cbytes_out(py, &spectral::ifft(&cvec_in(x)?).map_err(err)?))
}

#[pyfunction]
fn goertzel(x: &Bound<'_, PyAny>, k: f64) -> PyResult<(f64, f64)> {
    let c = spectral::goertzel(&vec_in(x)?, k);
    Ok((c.re, c.im))
}

#[pyfunction]
#[pyo3(signature = (name, n, sym=true))]
fn window<'py>(py: Python<'py>, name: &str, n: usize, sym: bool) -> PyResult<Bound<'py, PyBytes>> {
    Ok(bytes_out(py, &spectral::window(name, n, sym).map_err(err)?))
}

#[pyfunction]
#[pyo3(signature = (x, fs, win, nfft=None, detrend=true))]
fn periodogram<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, fs: f64, win: &str, nfft: Option<usize>, detrend: bool)
    -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let (f, p) = spectral::periodogram(&vec_in(x)?, fs, win, nfft, detrend).map_err(err)?;
    Ok((bytes_out(py, &f), bytes_out(py, &p)))
}

#[pyfunction]
#[pyo3(signature = (x, fs, win, nperseg, noverlap=None, nfft=None, detrend=true))]
#[allow(clippy::too_many_arguments)]
fn welch<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, fs: f64, win: &str, nperseg: usize, noverlap: Option<usize>,
              nfft: Option<usize>, detrend: bool) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let (f, p) = spectral::welch(&vec_in(x)?, fs, win, nperseg, noverlap, nfft, detrend).map_err(err)?;
    Ok((bytes_out(py, &f), bytes_out(py, &p)))
}

#[pyfunction]
#[pyo3(signature = (x, fs, win, nperseg, noverlap=None))]
#[allow(clippy::type_complexity)]
fn stft<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, fs: f64, win: &str, nperseg: usize, noverlap: Option<usize>)
    -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Bound<'py, PyBytes>, usize, usize)> {
    let s = spectral::stft(&vec_in(x)?, fs, win, nperseg, noverlap).map_err(err)?;
    let nf = s.z.len();
    let nt = if nf > 0 { s.z[0].len() } else { 0 };
    let flat: Vec<C64> = s.z.into_iter().flatten().collect();
    Ok((bytes_out(py, &s.f), bytes_out(py, &s.t), cbytes_out(py, &flat), nf, nt))
}

// ---------------- Materi 3 ----------------
#[pyfunction]
fn fir_design<'py>(py: Python<'py>, numtaps: usize, cutoff: Vec<f64>, fs: f64, kind: &str, win: &str) -> PyResult<Bound<'py, PyBytes>> {
    Ok(bytes_out(py, &filters::fir_design(numtaps, &cutoff, fs, kind, win).map_err(err)?))
}

#[pyfunction]
fn butter<'py>(py: Python<'py>, order: usize, cutoff: Vec<f64>, fs: f64, kind: &str) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let (b, a) = filters::butter(order, &cutoff, fs, kind).map_err(err)?;
    Ok((bytes_out(py, &b), bytes_out(py, &a)))
}

#[pyfunction]
#[pyo3(signature = (b, a, x, zi=None))]
fn lfilter<'py>(py: Python<'py>, b: &Bound<'py, PyAny>, a: &Bound<'py, PyAny>, x: &Bound<'py, PyAny>, zi: Option<&Bound<'py, PyAny>>)
    -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let ziv = match zi {
        Some(z) => Some(vec_in(z)?),
        None => None,
    };
    let (y, zf) = filters::lfilter(&vec_in(b)?, &vec_in(a)?, &vec_in(x)?, ziv.as_deref()).map_err(err)?;
    Ok((bytes_out(py, &y), bytes_out(py, &zf)))
}

#[pyfunction]
fn lfilter_zi<'py>(py: Python<'py>, b: &Bound<'py, PyAny>, a: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
    Ok(bytes_out(py, &filters::lfilter_zi(&vec_in(b)?, &vec_in(a)?).map_err(err)?))
}

#[pyfunction]
#[pyo3(signature = (b, a, x, padlen=None))]
fn filtfilt<'py>(py: Python<'py>, b: &Bound<'py, PyAny>, a: &Bound<'py, PyAny>, x: &Bound<'py, PyAny>, padlen: Option<usize>)
    -> PyResult<Bound<'py, PyBytes>> {
    Ok(bytes_out(py, &filters::filtfilt(&vec_in(b)?, &vec_in(a)?, &vec_in(x)?, padlen).map_err(err)?))
}

#[pyfunction]
fn freqz<'py>(py: Python<'py>, b: &Bound<'py, PyAny>, a: &Bound<'py, PyAny>, n: usize, fs: f64)
    -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    let (f, h) = filters::freqz(&vec_in(b)?, &vec_in(a)?, n, fs);
    Ok((bytes_out(py, &f), cbytes_out(py, &h)))
}

#[pyfunction]
fn median_filter<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, k: usize) -> PyResult<Bound<'py, PyBytes>> {
    Ok(bytes_out(py, &filters::median_filter(&vec_in(x)?, k).map_err(err)?))
}

#[pyfunction]
fn hampel<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, k: usize, nsigma: f64) -> PyResult<Bound<'py, PyBytes>> {
    Ok(bytes_out(py, &filters::hampel(&vec_in(x)?, k, nsigma).map_err(err)?))
}

// ---------------- E-nose ----------------
#[pyfunction]
fn baseline_correct<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, n_base: usize, mode: &str) -> PyResult<Bound<'py, PyBytes>> {
    Ok(bytes_out(py, &features::baseline_correct(&vec_in(x)?, n_base, mode).map_err(err)?))
}

#[pyfunction]
fn response_features(x: &Bound<'_, PyAny>, dt: f64) -> PyResult<Vec<f64>> {
    Ok(features::response_features(&vec_in(x)?, dt).map_err(err)?.to_vec())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn process_channel<'py>(py: Python<'py>, x: &Bound<'py, PyAny>, fs: f64, hampel_k: usize, nsigma: f64, cutoff: f64,
                        order: usize, n_base: usize, baseline_mode: &str) -> PyResult<(Bound<'py, PyBytes>, Vec<f64>)> {
    let cfg = pipeline::PipelineConfig {
        hampel_k,
        nsigma,
        cutoff,
        order,
        n_base,
        baseline_mode: baseline_mode.to_string(),
    };
    let (y, f) = pipeline::process_channel(&vec_in(x)?, fs, &cfg).map_err(err)?;
    Ok((bytes_out(py, &y), f.to_vec()))
}

#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_pipeline<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    fs: f64,
    baseline: &str,
    n_base: usize,
    filt: &str,
    size: usize,
    cutoff: f64,
    order: usize,
    sigma: f64,
    zero_phase: bool,
    spec_win: &str,
) -> PyResult<(
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Vec<f64>,
    f64,
    f64,
    usize,
    usize,
)> {
    let out = pipeline::run(
        &vec_in(x)?,
        fs,
        baseline,
        n_base,
        filt,
        size,
        cutoff,
        order,
        sigma,
        zero_phase,
        spec_win,
    )
    .map_err(err)?;
    Ok((
        bytes_out(py, &out.raw_base),
        bytes_out(py, &out.filtered),
        bytes_out(py, &out.spec_f),
        bytes_out(py, &out.spec_x),
        bytes_out(py, &out.spec_y),
        bytes_out(py, &out.resp_f),
        bytes_out(py, &out.resp_db),
        out.features.to_vec(),
        out.spectral_centroid_bin,
        out.snr_db,
        out.taps_b,
        out.taps_a,
    ))
}

#[pyfunction]
fn feature_names() -> Vec<&'static str> {
    features::FEATURE_NAMES.to_vec()
}

#[pymodule]
fn enose_dsp(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(convolve, m)?)?;
    m.add_function(wrap_pyfunction!(moving_average_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(savgol_coeffs, m)?)?;
    m.add_function(wrap_pyfunction!(savgol_filter, m)?)?;
    m.add_function(wrap_pyfunction!(xcorr, m)?)?;
    m.add_function(wrap_pyfunction!(dft, m)?)?;
    m.add_function(wrap_pyfunction!(dft_c, m)?)?;
    m.add_function(wrap_pyfunction!(fft, m)?)?;
    m.add_function(wrap_pyfunction!(fft_c, m)?)?;
    m.add_function(wrap_pyfunction!(ifft, m)?)?;
    m.add_function(wrap_pyfunction!(goertzel, m)?)?;
    m.add_function(wrap_pyfunction!(window, m)?)?;
    m.add_function(wrap_pyfunction!(periodogram, m)?)?;
    m.add_function(wrap_pyfunction!(welch, m)?)?;
    m.add_function(wrap_pyfunction!(stft, m)?)?;
    m.add_function(wrap_pyfunction!(fir_design, m)?)?;
    m.add_function(wrap_pyfunction!(butter, m)?)?;
    m.add_function(wrap_pyfunction!(lfilter, m)?)?;
    m.add_function(wrap_pyfunction!(lfilter_zi, m)?)?;
    m.add_function(wrap_pyfunction!(filtfilt, m)?)?;
    m.add_function(wrap_pyfunction!(freqz, m)?)?;
    m.add_function(wrap_pyfunction!(median_filter, m)?)?;
    m.add_function(wrap_pyfunction!(hampel, m)?)?;
    m.add_function(wrap_pyfunction!(baseline_correct, m)?)?;
    m.add_function(wrap_pyfunction!(response_features, m)?)?;
    m.add_function(wrap_pyfunction!(process_channel, m)?)?;
    m.add_function(wrap_pyfunction!(run_pipeline, m)?)?;
    m.add_function(wrap_pyfunction!(feature_names, m)?)?;
    Ok(())
}
