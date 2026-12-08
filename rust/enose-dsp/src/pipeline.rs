//! Pipeline lengkap per kanal (identik dengan `enose_sps.pipeline`):
//! - `process_channel`: Hampel -> Butterworth low-pass filtfilt -> koreksi baseline -> fitur respons.
//! - `run`: rantai interaktif GUI E-Nose Signal Lab (baseline -> 11 filter -> spektrum FFT -> freqz -> fitur).
use crate::conv::{gaussian_kernel, moving_average_kernel, savgol_coeffs, savgol_filter};
use crate::features::{baseline_correct, response_features};
use crate::filters::{butter, filtfilt, fir_design, freqz, hampel, lfilter, median_filter};
use crate::spectral::{fft, next_pow2, window};
use crate::DspResult;

#[derive(Clone, Debug)]
pub struct PipelineConfig {
    /// setengah jendela Hampel (0 = lewati)
    pub hampel_k: usize,
    pub nsigma: f64,
    /// cutoff low-pass dalam Hz (<= 0 atau >= fs/2 = lewati)
    pub cutoff: f64,
    pub order: usize,
    pub n_base: usize,
    pub baseline_mode: String,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        PipelineConfig {
            hampel_k: 3,
            nsigma: 3.0,
            cutoff: 0.0,
            order: 4,
            n_base: 10,
            baseline_mode: "difference".to_string(),
        }
    }
}

/// Jalankan pipeline pada satu kanal. Mengembalikan (sinyal terproses, fitur).
pub fn process_channel(x: &[f64], fs: f64, cfg: &PipelineConfig) -> DspResult<(Vec<f64>, [f64; 9])> {
    if x.is_empty() {
        return Err("process_channel: input kosong".into());
    }
    let mut y = if cfg.hampel_k > 0 && x.len() > 2 * cfg.hampel_k {
        hampel(x, cfg.hampel_k, cfg.nsigma)?
    } else {
        x.to_vec()
    };
    let padlen = 3 * (cfg.order + 1);
    if cfg.cutoff > 0.0 && cfg.cutoff < fs / 2.0 && cfg.order > 0 && y.len() > padlen {
        let (b, a) = butter(cfg.order, &[cfg.cutoff], fs, "lowpass")?;
        y = filtfilt(&b, &a, &y, None)?;
    }
    let y = baseline_correct(&y, cfg.n_base, &cfg.baseline_mode)?;
    let f = response_features(&y, 1.0 / fs)?;
    Ok((y, f))
}

#[derive(Clone, Debug)]
pub struct GuiPipelineOutput {
    pub raw_base: Vec<f64>,
    pub filtered: Vec<f64>,
    pub spec_f: Vec<f64>,
    pub spec_x: Vec<f64>,
    pub spec_y: Vec<f64>,
    pub resp_f: Vec<f64>,
    pub resp_db: Vec<f64>,
    pub features: [f64; 9],
    pub spectral_centroid_bin: f64,
    pub snr_db: f64,
    pub taps_b: usize,
    pub taps_a: usize,
}

fn apply_linear(b: &[f64], a: &[f64], x: &[f64], zero_phase: bool) -> DspResult<Vec<f64>> {
    let n = x.len();
    if zero_phase && n > 3 {
        let max_len = a.len().max(b.len());
        let padlen = (3 * max_len).min(n - 2);
        filtfilt(b, a, x, Some(padlen))
    } else {
        Ok(lfilter(b, a, x, None)?.0)
    }
}

fn variance(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    let mu = x.iter().sum::<f64>() / (x.len() as f64);
    x.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / (x.len() as f64)
}

fn onesided_amp_db(x: &[f64], w: &[f64], w_sum: f64, nfft: usize) -> DspResult<Vec<f64>> {
    let xw: Vec<f64> = x.iter().zip(w).map(|(xi, wi)| xi * wi).collect();
    let xk = fft(&xw, Some(nfft))?;
    let nf = nfft / 2 + 1;
    let mut out = Vec::with_capacity(nf);
    for (k, vk) in xk.iter().take(nf).enumerate() {
        let mut amp = vk.abs() / w_sum;
        if k > 0 && !(nfft % 2 == 0 && k == nfft / 2) {
            amp *= 2.0;
        }
        let db = 20.0 * amp.max(1e-12).log10();
        out.push(db.max(-100.0));
    }
    Ok(out)
}

/// Rantai lengkap untuk GUI E-Nose Signal Lab (Bab 6 Modul).
/// `cutoff` dinyatakan sebagai fraksi Nyquist di (0, 1).
#[allow(clippy::too_many_arguments)]
pub fn run(
    x: &[f64],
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
) -> DspResult<GuiPipelineOutput> {
    let n = x.len();
    if n < 2 {
        return Err("pipeline::run: panjang sinyal minimal 2 sampel".into());
    }
    if fs <= 0.0 {
        return Err("pipeline::run: fs harus > 0".into());
    }

    let y_base = baseline_correct(x, n_base.max(1), baseline)?;
    let nyq = fs * 0.5;
    let c = cutoff.clamp(0.005, 0.98);
    let ord = order.clamp(1, 10);
    let sig = sigma.clamp(0.2, 100.0);
    let fkey = filt.to_lowercase();

    let (y_filt, b, a, linear, resp_passes, taps_b, taps_a) = match fkey.as_str() {
        "none" => {
            let b = vec![1.0];
            let a = vec![1.0];
            (y_base.clone(), b, a, true, 1.0, 1, 1)
        }
        "moving_average" => {
            let m = size.max(1).min(n);
            let b = moving_average_kernel(m)?;
            let a = vec![1.0];
            let y = if m == 1 {
                y_base.clone()
            } else {
                apply_linear(&b, &a, &y_base, zero_phase)?
            };
            let passes = if zero_phase && m > 1 && n > 3 { 2.0 } else { 1.0 };
            let tb = b.len();
            (y, b, a, true, passes, tb, 1)
        }
        "gaussian" => {
            let b = gaussian_kernel(sig, 4.0)?;
            let a = vec![1.0];
            let y = apply_linear(&b, &a, &y_base, zero_phase)?;
            let passes = if zero_phase && n > 3 { 2.0 } else { 1.0 };
            let tb = b.len();
            (y, b, a, true, passes, tb, 1)
        }
        "savgol" => {
            let mut w = size.max(3) | 1;
            if w > n {
                w = if n % 2 == 1 { n } else { n.saturating_sub(1) };
            }
            if w < 3 {
                let b = vec![1.0];
                let a = vec![1.0];
                (y_base.clone(), b, a, true, 1.0, 1, 1)
            } else {
                let p = ord.min(w - 1);
                let b = savgol_coeffs(w, p, 0, 1.0)?;
                let a = vec![1.0];
                let y = if zero_phase {
                    savgol_filter(&y_base, w, p, 0, 1.0)?
                } else {
                    lfilter(&b, &a, &y_base, None)?.0
                };
                let tb = b.len();
                (y, b, a, true, 1.0, tb, 1)
            }
        }
        "fir_lowpass" => {
            let nt = size.max(3) | 1;
            let b = fir_design(nt, &[c * nyq], fs, "lowpass", "hamming")?;
            let a = vec![1.0];
            let y = apply_linear(&b, &a, &y_base, zero_phase)?;
            let passes = if zero_phase && n > 3 { 2.0 } else { 1.0 };
            (y, b, a, true, passes, nt, 1)
        }
        "fir_highpass" => {
            let nt = size.max(3) | 1;
            let b = fir_design(nt, &[c * nyq], fs, "highpass", "hamming")?;
            let a = vec![1.0];
            let y = apply_linear(&b, &a, &y_base, zero_phase)?;
            let passes = if zero_phase && n > 3 { 2.0 } else { 1.0 };
            (y, b, a, true, passes, nt, 1)
        }
        "fir_bandstop" => {
            let nt = size.max(3) | 1;
            let half_bw = 0.08_f64.min(0.45 * c.min(1.0 - c));
            let c1 = (c - half_bw) * nyq;
            let c2 = (c + half_bw) * nyq;
            let b = fir_design(nt, &[c1, c2], fs, "bandstop", "hamming")?;
            let a = vec![1.0];
            let y = apply_linear(&b, &a, &y_base, zero_phase)?;
            let passes = if zero_phase && n > 3 { 2.0 } else { 1.0 };
            (y, b, a, true, passes, nt, 1)
        }
        "butter_lowpass" => {
            let (b, a) = butter(ord, &[c * nyq], fs, "lowpass")?;
            let y = apply_linear(&b, &a, &y_base, zero_phase)?;
            let passes = if zero_phase && n > 3 { 2.0 } else { 1.0 };
            let (tb, ta) = (b.len(), a.len());
            (y, b, a, true, passes, tb, ta)
        }
        "butter_highpass" => {
            let (b, a) = butter(ord, &[c * nyq], fs, "highpass")?;
            let y = apply_linear(&b, &a, &y_base, zero_phase)?;
            let passes = if zero_phase && n > 3 { 2.0 } else { 1.0 };
            let (tb, ta) = (b.len(), a.len());
            (y, b, a, true, passes, tb, ta)
        }
        "median" => {
            let mut k = size.max(3) | 1;
            if k > n {
                k = if n % 2 == 1 { n } else { n.saturating_sub(1).max(1) };
            }
            let y = median_filter(&y_base, k)?;
            (y, vec![], vec![], false, 1.0, k, 0)
        }
        "hampel" => {
            let max_k = ((n.saturating_sub(1)) / 2).max(1);
            let k = (size / 2).max(1).min(max_k);
            let y = hampel(&y_base, k, sig)?;
            (y, vec![], vec![], false, 1.0, 2 * k + 1, 0)
        }
        other => return Err(format!("pipeline::run: filter tidak dikenal: {other}")),
    };

    // Spektrum amplitudo satu sisi (DC dan Nyquist tidak digandakan)
    let nfft = next_pow2(n).max(64);
    let w = window(spec_win, n, false)?;
    let w_sum = w.iter().sum::<f64>().max(1e-15);
    let nf = nfft / 2 + 1;
    let spec_f: Vec<f64> = (0..nf).map(|k| (k as f64) * fs / (nfft as f64)).collect();
    let spec_x = onesided_amp_db(&y_base, &w, w_sum, nfft)?;
    let spec_y = onesided_amp_db(&y_filt, &w, w_sum, nfft)?;

    // Respons magnitudo filter |H(f)| dalam dB
    let (resp_f, resp_db) = if linear {
        let (rf, h) = freqz(&b, &a, 256, fs);
        let rdb: Vec<f64> = h
            .iter()
            .map(|v| (resp_passes * 20.0_f64 * v.abs().max(1e-12).log10()).max(-120.0))
            .collect();
        (rf, rdb)
    } else {
        (vec![], vec![])
    };

    // Fitur respons + spectral_centroid_bin + rasio varians (SNR proxy dB)
    let features = response_features(&y_filt, 1.0 / fs)?;
    let nfft_c = next_pow2(n);
    let mu = y_filt.iter().sum::<f64>() / (n as f64);
    let yc: Vec<f64> = y_filt.iter().map(|v| v - mu).collect();
    let yk = fft(&yc, Some(nfft_c))?;
    let (mut c_num, mut c_den) = (0.0, 0.0);
    for (k, vk) in yk.iter().take(nfft_c / 2 + 1).enumerate() {
        let m = vk.abs();
        c_num += (k as f64) * m;
        c_den += m;
    }
    let spectral_centroid_bin = if c_den > 0.0 { c_num / c_den } else { 0.0 };

    let var_f = variance(&y_filt);
    let res: Vec<f64> = y_base.iter().zip(&y_filt).map(|(u, v)| u - v).collect();
    let var_r = variance(&res);
    let snr_db = if var_r <= 1e-30 {
        120.0
    } else if var_f <= 1e-30 {
        -120.0
    } else {
        10.0 * (var_f / var_r).log10()
    };

    Ok(GuiPipelineOutput {
        raw_base: y_base,
        filtered: y_filt,
        spec_f,
        spec_x,
        spec_y,
        resp_f,
        resp_db,
        features,
        spectral_centroid_bin,
        snr_db,
        taps_b,
        taps_a,
    })
}
