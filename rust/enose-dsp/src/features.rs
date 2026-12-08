//! Fungsi khusus e-nose: koreksi baseline dan fitur respons.
use crate::spectral::{fft, next_pow2};
use crate::DspResult;

pub const FEATURE_NAMES: [&str; 9] = [
    "peak",
    "t_peak",
    "steady_state",
    "area",
    "max_slope",
    "min_slope",
    "rise_time_10_90",
    "energy",
    "spectral_centroid",
];

/// Koreksi baseline; y0 = rata-rata n_base sampel pertama.
/// mode: none | difference | relative ((x-y0)/y0) | fractional | ratio | log.
pub fn baseline_correct(x: &[f64], n_base: usize, mode: &str) -> DspResult<Vec<f64>> {
    if x.is_empty() {
        return Err("baseline_correct: input kosong".into());
    }
    let m = mode.to_lowercase();
    if m == "none" {
        return Ok(x.to_vec());
    }
    let nb = n_base.clamp(1, x.len());
    let y0 = x[..nb].iter().sum::<f64>() / nb as f64;
    match m.as_str() {
        "difference" | "diff" => return Ok(x.iter().map(|v| v - y0).collect()),
        _ => {}
    }
    if y0 == 0.0 {
        return Err("baseline_correct: baseline nol, mode relatif tidak terdefinisi".into());
    }
    match m.as_str() {
        "relative" | "rel" | "fractional" => Ok(x.iter().map(|v| (v - y0) / y0).collect()),
        "ratio" => Ok(x.iter().map(|v| v / y0).collect()),
        "log" => Ok(x.iter().map(|v| (v / y0).ln()).collect()),
        _ => Err(format!("baseline_correct: mode tidak dikenal: {mode}")),
    }
}

/// Fitur respons (urutan sesuai [`FEATURE_NAMES`]).
pub fn response_features(x: &[f64], dt: f64) -> DspResult<[f64; 9]> {
    let n = x.len();
    if n == 0 {
        return Err("response_features: input kosong".into());
    }
    let mut ip = 0usize;
    let mut best = x[0].abs();
    for (i, v) in x.iter().enumerate().skip(1) {
        if v.abs() > best {
            best = v.abs();
            ip = i;
        }
    }
    let peak = x[ip];
    let nss = (n / 10).max(1);
    let steady = x[n - nss..].iter().sum::<f64>() / nss as f64;
    let mut area = 0.0;
    let (mut mx, mut mn) = (0.0, 0.0);
    if n > 1 {
        let mut s = 0.0;
        for i in 0..n - 1 {
            s += (x[i + 1] + x[i]) * 0.5;
        }
        area = s * dt;
        mx = f64::NEG_INFINITY;
        mn = f64::INFINITY;
        for i in 0..n - 1 {
            let d = (x[i + 1] - x[i]) / dt;
            if d > mx {
                mx = d;
            }
            if d < mn {
                mn = d;
            }
        }
    }
    let mut rise = 0.0;
    let ap = peak.abs();
    if ap > 0.0 {
        let sgn = if peak >= 0.0 { 1.0 } else { -1.0 };
        let first = |thr: f64| -> usize {
            (0..=ip).find(|&i| sgn * x[i] >= thr).unwrap_or(0)
        };
        let i10 = first(0.1 * ap);
        let i90 = first(0.9 * ap);
        rise = (i90 as f64 - i10 as f64) * dt;
    }
    let energy: f64 = x.iter().map(|v| v * v).sum();
    let mu = x.iter().sum::<f64>() / n as f64;
    let xc: Vec<f64> = x.iter().map(|v| v - mu).collect();
    let nfft = next_pow2(n);
    let xk = fft(&xc, Some(nfft))?;
    let (mut num, mut den) = (0.0, 0.0);
    for (k, v) in xk.iter().take(nfft / 2 + 1).enumerate() {
        let p = v.norm_sqr();
        num += k as f64 / (nfft as f64 * dt) * p;
        den += p;
    }
    let cen = if den > 0.0 { num / den } else { 0.0 };
    Ok([peak, ip as f64 * dt, steady, area, mx, mn, rise, energy, cen])
}
