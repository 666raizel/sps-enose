//! Materi 3: FIR metode jendela, Butterworth (bilinear + prewarping),
//! lfilter (DF-II-T), lfilter_zi, filtfilt, freqz, median, Hampel.
use crate::complex::C64;
use crate::linalg::solve_linear;
use crate::spectral::window;
use crate::DspResult;
use std::f64::consts::PI;

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// FIR fase linear metode jendela (konvensi scipy.signal.firwin, scale=True).
/// `cutoff` dalam Hz (1 nilai untuk LP/HP, 2 nilai untuk BP/BS).
pub fn fir_design(numtaps: usize, cutoff: &[f64], fs: f64, kind: &str, win: &str) -> DspResult<Vec<f64>> {
    if numtaps < 1 || cutoff.is_empty() {
        return Err("fir_design: argumen tidak valid".into());
    }
    let nyq = fs / 2.0;
    let c: Vec<f64> = cutoff.iter().map(|v| v / nyq).collect();
    if c.iter().any(|&v| v <= 0.0 || v >= 1.0) {
        return Err("fir_design: cutoff harus di (0, fs/2)".into());
    }
    let need2 = || -> DspResult<()> {
        if c.len() < 2 {
            Err("fir_design: BP/BS butuh 2 cutoff".into())
        } else {
            Ok(())
        }
    };
    let bands: Vec<(f64, f64)> = match kind.to_lowercase().as_str() {
        "lowpass" | "lp" => vec![(0.0, c[0])],
        "highpass" | "hp" => vec![(c[0], 1.0)],
        "bandpass" | "bp" => {
            need2()?;
            vec![(c[0], c[1])]
        }
        "bandstop" | "bs" => {
            need2()?;
            vec![(0.0, c[0]), (c[1], 1.0)]
        }
        k => return Err(format!("fir_design: kind tidak dikenal: {k}")),
    };
    if bands.last().unwrap().1 == 1.0 && numtaps % 2 == 0 {
        return Err("fir_design: numtaps harus ganjil untuk filter yang meloloskan Nyquist".into());
    }
    let alpha = (numtaps as f64 - 1.0) / 2.0;
    let mut h = vec![0.0; numtaps];
    for (i, hv) in h.iter_mut().enumerate() {
        let m = i as f64 - alpha;
        for &(left, right) in &bands {
            *hv += right * sinc(right * m);
            if left > 0.0 {
                *hv -= left * sinc(left * m);
            }
        }
    }
    let w = window(win, numtaps, true)?;
    for (hv, wv) in h.iter_mut().zip(&w) {
        *hv *= wv;
    }
    let (left, right) = bands[0];
    let sf = if left == 0.0 {
        0.0
    } else if right == 1.0 {
        1.0
    } else {
        0.5 * (left + right)
    };
    let s: f64 = h
        .iter()
        .enumerate()
        .map(|(i, v)| v * (PI * (i as f64 - alpha) * sf).cos())
        .sum();
    h.iter_mut().for_each(|v| *v /= s);
    Ok(h)
}

fn poly(roots: &[C64]) -> Vec<C64> {
    let mut c = vec![C64::ONE];
    for &r in roots {
        let mut nc = vec![C64::ZERO; c.len() + 1];
        for (i, &v) in c.iter().enumerate() {
            nc[i] += v;
            nc[i + 1] -= r * v;
        }
        c = nc;
    }
    c
}

fn prod(v: &[C64]) -> C64 {
    v.iter().fold(C64::ONE, |acc, &x| acc * x)
}

/// Butterworth digital → (b, a). Prototipe analog, transformasi LP/HP/BP/BS,
/// lalu transformasi bilinear dengan prewarping (konvensi scipy.signal.butter).
pub fn butter(order: usize, cutoff: &[f64], fs: f64, kind: &str) -> DspResult<(Vec<f64>, Vec<f64>)> {
    if order < 1 || cutoff.is_empty() {
        return Err("butter: argumen tidak valid".into());
    }
    let wn: Vec<f64> = cutoff.iter().map(|v| v * 2.0 / fs).collect();
    if wn.iter().any(|&v| v <= 0.0 || v >= 1.0) {
        return Err("butter: cutoff harus di (0, fs/2)".into());
    }
    let n = order as i64;
    let p0: Vec<C64> = (0..order)
        .map(|i| {
            let m = -n + 1 + 2 * i as i64;
            -C64::expj(PI * m as f64 / (2.0 * n as f64))
        })
        .collect();
    let fs2 = 2.0;
    let warped: Vec<f64> = wn.iter().map(|&w| 2.0 * fs2 * (PI * w / fs2).tan()).collect();
    let mut z: Vec<C64> = Vec::new();
    let mut p: Vec<C64>;
    let mut k: f64 = 1.0;
    let kind_l = kind.to_lowercase();
    match kind_l.as_str() {
        "lowpass" | "lp" => {
            let wo = warped[0];
            p = p0.iter().map(|&v| v * wo).collect();
            k *= wo.powi(order as i32);
        }
        "highpass" | "hp" => {
            let wo = warped[0];
            let pr = prod(&p0.iter().map(|&v| -v).collect::<Vec<_>>());
            k *= (C64::ONE / pr).re;
            z = vec![C64::ZERO; order];
            p = p0.iter().map(|&v| C64::real(wo) / v).collect();
        }
        "bandpass" | "bp" | "bandstop" | "bs" => {
            if warped.len() < 2 {
                return Err("butter: BP/BS butuh 2 cutoff".into());
            }
            let bw = warped[1] - warped[0];
            let wo = (warped[0] * warped[1]).sqrt();
            let wo2 = C64::real(wo * wo);
            p = Vec::with_capacity(2 * order);
            if kind_l.starts_with("bandp") || kind_l == "bp" {
                let pl: Vec<C64> = p0.iter().map(|&v| v * (bw / 2.0)).collect();
                for &v in &pl {
                    p.push(v + (v * v - wo2).sqrt());
                }
                for &v in &pl {
                    p.push(v - (v * v - wo2).sqrt());
                }
                z = vec![C64::ZERO; order];
                k *= bw.powi(order as i32);
            } else {
                let pr = prod(&p0.iter().map(|&v| -v).collect::<Vec<_>>());
                k *= (C64::ONE / pr).re;
                let ph: Vec<C64> = p0.iter().map(|&v| C64::real(bw / 2.0) / v).collect();
                for &v in &ph {
                    p.push(v + (v * v - wo2).sqrt());
                }
                for &v in &ph {
                    p.push(v - (v * v - wo2).sqrt());
                }
                z = Vec::with_capacity(2 * order);
                for _ in 0..order {
                    z.push(C64::new(0.0, wo));
                }
                for _ in 0..order {
                    z.push(C64::new(0.0, -wo));
                }
            }
        }
        other => return Err(format!("butter: kind tidak dikenal: {other}")),
    }
    // transformasi bilinear
    let f2 = C64::real(2.0 * fs2);
    let degree = p.len() - z.len();
    let num = prod(&z.iter().map(|&v| f2 - v).collect::<Vec<_>>());
    let den = prod(&p.iter().map(|&v| f2 - v).collect::<Vec<_>>());
    k *= (num / den).re;
    let mut zz: Vec<C64> = z.iter().map(|&v| (f2 + v) / (f2 - v)).collect();
    zz.extend(std::iter::repeat(C64::real(-1.0)).take(degree));
    let pz: Vec<C64> = p.iter().map(|&v| (f2 + v) / (f2 - v)).collect();
    let b: Vec<f64> = poly(&zz).iter().map(|v| v.re * k).collect();
    let a: Vec<f64> = poly(&pz).iter().map(|v| v.re).collect();
    Ok((b, a))
}

fn normalize_ba(b: &[f64], a: &[f64]) -> DspResult<(Vec<f64>, Vec<f64>)> {
    if a.is_empty() || b.is_empty() {
        return Err("koefisien kosong".into());
    }
    if a[0] == 0.0 {
        return Err("a[0] tidak boleh nol".into());
    }
    let n = a.len().max(b.len());
    let mut bn = vec![0.0; n];
    let mut an = vec![0.0; n];
    for (i, v) in b.iter().enumerate() {
        bn[i] = v / a[0];
    }
    for (i, v) in a.iter().enumerate() {
        an[i] = v / a[0];
    }
    Ok((bn, an))
}

/// Filter bentuk langsung II tertransposisi. Mengembalikan (y, zf).
pub fn lfilter(b: &[f64], a: &[f64], x: &[f64], zi: Option<&[f64]>) -> DspResult<(Vec<f64>, Vec<f64>)> {
    let (b, a) = normalize_ba(b, a)?;
    let order = b.len() - 1;
    let mut z = match zi {
        Some(v) => {
            if v.len() != order {
                return Err("lfilter: panjang zi harus max(len(a),len(b))-1".into());
            }
            v.to_vec()
        }
        None => vec![0.0; order],
    };
    let mut y = vec![0.0; x.len()];
    if order == 0 {
        for (yo, &xi) in y.iter_mut().zip(x) {
            *yo = b[0] * xi;
        }
        return Ok((y, z));
    }
    for (yo, &xi) in y.iter_mut().zip(x) {
        let yi = b[0] * xi + z[0];
        for j in 0..order - 1 {
            z[j] = b[j + 1] * xi + z[j + 1] - a[j + 1] * yi;
        }
        z[order - 1] = b[order] * xi - a[order] * yi;
        *yo = yi;
    }
    Ok((y, z))
}

/// Kondisi awal keadaan-tunak untuk respons step.
pub fn lfilter_zi(b: &[f64], a: &[f64]) -> DspResult<Vec<f64>> {
    let (b, a) = normalize_ba(b, a)?;
    let n = a.len();
    if n == 1 {
        return Ok(vec![]);
    }
    let m = n - 1;
    let mut mat = vec![0.0; m * m];
    for i in 0..m {
        mat[i * m + i] = 1.0;
        mat[i * m] += a[i + 1];
        if i + 1 < m {
            mat[i * m + i + 1] -= 1.0;
        }
    }
    let rhs: Vec<f64> = (0..m).map(|i| b[i + 1] - a[i + 1] * b[0]).collect();
    solve_linear(&mat, &rhs)
}

/// Filter fase-nol maju-mundur dengan ekstensi simetris ganjil.
pub fn filtfilt(b: &[f64], a: &[f64], x: &[f64], padlen: Option<usize>) -> DspResult<Vec<f64>> {
    let padlen = padlen.unwrap_or(3 * a.len().max(b.len()));
    let n = x.len();
    if n <= padlen {
        return Err(format!("filtfilt: panjang sinyal ({n}) harus > padlen ({padlen})"));
    }
    let mut ext = Vec::with_capacity(n + 2 * padlen);
    for i in (1..=padlen).rev() {
        ext.push(2.0 * x[0] - x[i]);
    }
    ext.extend_from_slice(x);
    for i in 1..=padlen {
        ext.push(2.0 * x[n - 1] - x[n - 1 - i]);
    }
    let zi = lfilter_zi(b, a)?;
    let z0: Vec<f64> = zi.iter().map(|v| v * ext[0]).collect();
    let (mut y, _) = lfilter(b, a, &ext, Some(&z0))?;
    y.reverse();
    let z1: Vec<f64> = zi.iter().map(|v| v * y[0]).collect();
    let (mut y2, _) = lfilter(b, a, &y, Some(&z1))?;
    y2.reverse();
    Ok(y2[padlen..padlen + n].to_vec())
}

/// Respons frekuensi pada n titik di [0, fs/2). Mengembalikan (f, H).
pub fn freqz(b: &[f64], a: &[f64], n: usize, fs: f64) -> (Vec<f64>, Vec<C64>) {
    let mut f = Vec::with_capacity(n);
    let mut h = Vec::with_capacity(n);
    for i in 0..n {
        let w = i as f64 * PI / n as f64;
        let mut num = C64::ZERO;
        for (k, &bk) in b.iter().enumerate() {
            num += C64::expj(-w * k as f64) * bk;
        }
        let mut den = C64::ZERO;
        for (k, &ak) in a.iter().enumerate() {
            den += C64::expj(-w * k as f64) * ak;
        }
        f.push(w * fs / (2.0 * PI));
        h.push(num / den);
    }
    (f, h)
}

fn pad_nearest(x: &[f64], r: usize) -> Vec<f64> {
    let mut v = Vec::with_capacity(x.len() + 2 * r);
    v.extend(std::iter::repeat(x[0]).take(r));
    v.extend_from_slice(x);
    v.extend(std::iter::repeat(x[x.len() - 1]).take(r));
    v
}

#[inline]
fn kth(buf: &mut [f64], k: usize) -> f64 {
    let (_, m, _) = buf.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
    *m
}

/// Filter median panjang k (ganjil), tepi 'nearest'.
pub fn median_filter(x: &[f64], k: usize) -> DspResult<Vec<f64>> {
    if k < 1 || k % 2 == 0 {
        return Err("median_filter: k harus ganjil >= 1".into());
    }
    if x.is_empty() {
        return Ok(vec![]);
    }
    let r = k / 2;
    let xp = pad_nearest(x, r);
    let mut buf = vec![0.0; k];
    let mut y = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        buf.copy_from_slice(&xp[i..i + k]);
        y.push(kth(&mut buf, r));
    }
    Ok(y)
}

/// Filter Hampel: jendela 2k+1, ganti sampel bila |x-med| > nsigma·1.4826·MAD.
pub fn hampel(x: &[f64], k: usize, nsigma: f64) -> DspResult<Vec<f64>> {
    if k < 1 {
        return Err("hampel: k >= 1".into());
    }
    if x.is_empty() {
        return Ok(vec![]);
    }
    let l = 2 * k + 1;
    let xp = pad_nearest(x, k);
    let mut buf = vec![0.0; l];
    let mut dev = vec![0.0; l];
    let mut y = x.to_vec();
    for i in 0..x.len() {
        let w = &xp[i..i + l];
        buf.copy_from_slice(w);
        let med = kth(&mut buf, k);
        for (d, &v) in dev.iter_mut().zip(w) {
            *d = (v - med).abs();
        }
        let mad = kth(&mut dev, k);
        if (x[i] - med).abs() > nsigma * 1.4826 * mad {
            y[i] = med;
        }
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn butter_lp2_known() {
        // scipy.signal.butter(2, 0.25) (Wn ternormalisasi Nyquist) → fs=2, cutoff=0.25
        let (b, a) = butter(2, &[0.25], 2.0, "lowpass").unwrap();
        let eb = [0.09763107, 0.19526215, 0.09763107];
        let ea = [1.0, -0.94280904, 0.33333333];
        for i in 0..3 {
            assert!((b[i] - eb[i]).abs() < 1e-7);
            assert!((a[i] - ea[i]).abs() < 1e-7);
        }
    }
    #[test]
    fn median_basic() {
        let y = median_filter(&[1.0, 9.0, 2.0, 3.0, 4.0], 3).unwrap();
        assert_eq!(y, vec![1.0, 2.0, 3.0, 3.0, 4.0]);
    }
}
