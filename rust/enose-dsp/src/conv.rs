//! Materi 1: konvolusi, kernel penghalus, Savitzky–Golay, korelasi silang.
use crate::linalg::solve_linear;
use crate::DspResult;

/// Konvolusi linear langsung y[n] = Σ_k h[k] x[n-k].
/// mode: "full" (N+M-1), "same" (N, terpusat seperti SciPy), "valid" (N-M+1).
pub fn convolve(x: &[f64], h: &[f64], mode: &str) -> DspResult<Vec<f64>> {
    let n = x.len();
    let m = h.len();
    if n == 0 || m == 0 {
        return Err("convolve: input kosong".into());
    }
    let mut full = vec![0.0; n + m - 1];
    for (k, &hk) in h.iter().enumerate() {
        let dst = &mut full[k..k + n];
        for (d, &xi) in dst.iter_mut().zip(x.iter()) {
            *d += hk * xi;
        }
    }
    match mode {
        "full" => Ok(full),
        "same" => {
            let start = (m - 1) / 2;
            Ok(full[start..start + n].to_vec())
        }
        "valid" => {
            if m > n {
                return Err("convolve valid: panjang kernel > panjang sinyal".into());
            }
            Ok(full[m - 1..n].to_vec())
        }
        _ => Err(format!("convolve: mode tidak dikenal: {mode}")),
    }
}

/// Kernel rata-rata bergerak 1/M.
pub fn moving_average_kernel(m: usize) -> DspResult<Vec<f64>> {
    if m < 1 {
        return Err("moving_average_kernel: M >= 1".into());
    }
    Ok(vec![1.0 / m as f64; m])
}

/// Kernel Gauss ternormalisasi, panjang 2r+1, r = int(truncate*sigma + 0.5).
pub fn gaussian_kernel(sigma: f64, truncate: f64) -> DspResult<Vec<f64>> {
    if sigma <= 0.0 {
        return Err("gaussian_kernel: sigma > 0".into());
    }
    let r = (truncate * sigma + 0.5) as i64;
    let mut g: Vec<f64> = (-r..=r)
        .map(|n| (-0.5 * (n as f64 / sigma).powi(2)).exp())
        .collect();
    let s: f64 = g.iter().sum();
    g.iter_mut().for_each(|v| *v /= s);
    Ok(g)
}

fn factorial(d: usize) -> f64 {
    (1..=d).fold(1.0, |acc, v| acc * v as f64)
}

/// Koefisien SG bentuk "dot" untuk evaluasi pada posisi `pos` di jendela
/// (solusi norma-minimum A c = y, absis diskalakan agar kondisi numerik baik).
fn savgol_general(w: usize, p: usize, d: usize, dt: f64, pos: usize) -> DspResult<Vec<f64>> {
    let s = ((w as f64 - 1.0) / 2.0).max(1.0);
    let u: Vec<f64> = (0..w).map(|j| (j as f64 - pos as f64) / s).collect();
    let np = p + 1;
    // A[k][j] = u_j^k
    let mut a = vec![0.0; np * w];
    for j in 0..w {
        let mut v = 1.0;
        for k in 0..np {
            a[k * w + j] = v;
            v *= u[j];
        }
    }
    let mut g = vec![0.0; np * np];
    for r in 0..np {
        for c in 0..np {
            let mut acc = 0.0;
            for j in 0..w {
                acc += a[r * w + j] * a[c * w + j];
            }
            g[r * np + c] = acc;
        }
    }
    let mut y = vec![0.0; np];
    y[d] = factorial(d) / (dt * s).powi(d as i32);
    let z = solve_linear(&g, &y)?;
    let mut c = vec![0.0; w];
    for j in 0..w {
        let mut acc = 0.0;
        for k in 0..np {
            acc += a[k * w + j] * z[k];
        }
        c[j] = acc;
    }
    Ok(c)
}

/// Koefisien Savitzky–Golay untuk konvolusi (konvensi SciPy use='conv').
pub fn savgol_coeffs(w: usize, p: usize, d: usize, dt: f64) -> DspResult<Vec<f64>> {
    if w % 2 != 1 {
        return Err("savgol_coeffs: w harus ganjil".into());
    }
    if p >= w {
        return Err("savgol_coeffs: p < w".into());
    }
    if d > p {
        return Ok(vec![0.0; w]);
    }
    let mut c = savgol_general(w, p, d, dt, w / 2)?;
    c.reverse();
    Ok(c)
}

/// Filter Savitzky–Golay; tepi seperti SciPy mode='interp'.
pub fn savgol_filter(x: &[f64], w: usize, p: usize, d: usize, dt: f64) -> DspResult<Vec<f64>> {
    let n = x.len();
    if n < w {
        return Err("savgol_filter: panjang sinyal < w".into());
    }
    let half = w / 2;
    let c = savgol_coeffs(w, p, d, dt)?;
    let mut y = convolve(x, &c, "same")?;
    if d > p {
        y.iter_mut().for_each(|v| *v = 0.0);
        return Ok(y);
    }
    for i in 0..half {
        let ce = savgol_general(w, p, d, dt, i)?;
        y[i] = ce.iter().zip(&x[..w]).map(|(a, b)| a * b).sum();
        let ce = savgol_general(w, p, d, dt, w - half + i)?;
        y[n - half + i] = ce.iter().zip(&x[n - w..]).map(|(a, b)| a * b).sum();
    }
    Ok(y)
}

/// Korelasi silang penuh r[l] = Σ_n x[n+l] y[n], lag -(M-1)..(N-1).
pub fn xcorr(x: &[f64], y: &[f64]) -> DspResult<Vec<f64>> {
    let yr: Vec<f64> = y.iter().rev().copied().collect();
    convolve(x, &yr, "full")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conv_small() {
        let y = convolve(&[1.0, 2.0, 3.0], &[0.0, 1.0, 0.5], "full").unwrap();
        assert_eq!(y, vec![0.0, 1.0, 2.5, 4.0, 1.5]);
        let s = convolve(&[1.0, 2.0, 3.0], &[0.0, 1.0, 0.5], "same").unwrap();
        assert_eq!(s, vec![1.0, 2.5, 4.0]);
    }
    #[test]
    fn savgol_known() {
        // SciPy: savgol_coeffs(5, 2) = [-3, 12, 17, 12, -3]/35
        let c = savgol_coeffs(5, 2, 0, 1.0).unwrap();
        let e = [-3.0, 12.0, 17.0, 12.0, -3.0];
        for i in 0..5 {
            assert!((c[i] - e[i] / 35.0).abs() < 1e-12);
        }
    }
}
