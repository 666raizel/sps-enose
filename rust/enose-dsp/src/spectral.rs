//! Materi 2: DFT, FFT radix-2 Cooley–Tukey (+ Bluestein), IFFT, Goertzel,
//! jendela, periodogram, Welch, STFT.
use crate::complex::C64;
use crate::DspResult;
use std::f64::consts::PI;

pub fn next_pow2(n: usize) -> usize {
    let mut p = 1usize;
    while p < n {
        p <<= 1;
    }
    p
}

#[inline]
fn is_pow2(n: usize) -> bool {
    n > 0 && (n & (n - 1)) == 0
}

pub fn to_complex(x: &[f64]) -> Vec<C64> {
    x.iter().map(|&v| C64::real(v)).collect()
}

/// DFT langsung X[k] = Σ_n x[n] e^{-j2πkn/N}, O(N²). Tabel twiddle N titik,
/// indeks (k·n) mod N menjaga akurasi sudut.
pub fn dft_complex(x: &[C64]) -> Vec<C64> {
    let n = x.len();
    if n == 0 {
        return vec![];
    }
    let tw: Vec<C64> = (0..n).map(|m| C64::expj(-2.0 * PI * m as f64 / n as f64)).collect();
    let mut out = vec![C64::ZERO; n];
    for (k, o) in out.iter_mut().enumerate() {
        let mut acc = C64::ZERO;
        let mut idx = 0usize;
        for &xv in x.iter() {
            acc += xv * tw[idx];
            idx += k;
            if idx >= n {
                idx %= n;
            }
        }
        *o = acc;
    }
    out
}

pub fn dft(x: &[f64]) -> Vec<C64> {
    let n = x.len();
    if n == 0 {
        return vec![];
    }
    let tw: Vec<C64> = (0..n).map(|m| C64::expj(-2.0 * PI * m as f64 / n as f64)).collect();
    let mut out = vec![C64::ZERO; n];
    for (k, o) in out.iter_mut().enumerate() {
        let (mut re, mut im) = (0.0, 0.0);
        let mut idx = 0usize;
        for &xv in x.iter() {
            re += xv * tw[idx].re;
            im += xv * tw[idx].im;
            idx += k;
            if idx >= n {
                idx -= n;
            }
        }
        *o = C64::new(re, im);
    }
    out
}

/// FFT radix-2 iteratif in-place (decimation-in-time). Panjang harus 2^m.
pub fn fft_radix2_inplace(a: &mut [C64]) {
    let n = a.len();
    if n <= 1 {
        return;
    }
    // permutasi bit-reversal
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    // tabel twiddle W_N^k, k < N/2
    let half_n = n / 2;
    let tw: Vec<C64> = (0..half_n).map(|k| C64::expj(-2.0 * PI * k as f64 / n as f64)).collect();
    let mut size = 2usize;
    while size <= n {
        let half = size / 2;
        let step = n / size;
        let mut start = 0usize;
        while start < n {
            for k in 0..half {
                let w = tw[k * step];
                let u = a[start + k];
                let t = a[start + k + half] * w;
                a[start + k] = u + t;
                a[start + k + half] = u - t;
            }
            start += size;
        }
        size <<= 1;
    }
}

fn ifft_radix2_inplace(a: &mut [C64]) {
    let n = a.len() as f64;
    a.iter_mut().for_each(|v| *v = v.conj());
    fft_radix2_inplace(a);
    a.iter_mut().for_each(|v| *v = v.conj() / n);
}

/// DFT panjang sembarang via transformasi chirp-z (Bluestein).
fn fft_bluestein(x: &[C64]) -> Vec<C64> {
    let n = x.len();
    let two_n = 2 * n as u128;
    let chirp: Vec<C64> = (0..n)
        .map(|i| {
            let m = ((i as u128 * i as u128) % two_n) as f64;
            C64::expj(-PI * m / n as f64)
        })
        .collect();
    let l = next_pow2(2 * n - 1);
    let mut a = vec![C64::ZERO; l];
    for i in 0..n {
        a[i] = x[i] * chirp[i];
    }
    let mut b = vec![C64::ZERO; l];
    b[0] = chirp[0].conj();
    for i in 1..n {
        b[i] = chirp[i].conj();
        b[l - i] = chirp[i].conj();
    }
    fft_radix2_inplace(&mut a);
    fft_radix2_inplace(&mut b);
    for i in 0..l {
        a[i] = a[i] * b[i];
    }
    ifft_radix2_inplace(&mut a);
    (0..n).map(|i| a[i] * chirp[i]).collect()
}

/// FFT kompleks; nfft default = next_pow2(len). Zero-pad / potong ke nfft.
pub fn fft_complex(x: &[C64], nfft: Option<usize>) -> DspResult<Vec<C64>> {
    let nfft = nfft.unwrap_or_else(|| next_pow2(x.len()));
    if nfft < 1 {
        return Err("fft: nfft >= 1".into());
    }
    let mut buf = vec![C64::ZERO; nfft];
    let m = nfft.min(x.len());
    buf[..m].copy_from_slice(&x[..m]);
    if is_pow2(nfft) {
        fft_radix2_inplace(&mut buf);
        Ok(buf)
    } else {
        Ok(fft_bluestein(&buf))
    }
}

/// FFT sinyal real.
pub fn fft(x: &[f64], nfft: Option<usize>) -> DspResult<Vec<C64>> {
    fft_complex(&to_complex(x), nfft)
}

/// IFFT x[n] = (1/N) Σ X[k] e^{+j2πkn/N}.
pub fn ifft(xk: &[C64]) -> DspResult<Vec<C64>> {
    let n = xk.len();
    let c: Vec<C64> = xk.iter().map(|v| v.conj()).collect();
    let y = fft_complex(&c, Some(n))?;
    Ok(y.into_iter().map(|v| v.conj() / n as f64).collect())
}

/// Satu koefisien DFT dengan algoritma Goertzel.
pub fn goertzel(x: &[f64], k: f64) -> C64 {
    let n = x.len();
    let w = 2.0 * PI * k / n as f64;
    let c = 2.0 * w.cos();
    let (mut s1, mut s2) = (0.0f64, 0.0f64);
    for &v in x {
        let s0 = v + c * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    let re = s1 - w.cos() * s2;
    let im = w.sin() * s2;
    let ph = -w * (n as f64 - 1.0);
    C64::new(re, im) * C64::expj(ph)
}

/// Jendela rect/hann/hamming/blackman. sym=false → periodik.
pub fn window(name: &str, n: usize, sym: bool) -> DspResult<Vec<f64>> {
    if n < 1 {
        return Err("window: N >= 1".into());
    }
    let name = name.to_lowercase();
    if matches!(name.as_str(), "rect" | "rectangular" | "boxcar") {
        return Ok(vec![1.0; n]);
    }
    if n == 1 {
        return Ok(vec![1.0]);
    }
    let m = if sym { n } else { n + 1 };
    let mut w = Vec::with_capacity(n);
    for i in 0..n {
        let t = 2.0 * PI * i as f64 / (m as f64 - 1.0);
        let v = match name.as_str() {
            "hann" | "hanning" => 0.5 - 0.5 * t.cos(),
            "hamming" => 0.54 - 0.46 * t.cos(),
            "blackman" => 0.42 - 0.5 * t.cos() + 0.08 * (2.0 * t).cos(),
            _ => return Err(format!("window: jendela tidak dikenal: {name}")),
        };
        w.push(v);
    }
    Ok(w)
}

fn onesided_psd(xk: &[C64], nfft: usize, scale: f64) -> Vec<f64> {
    let nf = nfft / 2 + 1;
    let mut p: Vec<f64> = xk[..nf].iter().map(|v| v.norm_sqr() * scale).collect();
    let end = if nfft % 2 == 0 { nf - 1 } else { nf };
    for v in p.iter_mut().take(end).skip(1) {
        *v *= 2.0;
    }
    p
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// PSD satu sisi (density). Mengembalikan (f, Pxx).
pub fn periodogram(
    x: &[f64],
    fs: f64,
    win: &str,
    nfft: Option<usize>,
    detrend: bool,
) -> DspResult<(Vec<f64>, Vec<f64>)> {
    let n = x.len();
    if n == 0 {
        return Err("periodogram: input kosong".into());
    }
    let nfft = nfft.unwrap_or(n);
    let w = window(win, n, false)?;
    let mu = if detrend { mean(x) } else { 0.0 };
    let xw: Vec<f64> = x.iter().zip(&w).map(|(a, b)| (a - mu) * b).collect();
    let xk = fft(&xw, Some(nfft))?;
    let s2: f64 = w.iter().map(|v| v * v).sum();
    let p = onesided_psd(&xk, nfft, 1.0 / (fs * s2));
    let f = (0..nfft / 2 + 1).map(|k| k as f64 * fs / nfft as f64).collect();
    Ok((f, p))
}

/// PSD Welch. Mengembalikan (f, Pxx).
pub fn welch(
    x: &[f64],
    fs: f64,
    win: &str,
    nperseg: usize,
    noverlap: Option<usize>,
    nfft: Option<usize>,
    detrend: bool,
) -> DspResult<(Vec<f64>, Vec<f64>)> {
    let n = x.len();
    if n == 0 {
        return Err("welch: input kosong".into());
    }
    let nperseg = nperseg.min(n);
    let noverlap = noverlap.unwrap_or(nperseg / 2);
    if noverlap >= nperseg {
        return Err("welch: noverlap < nperseg".into());
    }
    let nfft = nfft.unwrap_or(nperseg);
    let w = window(win, nperseg, false)?;
    let step = nperseg - noverlap;
    let nseg = (n - noverlap) / step;
    let s2: f64 = w.iter().map(|v| v * v).sum();
    let scale = 1.0 / (fs * s2);
    let mut acc = vec![0.0; nfft / 2 + 1];
    let mut seg = vec![0.0; nperseg];
    for i in 0..nseg {
        let src = &x[i * step..i * step + nperseg];
        let mu = if detrend { mean(src) } else { 0.0 };
        for j in 0..nperseg {
            seg[j] = (src[j] - mu) * w[j];
        }
        let p = onesided_psd(&fft(&seg, Some(nfft))?, nfft, scale);
        for (a, b) in acc.iter_mut().zip(p) {
            *a += b;
        }
    }
    acc.iter_mut().for_each(|v| *v /= nseg as f64);
    let f = (0..nfft / 2 + 1).map(|k| k as f64 * fs / nfft as f64).collect();
    Ok((f, acc))
}

/// Hasil STFT: z[i_f][i_t].
pub struct Stft {
    pub f: Vec<f64>,
    pub t: Vec<f64>,
    pub z: Vec<Vec<C64>>,
}

/// STFT (boundary='zeros', padded=True, scaling='spectrum' seperti SciPy).
pub fn stft(x: &[f64], fs: f64, win: &str, nperseg: usize, noverlap: Option<usize>) -> DspResult<Stft> {
    if x.is_empty() {
        return Err("stft: input kosong".into());
    }
    let nperseg = nperseg.min(x.len());
    let noverlap = noverlap.unwrap_or(nperseg / 2);
    if noverlap >= nperseg {
        return Err("stft: noverlap < nperseg".into());
    }
    let step = nperseg - noverlap;
    let half = nperseg / 2;
    let mut xp = vec![0.0; half];
    xp.extend_from_slice(x);
    xp.extend(std::iter::repeat(0.0).take(half));
    let rem = (xp.len() - nperseg) % step;
    let nadd = ((step - rem) % step) % nperseg;
    xp.extend(std::iter::repeat(0.0).take(nadd));
    let nseg = (xp.len() - nperseg) / step + 1;
    let w = window(win, nperseg, false)?;
    let scale = 1.0 / w.iter().sum::<f64>();
    let nf = nperseg / 2 + 1;
    let mut z = vec![vec![C64::ZERO; nseg]; nf];
    let mut seg = vec![0.0; nperseg];
    for i in 0..nseg {
        for j in 0..nperseg {
            seg[j] = xp[i * step + j] * w[j];
        }
        let xk = fft(&seg, Some(nperseg))?;
        for k in 0..nf {
            z[k][i] = xk[k] * scale;
        }
    }
    let f = (0..nf).map(|k| k as f64 * fs / nperseg as f64).collect();
    let t = (0..nseg)
        .map(|i| (i as f64 * step as f64 + nperseg as f64 / 2.0 - half as f64) / fs)
        .collect();
    Ok(Stft { f, t, z })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fft_matches_dft() {
        for &n in &[1usize, 2, 8, 64, 7, 100] {
            let x: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 11) as f64 - 5.0).collect();
            let a = fft(&x, Some(n)).unwrap();
            let b = dft(&x);
            for i in 0..n {
                assert!((a[i] - b[i]).abs() < 1e-9, "n={n}");
            }
            let back = ifft(&a).unwrap();
            for i in 0..n {
                assert!((back[i].re - x[i]).abs() < 1e-9);
            }
        }
    }
    #[test]
    fn goertzel_matches() {
        let x: Vec<f64> = (0..50).map(|i| (i as f64 * 0.3).sin()).collect();
        let d = dft(&x);
        for k in [0usize, 3, 10, 49] {
            assert!((goertzel(&x, k as f64) - d[k]).abs() < 1e-9);
        }
    }
}
