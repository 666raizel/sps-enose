//! Aljabar linear kecil: eliminasi Gauss dengan pivot parsial.
use crate::DspResult;

/// Selesaikan A x = b. `a` disimpan baris-mayor (n x n).
pub fn solve_linear(a: &[f64], b: &[f64]) -> DspResult<Vec<f64>> {
    let n = b.len();
    if a.len() != n * n {
        return Err("solve_linear: ukuran matriks tidak cocok".into());
    }
    let mut m = a.to_vec();
    let mut r = b.to_vec();
    for col in 0..n {
        // pivot parsial
        let mut piv = col;
        let mut best = m[col * n + col].abs();
        for row in col + 1..n {
            let v = m[row * n + col].abs();
            if v > best {
                best = v;
                piv = row;
            }
        }
        if best < 1e-300 {
            return Err("solve_linear: matriks singular".into());
        }
        if piv != col {
            for j in 0..n {
                m.swap(col * n + j, piv * n + j);
            }
            r.swap(col, piv);
        }
        let d = m[col * n + col];
        for row in col + 1..n {
            let f = m[row * n + col] / d;
            if f != 0.0 {
                for j in col..n {
                    m[row * n + j] -= f * m[col * n + j];
                }
                r[row] -= f * r[col];
            }
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let mut s = r[row];
        for j in row + 1..n {
            s -= m[row * n + j] * x[j];
        }
        x[row] = s / m[row * n + row];
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn solve_3x3() {
        let a = [2.0, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0];
        let b = [8.0, -11.0, -3.0];
        let x = solve_linear(&a, &b).unwrap();
        let e = [2.0, 3.0, -1.0];
        for i in 0..3 {
            assert!((x[i] - e[i]).abs() < 1e-12);
        }
    }
}
