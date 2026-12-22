//! The numeric inner loops: float matrix product, int8 dot product, softmax, GELU.
//!
//! Every loop is written once as portable code that LLVM can vectorise. On x86-64 the
//! same code is compiled a second time with AVX2 and FMA enabled and chosen at run time,
//! so one binary runs on old processors and is still fast on recent ones.

const PANEL: usize = 16;

/// A `k x m` matrix stored as column panels, ready to be the right side of a product.
pub struct Packed {
    pub k: usize,
    pub m: usize,
    data: Vec<f32>,
}

impl Packed {
    /// `at(row, col)` supplies the values.
    pub fn new(k: usize, m: usize, at: impl Fn(usize, usize) -> f32) -> Self {
        let mut packed = Packed { k, m, data: Vec::new() };
        packed.refill(k, m, at);
        packed
    }

    /// Reuse the allocation for another matrix.
    pub fn refill(&mut self, k: usize, m: usize, at: impl Fn(usize, usize) -> f32) {
        (self.k, self.m) = (k, m);
        self.data.clear();
        self.data.resize(k * m.div_ceil(PANEL) * PANEL, 0.0);
        for (p, panel) in self.data.chunks_exact_mut((k * PANEL).max(1)).enumerate() {
            let first = p * PANEL;
            for (row, out) in panel.chunks_exact_mut(PANEL).enumerate() {
                for (j, o) in out.iter_mut().enumerate().take(m - first) {
                    *o = at(row, first + j);
                }
            }
        }
    }
}

macro_rules! dispatch {
    ($(#[$doc:meta])* $name:ident, $generic:ident, ($($arg:ident: $ty:ty),*) $(-> $ret:ty)?) => {
        $(#[$doc])*
        pub fn $name($($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                fn fast($($arg: $ty),*) $(-> $ret)? {
                    $generic::<true>($($arg),*)
                }
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    // SAFETY: both features were just detected on this processor.
                    return unsafe { fast($($arg),*) };
                }
            }
            $generic::<{ cfg!(target_arch = "aarch64") }>($($arg),*)
        }
    };
}

dispatch!(
    /// `out = a * w`, where `a` is `n x k` in row order and `out` is `n x m`.
    matmul, matmul_impl, (a: &[f32], w: &Packed, out: &mut [f32]));
dispatch!(
    /// Dot product of two int8 vectors of equal length.
    dot_i8, dot_i8_impl, (a: &[i8], b: &[i8]) -> i32);
dispatch!(
    /// Softmax of each row of length `n`, in place, after multiplying by `scale`.
    softmax_rows, softmax_impl, (x: &mut [f32], n: usize, scale: f32));
dispatch!(
    /// Normalise each row to mean 0 and variance 1, then scale by `w` and shift by `b`.
    layer_norm, layer_norm_impl, (x: &mut [f32], w: &[f32], b: &[f32]));
dispatch!(
    /// The exact (erf) form of GELU, in place.
    gelu, gelu_impl, (x: &mut [f32]));

#[inline(always)]
fn madd<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA { a.mul_add(b, c) } else { a * b + c }
}

type Block<const R: usize> = [[f32; PANEL]; R];

#[inline(always)]
fn matmul_impl<const FMA: bool>(a: &[f32], w: &Packed, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if FMA && is_x86_feature_detected!("avx512f") {
        // SAFETY: AVX-512F was just detected.
        let wide = |a: &[f32], panel: &[f32], acc: &mut Block<12>| unsafe { block_avx512(a, panel, acc) };
        return by_blocks::<FMA, 12>(a, w, out, wide);
    }
    by_blocks::<FMA, 6>(a, w, out, |a, panel, acc| block::<FMA, 6>(a, panel, acc));
}

/// Walk over the output in blocks of R rows by one panel. `full` computes one block.
#[inline(always)]
fn by_blocks<const FMA: bool, const R: usize>(
    a: &[f32],
    w: &Packed,
    out: &mut [f32],
    full: impl Fn(&[f32], &[f32], &mut Block<R>),
) {
    let (k, m) = (w.k, w.m);
    if k == 0 || m == 0 {
        out.fill(0.0);
        return;
    }
    let n = a.len() / k;
    assert_eq!(a.len(), n * k);
    assert_eq!(out.len(), n * m);
    for (p, panel) in w.data.chunks_exact(k * PANEL).enumerate() {
        let (first, width) = (p * PANEL, PANEL.min(m - p * PANEL));
        let mut store = |row: usize, values: &[f32; PANEL]| {
            let at = row * m + first;
            out[at..at + width].copy_from_slice(&values[..width]);
        };
        let whole = n - n % R;
        for i in (0..whole).step_by(R) {
            let mut acc = [[0f32; PANEL]; R];
            full(&a[i * k..(i + R) * k], panel, &mut acc);
            acc.iter().enumerate().for_each(|(r, row)| store(i + r, row));
        }
        for i in whole..n {
            let mut acc = [[0f32; PANEL]; 1];
            block::<FMA, 1>(&a[i * k..(i + 1) * k], panel, &mut acc);
            store(i, &acc[0]);
        }
    }
}

#[inline(always)]
fn block<const FMA: bool, const R: usize>(a: &[f32], panel: &[f32], acc: &mut Block<R>) {
    let k = a.len() / R;
    let rows: [&[f32]; R] = std::array::from_fn(|r| &a[r * k..(r + 1) * k]);
    let mut sum = *acc;
    for (l, line) in panel.as_chunks::<PANEL>().0.iter().enumerate().take(k) {
        for r in 0..R {
            let x = rows[r][l];
            for j in 0..PANEL {
                sum[r][j] = madd::<FMA>(x, line[j], sum[r][j]);
            }
        }
    }
    *acc = sum;
}

/// The same block with 512-bit registers, which LLVM does not choose by itself.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn block_avx512(a: &[f32], panel: &[f32], acc: &mut Block<12>) {
    use std::arch::x86_64::{
        _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps,
    };
    let k = a.len() / 12;
    assert!(a.len() == 12 * k && panel.len() == k * PANEL);
    let mut sum = [_mm512_setzero_ps(); 12];
    for l in 0..k {
        // SAFETY: l < k, r < 12 and the lengths asserted above keep both reads in bounds.
        unsafe {
            let line = _mm512_loadu_ps(panel.as_ptr().add(l * PANEL));
            for (r, s) in sum.iter_mut().enumerate() {
                *s = _mm512_fmadd_ps(_mm512_set1_ps(*a.get_unchecked(r * k + l)), line, *s);
            }
        }
    }
    for (row, s) in acc.iter_mut().zip(sum) {
        // SAFETY: a row holds exactly sixteen floats.
        unsafe { _mm512_storeu_ps(row.as_mut_ptr(), s) };
    }
}

#[inline(always)]
fn dot_i8_impl<const FMA: bool>(a: &[i8], b: &[i8]) -> i32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| i32::from(i16::from(x) * i16::from(y))).sum()
}

/// e^x to about 1e-7 relative error, without branches so that it vectorises.
#[inline(always)]
fn exp<const FMA: bool>(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    // Adding 1.5 * 2^23 rounds to the nearest integer and leaves it in the low bits.
    let shifted = madd::<FMA>(x, std::f32::consts::LOG2_E, 12_582_912.0);
    let n = shifted - 12_582_912.0;
    let r = madd::<FMA>(n, -0.693_359_4, x);
    let r = madd::<FMA>(n, 2.121_944_4e-4, r);
    let mut p = 1.987_569_1e-4;
    for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5, 1.0, 1.0] {
        p = madd::<FMA>(p, r, c);
    }
    let power = shifted.to_bits().wrapping_sub(12_582_912f32.to_bits()).wrapping_add(127) << 23;
    p * f32::from_bits(power)
}

#[inline(always)]
fn softmax_impl<const FMA: bool>(x: &mut [f32], n: usize, scale: f32) {
    for row in x.chunks_exact_mut(n) {
        let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| if v > m { v } else { m });
        for v in row.iter_mut() {
            *v = exp::<FMA>((*v - max) * scale);
        }
        let inverse = 1.0 / sum_by(row, |v| v);
        for v in row.iter_mut() {
            *v *= inverse;
        }
    }
}

/// Sum of f(x) in sixteen lanes. A plain float sum has a fixed order and cannot vectorise.
#[inline(always)]
fn sum_by(x: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let mut lanes = [0f32; 16];
    let (blocks, rest) = x.as_chunks::<16>();
    for block in blocks {
        for (lane, &v) in lanes.iter_mut().zip(block) {
            *lane += f(v);
        }
    }
    lanes.iter().sum::<f32>() + rest.iter().map(|&v| f(v)).sum::<f32>()
}

#[inline(always)]
fn layer_norm_impl<const FMA: bool>(x: &mut [f32], w: &[f32], b: &[f32]) {
    let n = w.len();
    for row in x.chunks_exact_mut(n) {
        let mean = sum_by(row, |v| v) / n as f32;
        let variance = sum_by(row, |v| (v - mean) * (v - mean)) / n as f32;
        let inverse = 1.0 / (variance + 1e-12).sqrt();
        for ((v, &w), &b) in row.iter_mut().zip(w).zip(b) {
            *v = madd::<FMA>((*v - mean) * inverse, w, b);
        }
    }
}

/// x * Phi(x), with erf from Abramowitz and Stegun 7.1.26 (error below 1.5e-7).
#[inline(always)]
fn gelu_impl<const FMA: bool>(x: &mut [f32]) {
    for v in x.iter_mut() {
        let z = v.abs() * std::f32::consts::FRAC_1_SQRT_2;
        let t = 1.0 / madd::<FMA>(z, 0.327_591_1, 1.0);
        let mut p = 1.061_405_4;
        for c in [-1.453_152, 1.421_413_7, -0.284_496_74, 0.254_829_6] {
            p = madd::<FMA>(p, t, c);
        }
        let erf = 1.0 - p * t * exp::<FMA>(-z * z);
        *v = 0.5 * (*v + v.abs() * erf);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_matches_the_definition() {
        for (n, k, m) in [(1, 1, 1), (7, 5, 17), (13, 32, 33), (6, 3, 16), (29, 40, 50)] {
            let a: Vec<f32> = (0..n * k).map(|i| (i as f32 * 0.37).sin()).collect();
            let b: Vec<f32> = (0..k * m).map(|i| (i as f32 * 0.73).cos()).collect();
            let mut out = vec![9.0; n * m];
            matmul(&a, &Packed::new(k, m, |r, c| b[r * m + c]), &mut out);
            for i in 0..n {
                for j in 0..m {
                    let want: f32 = (0..k).map(|l| a[i * k + l] * b[l * m + j]).sum();
                    assert!((out[i * m + j] - want).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn exp_softmax_and_gelu_are_accurate() {
        for i in -800..800 {
            let x = i as f32 / 10.0;
            let (got, want) = (exp::<false>(x), x.exp());
            assert!((got - want).abs() <= want * 3e-6, "exp({x}) = {got}, want {want}");
        }
        let mut row = vec![1.0, 2.0, 3.0];
        softmax_rows(&mut row, 3, 1.0);
        for (got, want) in row.iter().zip([0.090_030_57, 0.244_728_47, 0.665_240_96]) {
            assert!((got - want).abs() < 1e-6);
        }
        // Reference values of x * Phi(x).
        let mut x = vec![-3.0, -1.0, 0.0, 0.5, 2.0];
        gelu(&mut x);
        for (got, want) in x.iter().zip([-0.004_049_7, -0.158_655_25, 0.0, 0.345_731_23, 1.954_499_7]) {
            assert!((got - want).abs() < 1e-5, "{got} {want}");
        }
    }

    #[test]
    fn int8_dot_survives_extreme_values() {
        let (a, b) = (vec![-128i8; 384], vec![-128i8; 384]);
        assert_eq!(dot_i8(&a, &b), 384 * 16384);
        assert_eq!(dot_i8(&a, &vec![127; 384]), -384 * 16256);
    }
}
