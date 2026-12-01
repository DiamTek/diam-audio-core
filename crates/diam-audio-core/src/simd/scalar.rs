//! Portable deterministic scalar reference DSP & ML kernels.

/// Computes the dot product `sum(a[i] * b[i])` over `min(a.len(), b.len())`.
#[inline]
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0_f32;
    for (&av, &bv) in a[..n].iter().zip(&b[..n]) {
        acc += av * bv;
    }
    acc
}

/// Computes a 64-tap FIR convolution `sum(history[i] * coeffs[i])`.
#[inline]
pub fn fir_convolve_64(history: &[f32; 64], coeffs: &[f32; 64]) -> f32 {
    let mut acc = 0.0_f32;
    for i in 0..64 {
        acc += history[i] * coeffs[i];
    }
    acc
}

/// Computes the sum of squares `sum(x[i] * x[i])`.
#[inline]
pub fn sum_sq(x: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for &v in x {
        acc += v * v;
    }
    acc
}

/// Computes the maximum absolute value `max(|x[i]|)`. Returns `0.0` if `x` is empty.
#[inline]
pub fn max_abs(x: &[f32]) -> f32 {
    let mut peak = 0.0_f32;
    for &v in x {
        let a = v.abs();
        if a > peak {
            peak = a;
        }
    }
    peak
}

/// Scales `dst` in place: `dst[i] *= gain`.
#[inline]
pub fn scale(dst: &mut [f32], gain: f32) {
    for d in dst.iter_mut() {
        *d *= gain;
    }
}

/// Accumulates `src` into `dst`: `dst[i] += src[i]`.
#[inline]
pub fn add_into(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
        *d += s;
    }
}

/// Multiplies `dst` by `src` in place: `dst[i] *= src[i]`.
#[inline]
pub fn mul_into(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
        *d *= s;
    }
}

/// Fused multiply-add into `dst`: `dst[i] += src[i] * scale`.
#[inline]
pub fn mul_add(dst: &mut [f32], src: &[f32], scale: f32) {
    let n = dst.len().min(src.len());
    for (d, &s) in dst[..n].iter_mut().zip(&src[..n]) {
        *d += s * scale;
    }
}

/// Subtracts `b` from `a` into `dst`: `dst[i] = a[i] - b[i]`.
#[inline]
pub fn sub_slices(dst: &mut [f32], a: &[f32], b: &[f32]) {
    let n = dst.len().min(a.len()).min(b.len());
    for i in 0..n {
        dst[i] = a[i] - b[i];
    }
}

/// Accumulates complex magnitude squared: `dst[i] += re[i]^2 + im[i]^2`.
#[inline]
pub fn complex_mag_sq_acc(dst: &mut [f32], re: &[f32], im: &[f32]) {
    let n = dst.len().min(re.len()).min(im.len());
    for i in 0..n {
        let r = re[i];
        let m = im[i];
        dst[i] += r * r + m * m;
    }
}

/// Complex multiply-accumulate: `acc += a * b`.
#[inline]
pub fn complex_mac(
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    a_re: &[f32],
    a_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
) {
    let n = acc_re
        .len()
        .min(acc_im.len())
        .min(a_re.len())
        .min(a_im.len())
        .min(b_re.len())
        .min(b_im.len());

    for i in 0..n {
        let ar = a_re[i];
        let ai = a_im[i];
        let br = b_re[i];
        let bi = b_im[i];
        acc_re[i] += ar * br - ai * bi;
        acc_im[i] += ar * bi + ai * br;
    }
}

/// Scaled conjugate complex multiply-accumulate for PBFDAF AEC NLMS:
/// `acc += mu * scale_inv * conj(a) * b`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn complex_conj_mac_scale(
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    a_re: &[f32],
    a_im: &[f32],
    b_re: &[f32],
    b_im: &[f32],
    scale_inv: &[f32],
    mu: f32,
) {
    let n = acc_re
        .len()
        .min(acc_im.len())
        .min(a_re.len())
        .min(a_im.len())
        .min(b_re.len())
        .min(b_im.len())
        .min(scale_inv.len());

    for i in 0..n {
        let ar = a_re[i];
        let ai = a_im[i];
        let br = b_re[i];
        let bi = b_im[i];
        let step = mu * scale_inv[i];
        acc_re[i] += step * (ar * br + ai * bi);
        acc_im[i] += step * (ar * bi - ai * br);
    }
}

/// Quantized INT8 matrix-vector multiply with per-row dequantization scale:
/// `output[r] = row_scales[r] * sum_c (weights_i8[r * cols + c] as f32) * input[c]`.
#[inline]
pub fn matvec_i8_f32(weights_i8: &[i8], row_scales: &[f32], input: &[f32], output: &mut [f32]) {
    let cols = input.len();
    let mut rows = output.len().min(row_scales.len());
    if cols == 0 {
        for o in &mut output[..rows] {
            *o = 0.0;
        }
        return;
    }
    rows = rows.min(weights_i8.len() / cols);

    for r in 0..rows {
        let row = &weights_i8[r * cols..(r + 1) * cols];
        let mut acc = 0.0_f32;
        for (&w, &x) in row.iter().zip(input.iter()) {
            acc += (w as f32) * x;
        }
        output[r] = row_scales[r] * acc;
    }
}
