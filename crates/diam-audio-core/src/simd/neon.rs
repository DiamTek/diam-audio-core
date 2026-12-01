//! aarch64 ARM NEON accelerated DSP & ML kernels.

#![cfg(target_arch = "aarch64")]

use core::arch::aarch64::*;

/// Computes `sum(a[i] * b[i])` using ARM NEON.
///
/// # Safety
/// Caller must ensure ARM NEON is supported (baseline on `aarch64`).
#[target_feature(enable = "neon")]
pub unsafe fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0_usize;

        // SAFETY: Loop bounds guarantee `i + 8 <= n <= min(a.len(), b.len())`.
        while i + 8 <= n {
            let a0 = vld1q_f32(pa.add(i));
            let b0 = vld1q_f32(pb.add(i));
            let a1 = vld1q_f32(pa.add(i + 4));
            let b1 = vld1q_f32(pb.add(i + 4));
            acc0 = vfmaq_f32(acc0, a0, b0);
            acc1 = vfmaq_f32(acc1, a1, b1);
            i += 8;
        }

        // SAFETY: Loop bounds guarantee `i + 4 <= n`.
        while i + 4 <= n {
            let a0 = vld1q_f32(pa.add(i));
            let b0 = vld1q_f32(pb.add(i));
            acc0 = vfmaq_f32(acc0, a0, b0);
            i += 4;
        }

        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            sum += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        sum
    }
}

/// Computes a 64-tap FIR convolution `sum(history[i] * coeffs[i])` using ARM NEON.
///
/// # Safety
/// Caller must ensure ARM NEON is supported (baseline on `aarch64`).
#[target_feature(enable = "neon")]
pub unsafe fn fir_convolve_64(history: &[f32; 64], coeffs: &[f32; 64]) -> f32 {
    let ph = history.as_ptr();
    let pc = coeffs.as_ptr();

    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);

        // SAFETY: Both arrays have fixed length 64; offsets 0..64 are always in bounds.
        for chunk in 0..4 {
            let base = chunk * 16;
            acc0 = vfmaq_f32(acc0, vld1q_f32(ph.add(base)), vld1q_f32(pc.add(base)));
            acc1 = vfmaq_f32(
                acc1,
                vld1q_f32(ph.add(base + 4)),
                vld1q_f32(pc.add(base + 4)),
            );
            acc2 = vfmaq_f32(
                acc2,
                vld1q_f32(ph.add(base + 8)),
                vld1q_f32(pc.add(base + 8)),
            );
            acc3 = vfmaq_f32(
                acc3,
                vld1q_f32(ph.add(base + 12)),
                vld1q_f32(pc.add(base + 12)),
            );
        }

        let sum01 = vaddq_f32(acc0, acc1);
        let sum23 = vaddq_f32(acc2, acc3);
        vaddvq_f32(vaddq_f32(sum01, sum23))
    }
}

/// Computes `sum(x[i] * x[i])` using ARM NEON.
///
/// # Safety
/// Caller must ensure ARM NEON is supported (baseline on `aarch64`).
#[target_feature(enable = "neon")]
pub unsafe fn sum_sq(x: &[f32]) -> f32 {
    let n = x.len();
    let px = x.as_ptr();

    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0_usize;

        // SAFETY: Loop bounds guarantee `i + 8 <= n`.
        while i + 8 <= n {
            let x0 = vld1q_f32(px.add(i));
            let x1 = vld1q_f32(px.add(i + 4));
            acc0 = vfmaq_f32(acc0, x0, x0);
            acc1 = vfmaq_f32(acc1, x1, x1);
            i += 8;
        }

        // SAFETY: Loop bounds guarantee `i + 4 <= n`.
        while i + 4 <= n {
            let x0 = vld1q_f32(px.add(i));
            acc0 = vfmaq_f32(acc0, x0, x0);
            i += 4;
        }

        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            let v = *px.add(i);
            sum += v * v;
            i += 1;
        }
        sum
    }
}

/// Computes `max(|x[i]|)` using ARM NEON.
///
/// # Safety
/// Caller must ensure ARM NEON is supported (baseline on `aarch64`).
#[target_feature(enable = "neon")]
pub unsafe fn max_abs(x: &[f32]) -> f32 {
    let n = x.len();
    let px = x.as_ptr();

    unsafe {
        let mut vmax0 = vdupq_n_f32(0.0);
        let mut vmax1 = vdupq_n_f32(0.0);
        let mut i = 0_usize;

        // SAFETY: Loop bounds guarantee `i + 8 <= n`.
        while i + 8 <= n {
            let x0 = vabsq_f32(vld1q_f32(px.add(i)));
            let x1 = vabsq_f32(vld1q_f32(px.add(i + 4)));
            vmax0 = vmaxq_f32(vmax0, x0);
            vmax1 = vmaxq_f32(vmax1, x1);
            i += 8;
        }

        // SAFETY: Loop bounds guarantee `i + 4 <= n`.
        while i + 4 <= n {
            let x0 = vabsq_f32(vld1q_f32(px.add(i)));
            vmax0 = vmaxq_f32(vmax0, x0);
            i += 4;
        }

        let mut peak = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        while i < n {
            let a = (*px.add(i)).abs();
            if a > peak {
                peak = a;
            }
            i += 1;
        }
        peak
    }
}

/// Scales `dst` in place: `dst[i] *= gain` using ARM NEON.
///
/// # Safety
/// Caller must ensure ARM NEON is supported (baseline on `aarch64`).
#[target_feature(enable = "neon")]
pub unsafe fn scale(dst: &mut [f32], gain: f32) {
    let n = dst.len();
    let pd = dst.as_mut_ptr();
    unsafe {
        let g = vdupq_n_f32(gain);
        let mut i = 0_usize;

        // SAFETY: Loop bounds guarantee `i + 4 <= n`.
        while i + 4 <= n {
            let v = vld1q_f32(pd.add(i));
            vst1q_f32(pd.add(i), vmulq_f32(v, g));
            i += 4;
        }

        while i < n {
            *pd.add(i) *= gain;
            i += 1;
        }
    }
}

/// Accumulates `src` into `dst`: `dst[i] += src[i]` using ARM NEON.
///
/// # Safety
/// Caller must ensure ARM NEON is supported (baseline on `aarch64`).
#[target_feature(enable = "neon")]
pub unsafe fn add_into(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    let pd = dst.as_mut_ptr();
    let ps = src.as_ptr();
    let mut i = 0_usize;

    unsafe {
        // SAFETY: Loop bounds guarantee `i + 4 <= n <= min(dst.len(), src.len())`.
        while i + 4 <= n {
            let vd = vld1q_f32(pd.add(i));
            let vs = vld1q_f32(ps.add(i));
            vst1q_f32(pd.add(i), vaddq_f32(vd, vs));
            i += 4;
        }

        while i < n {
            *pd.add(i) += *ps.add(i);
            i += 1;
        }
    }
}

/// Multiplies `dst` by `src` in place: `dst[i] *= src[i]` using ARM NEON.
///
/// # Safety
/// Caller must ensure ARM NEON is supported (baseline on `aarch64`).
#[target_feature(enable = "neon")]
pub unsafe fn mul_into(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    let pd = dst.as_mut_ptr();
    let ps = src.as_ptr();
    let mut i = 0_usize;

    unsafe {
        // SAFETY: Loop bounds guarantee `i + 4 <= n <= min(dst.len(), src.len())`.
        while i + 4 <= n {
            let vd = vld1q_f32(pd.add(i));
            let vs = vld1q_f32(ps.add(i));
            vst1q_f32(pd.add(i), vmulq_f32(vd, vs));
            i += 4;
        }

        while i < n {
            *pd.add(i) *= *ps.add(i);
            i += 1;
        }
    }
}

/// Fused multiply-add into `dst`: `dst[i] += src[i] * scale` using ARM NEON.
///
/// # Safety
/// Caller must ensure ARM NEON is supported (baseline on `aarch64`).
#[target_feature(enable = "neon")]
pub unsafe fn mul_add(dst: &mut [f32], src: &[f32], scale: f32) {
    let n = dst.len().min(src.len());
    let pd = dst.as_mut_ptr();
    let ps = src.as_ptr();
    unsafe {
        let sv = vdupq_n_f32(scale);
        let mut i = 0_usize;

        // SAFETY: Loop bounds guarantee `i + 4 <= n <= min(dst.len(), src.len())`.
        while i + 4 <= n {
            let vd = vld1q_f32(pd.add(i));
            let vs = vld1q_f32(ps.add(i));
            vst1q_f32(pd.add(i), vfmaq_f32(vd, vs, sv));
            i += 4;
        }

        while i < n {
            *pd.add(i) += *ps.add(i) * scale;
            i += 1;
        }
    }
}

/// Subtracts `b` from `a` into `dst`: `dst[i] = a[i] - b[i]` using ARM NEON.
///
/// # Safety
/// Caller must ensure ARM NEON is supported (baseline on `aarch64`).
#[target_feature(enable = "neon")]
pub unsafe fn sub_slices(dst: &mut [f32], a: &[f32], b: &[f32]) {
    let n = dst.len().min(a.len()).min(b.len());
    let pd = dst.as_mut_ptr();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0_usize;

    unsafe {
        // SAFETY: Loop bounds guarantee `i + 4 <= n` across all three slices.
        while i + 4 <= n {
            let va = vld1q_f32(pa.add(i));
            let vb = vld1q_f32(pb.add(i));
            vst1q_f32(pd.add(i), vsubq_f32(va, vb));
            i += 4;
        }

        while i < n {
            *pd.add(i) = *pa.add(i) - *pb.add(i);
            i += 1;
        }
    }
}

/// Accumulates complex magnitude squared: `dst[i] += re[i]^2 + im[i]^2` using ARM NEON.
///
/// # Safety
/// Caller must ensure ARM NEON is supported (baseline on `aarch64`).
#[target_feature(enable = "neon")]
pub unsafe fn complex_mag_sq_acc(dst: &mut [f32], re: &[f32], im: &[f32]) {
    let n = dst.len().min(re.len()).min(im.len());
    let pd = dst.as_mut_ptr();
    let pr = re.as_ptr();
    let pm = im.as_ptr();
    let mut i = 0_usize;

    unsafe {
        // SAFETY: Loop bounds guarantee `i + 4 <= n` across all three slices.
        while i + 4 <= n {
            let vd = vld1q_f32(pd.add(i));
            let vr = vld1q_f32(pr.add(i));
            let vm = vld1q_f32(pm.add(i));
            let tmp = vfmaq_f32(vd, vr, vr);
            vst1q_f32(pd.add(i), vfmaq_f32(tmp, vm, vm));
            i += 4;
        }

        while i < n {
            let r = *pr.add(i);
            let m = *pm.add(i);
            *pd.add(i) += r * r + m * m;
            i += 1;
        }
    }
}

/// Complex multiply-accumulate: `acc += a * b` using ARM NEON.
///
/// # Safety
/// Caller must ensure ARM NEON is supported (baseline on `aarch64`).
#[target_feature(enable = "neon")]
pub unsafe fn complex_mac(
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

    let p_acc_re = acc_re.as_mut_ptr();
    let p_acc_im = acc_im.as_mut_ptr();
    let p_a_re = a_re.as_ptr();
    let p_a_im = a_im.as_ptr();
    let p_b_re = b_re.as_ptr();
    let p_b_im = b_im.as_ptr();

    let mut i = 0_usize;

    unsafe {
        // SAFETY: Loop bounds guarantee `i + 4 <= n` across all six slices.
        while i + 4 <= n {
            let ar = vld1q_f32(p_a_re.add(i));
            let ai = vld1q_f32(p_a_im.add(i));
            let br = vld1q_f32(p_b_re.add(i));
            let bi = vld1q_f32(p_b_im.add(i));

            let acc_r = vld1q_f32(p_acc_re.add(i));
            let acc_i = vld1q_f32(p_acc_im.add(i));

            let r_out = vfmsq_f32(vfmaq_f32(acc_r, ar, br), ai, bi);
            let i_out = vfmaq_f32(vfmaq_f32(acc_i, ar, bi), ai, br);

            vst1q_f32(p_acc_re.add(i), r_out);
            vst1q_f32(p_acc_im.add(i), i_out);
            i += 4;
        }

        while i < n {
            let ar = *p_a_re.add(i);
            let ai = *p_a_im.add(i);
            let br = *p_b_re.add(i);
            let bi = *p_b_im.add(i);
            *p_acc_re.add(i) += ar * br - ai * bi;
            *p_acc_im.add(i) += ar * bi + ai * br;
            i += 1;
        }
    }
}

/// Scaled conjugate complex multiply-accumulate for PBFDAF AEC NLMS:
/// `acc += mu * scale_inv * conj(a) * b` using ARM NEON.
///
/// # Safety
/// Caller must ensure ARM NEON is supported (baseline on `aarch64`).
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn complex_conj_mac_scale(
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

    let p_acc_re = acc_re.as_mut_ptr();
    let p_acc_im = acc_im.as_mut_ptr();
    let p_a_re = a_re.as_ptr();
    let p_a_im = a_im.as_ptr();
    let p_b_re = b_re.as_ptr();
    let p_b_im = b_im.as_ptr();
    let p_scale = scale_inv.as_ptr();
    unsafe {
        let mu_v = vdupq_n_f32(mu);

        let mut i = 0_usize;

        // SAFETY: Loop bounds guarantee `i + 4 <= n` across all seven slices.
        while i + 4 <= n {
            let ar = vld1q_f32(p_a_re.add(i));
            let ai = vld1q_f32(p_a_im.add(i));
            let br = vld1q_f32(p_b_re.add(i));
            let bi = vld1q_f32(p_b_im.add(i));
            let s = vld1q_f32(p_scale.add(i));

            let step = vmulq_f32(mu_v, s);
            let re_prod = vfmaq_f32(vmulq_f32(ai, bi), ar, br);
            let im_prod = vfmsq_f32(vmulq_f32(ar, bi), ai, br);

            let acc_r = vld1q_f32(p_acc_re.add(i));
            let acc_i = vld1q_f32(p_acc_im.add(i));

            vst1q_f32(p_acc_re.add(i), vfmaq_f32(acc_r, step, re_prod));
            vst1q_f32(p_acc_im.add(i), vfmaq_f32(acc_i, step, im_prod));
            i += 4;
        }

        while i < n {
            let ar = *p_a_re.add(i);
            let ai = *p_a_im.add(i);
            let br = *p_b_re.add(i);
            let bi = *p_b_im.add(i);
            let step = mu * *p_scale.add(i);
            *p_acc_re.add(i) += step * (ar * br + ai * bi);
            *p_acc_im.add(i) += step * (ar * bi - ai * br);
            i += 1;
        }
    }
}

/// Quantized INT8 matrix-vector multiply with per-row dequantization scale using ARM NEON.
///
/// # Safety
/// Caller must ensure ARM NEON is supported (baseline on `aarch64`).
#[target_feature(enable = "neon")]
pub unsafe fn matvec_i8_f32(
    weights_i8: &[i8],
    row_scales: &[f32],
    input: &[f32],
    output: &mut [f32],
) {
    let cols = input.len();
    let mut rows = output.len().min(row_scales.len());
    if cols == 0 {
        for o in &mut output[..rows] {
            *o = 0.0;
        }
        return;
    }
    rows = rows.min(weights_i8.len() / cols);
    let px = input.as_ptr();

    unsafe {
        for r in 0..rows {
            let row_ptr = weights_i8.as_ptr().add(r * cols);
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut c = 0_usize;

            // SAFETY: `r < rows` and `c + 8 <= cols` ensure 8 bytes in `row_ptr` and 8 `f32` in `px`.
            while c + 8 <= cols {
                let w8 = vld1_s8(row_ptr.add(c));
                let w16 = vmovl_s8(w8);
                let w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16)));
                let w1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16)));
                let x0 = vld1q_f32(px.add(c));
                let x1 = vld1q_f32(px.add(c + 4));
                acc0 = vfmaq_f32(acc0, w0, x0);
                acc1 = vfmaq_f32(acc1, w1, x1);
                c += 8;
            }

            let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
            while c < cols {
                sum += (*row_ptr.add(c) as f32) * *px.add(c);
                c += 1;
            }
            *output.get_unchecked_mut(r) = *row_scales.get_unchecked(r) * sum;
        }
    }
}
