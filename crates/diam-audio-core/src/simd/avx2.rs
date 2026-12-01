//! x86_64 AVX2 + FMA accelerated DSP & ML kernels.

#![cfg(target_arch = "x86_64")]

use core::arch::x86_64::*;

/// Horizontal sum of 8 `f32` lanes in an `__m256` vector.
///
/// # Safety
/// Caller must ensure AVX2 is supported by the CPU.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sum64 = _mm_add_ps(sum128, shuf);
    let hi64 = _mm_movehl_ps(sum64, sum64);
    let sum32 = _mm_add_ss(sum64, hi64);
    _mm_cvtss_f32(sum32)
}

/// Horizontal maximum of 8 `f32` lanes in an `__m256` vector.
///
/// # Safety
/// Caller must ensure AVX2 is supported by the CPU.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hmax_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let max128 = _mm_max_ps(lo, hi);
    let shuf = _mm_movehdup_ps(max128);
    let max64 = _mm_max_ps(max128, shuf);
    let hi64 = _mm_movehl_ps(max64, max64);
    let max32 = _mm_max_ss(max64, hi64);
    _mm_cvtss_f32(max32)
}

/// Computes `sum(a[i] * b[i])` using AVX2 + FMA.
///
/// # Safety
/// Caller must ensure AVX2 and FMA are supported by the CPU.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0_usize;

        // SAFETY: Loop bounds guarantee `i + 16 <= n <= min(a.len(), b.len())`.
        while i + 16 <= n {
            let a0 = _mm256_loadu_ps(pa.add(i));
            let b0 = _mm256_loadu_ps(pb.add(i));
            let a1 = _mm256_loadu_ps(pa.add(i + 8));
            let b1 = _mm256_loadu_ps(pb.add(i + 8));
            acc0 = _mm256_fmadd_ps(a0, b0, acc0);
            acc1 = _mm256_fmadd_ps(a1, b1, acc1);
            i += 16;
        }

        // SAFETY: Loop bounds guarantee `i + 8 <= n`.
        while i + 8 <= n {
            let a0 = _mm256_loadu_ps(pa.add(i));
            let b0 = _mm256_loadu_ps(pb.add(i));
            acc0 = _mm256_fmadd_ps(a0, b0, acc0);
            i += 8;
        }

        let mut sum = hsum_ps(_mm256_add_ps(acc0, acc1));
        while i < n {
            sum += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        sum
    }
}

/// Computes a 64-tap FIR convolution `sum(history[i] * coeffs[i])` using AVX2 + FMA.
///
/// # Safety
/// Caller must ensure AVX2 and FMA are supported by the CPU.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn fir_convolve_64(history: &[f32; 64], coeffs: &[f32; 64]) -> f32 {
    let ph = history.as_ptr();
    let pc = coeffs.as_ptr();

    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        // SAFETY: Both arrays have fixed length 64; offsets 0..64 are always in bounds.
        for chunk in 0..2 {
            let base = chunk * 32;
            acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ph.add(base)),
                _mm256_loadu_ps(pc.add(base)),
                acc0,
            );
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ph.add(base + 8)),
                _mm256_loadu_ps(pc.add(base + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ph.add(base + 16)),
                _mm256_loadu_ps(pc.add(base + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ph.add(base + 24)),
                _mm256_loadu_ps(pc.add(base + 24)),
                acc3,
            );
        }

        let sum01 = _mm256_add_ps(acc0, acc1);
        let sum23 = _mm256_add_ps(acc2, acc3);
        hsum_ps(_mm256_add_ps(sum01, sum23))
    }
}

/// Computes `sum(x[i] * x[i])` using AVX2 + FMA.
///
/// # Safety
/// Caller must ensure AVX2 and FMA are supported by the CPU.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn sum_sq(x: &[f32]) -> f32 {
    let n = x.len();
    let px = x.as_ptr();

    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0_usize;

        // SAFETY: Loop bounds guarantee `i + 16 <= n`.
        while i + 16 <= n {
            let x0 = _mm256_loadu_ps(px.add(i));
            let x1 = _mm256_loadu_ps(px.add(i + 8));
            acc0 = _mm256_fmadd_ps(x0, x0, acc0);
            acc1 = _mm256_fmadd_ps(x1, x1, acc1);
            i += 16;
        }

        // SAFETY: Loop bounds guarantee `i + 8 <= n`.
        while i + 8 <= n {
            let x0 = _mm256_loadu_ps(px.add(i));
            acc0 = _mm256_fmadd_ps(x0, x0, acc0);
            i += 8;
        }

        let mut sum = hsum_ps(_mm256_add_ps(acc0, acc1));
        while i < n {
            let v = *px.add(i);
            sum += v * v;
            i += 1;
        }
        sum
    }
}

/// Computes `max(|x[i]|)` using AVX2.
///
/// # Safety
/// Caller must ensure AVX2 is supported by the CPU.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn max_abs(x: &[f32]) -> f32 {
    let n = x.len();
    let px = x.as_ptr();
    unsafe {
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF_u32 as i32));

        let mut vmax0 = _mm256_setzero_ps();
        let mut vmax1 = _mm256_setzero_ps();
        let mut i = 0_usize;

        // SAFETY: Loop bounds guarantee `i + 16 <= n`.
        while i + 16 <= n {
            let x0 = _mm256_and_ps(_mm256_loadu_ps(px.add(i)), abs_mask);
            let x1 = _mm256_and_ps(_mm256_loadu_ps(px.add(i + 8)), abs_mask);
            vmax0 = _mm256_max_ps(vmax0, x0);
            vmax1 = _mm256_max_ps(vmax1, x1);
            i += 16;
        }

        // SAFETY: Loop bounds guarantee `i + 8 <= n`.
        while i + 8 <= n {
            let x0 = _mm256_and_ps(_mm256_loadu_ps(px.add(i)), abs_mask);
            vmax0 = _mm256_max_ps(vmax0, x0);
            i += 8;
        }

        let mut peak = hmax_ps(_mm256_max_ps(vmax0, vmax1));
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

/// Scales `dst` in place: `dst[i] *= gain` using AVX2.
///
/// # Safety
/// Caller must ensure AVX2 is supported by the CPU.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn scale(dst: &mut [f32], gain: f32) {
    let n = dst.len();
    let pd = dst.as_mut_ptr();
    unsafe {
        let g = _mm256_set1_ps(gain);
        let mut i = 0_usize;

        // SAFETY: Loop bounds guarantee `i + 8 <= n`.
        while i + 8 <= n {
            let v = _mm256_loadu_ps(pd.add(i));
            _mm256_storeu_ps(pd.add(i), _mm256_mul_ps(v, g));
            i += 8;
        }

        while i < n {
            *pd.add(i) *= gain;
            i += 1;
        }
    }
}

/// Accumulates `src` into `dst`: `dst[i] += src[i]` using AVX2.
///
/// # Safety
/// Caller must ensure AVX2 is supported by the CPU.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn add_into(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    let pd = dst.as_mut_ptr();
    let ps = src.as_ptr();
    let mut i = 0_usize;

    unsafe {
        // SAFETY: Loop bounds guarantee `i + 8 <= n <= min(dst.len(), src.len())`.
        while i + 8 <= n {
            let vd = _mm256_loadu_ps(pd.add(i));
            let vs = _mm256_loadu_ps(ps.add(i));
            _mm256_storeu_ps(pd.add(i), _mm256_add_ps(vd, vs));
            i += 8;
        }

        while i < n {
            *pd.add(i) += *ps.add(i);
            i += 1;
        }
    }
}

/// Multiplies `dst` by `src` in place: `dst[i] *= src[i]` using AVX2.
///
/// # Safety
/// Caller must ensure AVX2 is supported by the CPU.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn mul_into(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    let pd = dst.as_mut_ptr();
    let ps = src.as_ptr();
    let mut i = 0_usize;

    unsafe {
        // SAFETY: Loop bounds guarantee `i + 8 <= n <= min(dst.len(), src.len())`.
        while i + 8 <= n {
            let vd = _mm256_loadu_ps(pd.add(i));
            let vs = _mm256_loadu_ps(ps.add(i));
            _mm256_storeu_ps(pd.add(i), _mm256_mul_ps(vd, vs));
            i += 8;
        }

        while i < n {
            *pd.add(i) *= *ps.add(i);
            i += 1;
        }
    }
}

/// Fused multiply-add into `dst`: `dst[i] += src[i] * scale` using AVX2 + FMA.
///
/// # Safety
/// Caller must ensure AVX2 and FMA are supported by the CPU.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn mul_add(dst: &mut [f32], src: &[f32], scale: f32) {
    let n = dst.len().min(src.len());
    let pd = dst.as_mut_ptr();
    let ps = src.as_ptr();
    unsafe {
        let sv = _mm256_set1_ps(scale);
        let mut i = 0_usize;

        // SAFETY: Loop bounds guarantee `i + 8 <= n <= min(dst.len(), src.len())`.
        while i + 8 <= n {
            let vd = _mm256_loadu_ps(pd.add(i));
            let vs = _mm256_loadu_ps(ps.add(i));
            _mm256_storeu_ps(pd.add(i), _mm256_fmadd_ps(vs, sv, vd));
            i += 8;
        }

        while i < n {
            *pd.add(i) += *ps.add(i) * scale;
            i += 1;
        }
    }
}

/// Subtracts `b` from `a` into `dst`: `dst[i] = a[i] - b[i]` using AVX2.
///
/// # Safety
/// Caller must ensure AVX2 is supported by the CPU.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn sub_slices(dst: &mut [f32], a: &[f32], b: &[f32]) {
    let n = dst.len().min(a.len()).min(b.len());
    let pd = dst.as_mut_ptr();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0_usize;

    unsafe {
        // SAFETY: Loop bounds guarantee `i + 8 <= n` across all three slices.
        while i + 8 <= n {
            let va = _mm256_loadu_ps(pa.add(i));
            let vb = _mm256_loadu_ps(pb.add(i));
            _mm256_storeu_ps(pd.add(i), _mm256_sub_ps(va, vb));
            i += 8;
        }

        while i < n {
            *pd.add(i) = *pa.add(i) - *pb.add(i);
            i += 1;
        }
    }
}

/// Accumulates complex magnitude squared: `dst[i] += re[i]^2 + im[i]^2` using AVX2 + FMA.
///
/// # Safety
/// Caller must ensure AVX2 and FMA are supported by the CPU.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn complex_mag_sq_acc(dst: &mut [f32], re: &[f32], im: &[f32]) {
    let n = dst.len().min(re.len()).min(im.len());
    let pd = dst.as_mut_ptr();
    let pr = re.as_ptr();
    let pm = im.as_ptr();
    let mut i = 0_usize;

    unsafe {
        // SAFETY: Loop bounds guarantee `i + 8 <= n` across all three slices.
        while i + 8 <= n {
            let vd = _mm256_loadu_ps(pd.add(i));
            let vr = _mm256_loadu_ps(pr.add(i));
            let vm = _mm256_loadu_ps(pm.add(i));
            let tmp = _mm256_fmadd_ps(vr, vr, vd);
            _mm256_storeu_ps(pd.add(i), _mm256_fmadd_ps(vm, vm, tmp));
            i += 8;
        }

        while i < n {
            let r = *pr.add(i);
            let m = *pm.add(i);
            *pd.add(i) += r * r + m * m;
            i += 1;
        }
    }
}

/// Complex multiply-accumulate: `acc += a * b` using AVX2 + FMA.
///
/// # Safety
/// Caller must ensure AVX2 and FMA are supported by the CPU.
#[target_feature(enable = "avx2", enable = "fma")]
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
        // SAFETY: Loop bounds guarantee `i + 8 <= n` across all six slices.
        while i + 8 <= n {
            let ar = _mm256_loadu_ps(p_a_re.add(i));
            let ai = _mm256_loadu_ps(p_a_im.add(i));
            let br = _mm256_loadu_ps(p_b_re.add(i));
            let bi = _mm256_loadu_ps(p_b_im.add(i));

            let acc_r = _mm256_loadu_ps(p_acc_re.add(i));
            let acc_i = _mm256_loadu_ps(p_acc_im.add(i));

            let r_tmp = _mm256_fmadd_ps(ar, br, acc_r);
            let r_out = _mm256_fnmadd_ps(ai, bi, r_tmp);

            let i_tmp = _mm256_fmadd_ps(ar, bi, acc_i);
            let i_out = _mm256_fmadd_ps(ai, br, i_tmp);

            _mm256_storeu_ps(p_acc_re.add(i), r_out);
            _mm256_storeu_ps(p_acc_im.add(i), i_out);
            i += 8;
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
/// `acc += mu * scale_inv * conj(a) * b` using AVX2 + FMA.
///
/// # Safety
/// Caller must ensure AVX2 and FMA are supported by the CPU.
#[target_feature(enable = "avx2", enable = "fma")]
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
        let mu_v = _mm256_set1_ps(mu);

        let mut i = 0_usize;

        // SAFETY: Loop bounds guarantee `i + 8 <= n` across all seven slices.
        while i + 8 <= n {
            let ar = _mm256_loadu_ps(p_a_re.add(i));
            let ai = _mm256_loadu_ps(p_a_im.add(i));
            let br = _mm256_loadu_ps(p_b_re.add(i));
            let bi = _mm256_loadu_ps(p_b_im.add(i));
            let s = _mm256_loadu_ps(p_scale.add(i));

            let step = _mm256_mul_ps(mu_v, s);
            let re_prod = _mm256_fmadd_ps(ar, br, _mm256_mul_ps(ai, bi));
            let im_prod = _mm256_fmsub_ps(ar, bi, _mm256_mul_ps(ai, br));

            let acc_r = _mm256_loadu_ps(p_acc_re.add(i));
            let acc_i = _mm256_loadu_ps(p_acc_im.add(i));

            _mm256_storeu_ps(p_acc_re.add(i), _mm256_fmadd_ps(step, re_prod, acc_r));
            _mm256_storeu_ps(p_acc_im.add(i), _mm256_fmadd_ps(step, im_prod, acc_i));
            i += 8;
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

/// Quantized INT8 matrix-vector multiply with per-row dequantization scale using AVX2 + FMA.
///
/// # Safety
/// Caller must ensure AVX2 and FMA are supported by the CPU.
#[target_feature(enable = "avx2", enable = "fma")]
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
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut c = 0_usize;

            // SAFETY: `r < rows` and `c + 16 <= cols` ensure both `row_ptr` and `px` are in bounds.
            while c + 16 <= cols {
                let w16 = _mm_loadu_si128(row_ptr.add(c) as *const __m128i);
                let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w16));
                let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(w16)));
                let x0 = _mm256_loadu_ps(px.add(c));
                let x1 = _mm256_loadu_ps(px.add(c + 8));
                acc0 = _mm256_fmadd_ps(w0, x0, acc0);
                acc1 = _mm256_fmadd_ps(w1, x1, acc1);
                c += 16;
            }

            // SAFETY: `c + 8 <= cols` guarantees 8 bytes in `row_ptr` and 8 `f32` in `px`.
            while c + 8 <= cols {
                let w8 = _mm_loadl_epi64(row_ptr.add(c) as *const __m128i);
                let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w8));
                let x0 = _mm256_loadu_ps(px.add(c));
                acc0 = _mm256_fmadd_ps(w0, x0, acc0);
                c += 8;
            }

            let mut sum = hsum_ps(_mm256_add_ps(acc0, acc1));
            while c < cols {
                sum += (*row_ptr.add(c) as f32) * *px.add(c);
                c += 1;
            }
            *output.get_unchecked_mut(r) = *row_scales.get_unchecked(r) * sum;
        }
    }
}
