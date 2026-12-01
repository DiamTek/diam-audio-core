#![allow(unsafe_code)]

pub mod scalar;

#[cfg(target_arch = "x86_64")]
pub mod avx2;

#[cfg(target_arch = "aarch64")]
pub mod neon;

#[cfg(target_arch = "x86_64")]
use core::sync::atomic::{AtomicU8, Ordering};

/// Runtime-detected SIMD instruction set architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdIsa {
    Scalar,
    Avx2,
    Neon,
}

#[cfg(target_arch = "x86_64")]
static CACHED_ISA: AtomicU8 = AtomicU8::new(0);

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(unused_unsafe)]
fn detect_x86_64_isa() -> SimdIsa {
    use core::arch::x86_64::{__cpuid, __cpuid_count};

    // SAFETY: CPUID leaf 0 is universally supported on x86_64.
    let leaf0 = unsafe { __cpuid(0) };
    if leaf0.eax < 7 {
        return SimdIsa::Scalar;
    }

    // SAFETY: Leaf 1 <= leaf0.eax is valid on x86_64.
    let leaf1 = unsafe { __cpuid(1) };
    const FMA_BIT: u32 = 1 << 12;
    const OSXSAVE_BIT: u32 = 1 << 27;
    const AVX_BIT: u32 = 1 << 28;
    let required_ecx = FMA_BIT | OSXSAVE_BIT | AVX_BIT;
    if (leaf1.ecx & required_ecx) != required_ecx {
        return SimdIsa::Scalar;
    }

    // Verify OS has enabled XMM (bit 1) and YMM (bit 2) state saving via XCR0.
    // SAFETY: OSXSAVE_BIT is verified set above, so `xgetbv` with ECX=0 will not #UD.
    let xcr0: u64 = unsafe {
        let eax: u32;
        let edx: u32;
        core::arch::asm!(
            "xgetbv",
            in("ecx") 0_u32,
            out("eax") eax,
            out("edx") edx,
            options(nomem, nostack, preserves_flags),
        );
        ((edx as u64) << 32) | (eax as u64)
    };
    if (xcr0 & 0x6) != 0x6 {
        return SimdIsa::Scalar;
    }

    // SAFETY: Leaf 7 <= leaf0.eax is verified above.
    let leaf7 = unsafe { __cpuid_count(7, 0) };
    const AVX2_BIT: u32 = 1 << 5;
    if (leaf7.ebx & AVX2_BIT) != 0 {
        SimdIsa::Avx2
    } else {
        SimdIsa::Scalar
    }
}

/// Returns the active SIMD ISA for the current CPU and OS context.
#[inline]
pub fn active_isa() -> SimdIsa {
    #[cfg(target_arch = "x86_64")]
    {
        if cfg!(all(target_feature = "avx2", target_feature = "fma")) {
            return SimdIsa::Avx2;
        }
        match CACHED_ISA.load(Ordering::Relaxed) {
            1 => return SimdIsa::Scalar,
            2 => return SimdIsa::Avx2,
            _ => {}
        }
        let isa = detect_x86_64_isa();
        let code = match isa {
            SimdIsa::Scalar => 1,
            SimdIsa::Avx2 => 2,
            SimdIsa::Neon => 3,
        };
        CACHED_ISA.store(code, Ordering::Relaxed);
        isa
    }

    #[cfg(target_arch = "aarch64")]
    {
        SimdIsa::Neon
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        SimdIsa::Scalar
    }
}

/// Returns the `STATUS_SIMD_*` diagnostic bitflag corresponding to [`active_isa`].
#[inline]
pub fn diag_flag() -> u32 {
    match active_isa() {
        SimdIsa::Avx2 => crate::STATUS_SIMD_AVX2,
        SimdIsa::Neon => crate::STATUS_SIMD_NEON,
        SimdIsa::Scalar => 0,
    }
}

/// Computes the dot product `sum(a[i] * b[i])`.
#[inline]
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if active_isa() == SimdIsa::Avx2 {
        // SAFETY: `active_isa()` verified AVX2, FMA, and OS YMM state support.
        return unsafe { avx2::dot_product(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    if active_isa() == SimdIsa::Neon {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::dot_product(a, b) };
    }
    scalar::dot_product(a, b)
}

/// Computes a 64-tap FIR convolution `sum(history[i] * coeffs[i])`.
#[inline]
pub fn fir_convolve_64(history: &[f32; 64], coeffs: &[f32; 64]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if active_isa() == SimdIsa::Avx2 {
        // SAFETY: `active_isa()` verified AVX2, FMA, and OS YMM state support.
        return unsafe { avx2::fir_convolve_64(history, coeffs) };
    }
    #[cfg(target_arch = "aarch64")]
    if active_isa() == SimdIsa::Neon {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::fir_convolve_64(history, coeffs) };
    }
    scalar::fir_convolve_64(history, coeffs)
}

/// Computes the sum of squares `sum(x[i] * x[i])`.
#[inline]
pub fn sum_sq(x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if active_isa() == SimdIsa::Avx2 {
        // SAFETY: `active_isa()` verified AVX2, FMA, and OS YMM state support.
        return unsafe { avx2::sum_sq(x) };
    }
    #[cfg(target_arch = "aarch64")]
    if active_isa() == SimdIsa::Neon {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::sum_sq(x) };
    }
    scalar::sum_sq(x)
}

/// Computes the maximum absolute value `max(|x[i]|)`.
#[inline]
pub fn max_abs(x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if active_isa() == SimdIsa::Avx2 {
        // SAFETY: `active_isa()` verified AVX2, FMA, and OS YMM state support.
        return unsafe { avx2::max_abs(x) };
    }
    #[cfg(target_arch = "aarch64")]
    if active_isa() == SimdIsa::Neon {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { neon::max_abs(x) };
    }
    scalar::max_abs(x)
}

/// Scales `dst` in place: `dst[i] *= gain`.
#[inline]
pub fn scale(dst: &mut [f32], gain: f32) {
    #[cfg(target_arch = "x86_64")]
    if active_isa() == SimdIsa::Avx2 {
        // SAFETY: `active_isa()` verified AVX2, FMA, and OS YMM state support.
        unsafe { avx2::scale(dst, gain) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if active_isa() == SimdIsa::Neon {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::scale(dst, gain) };
        return;
    }
    scalar::scale(dst, gain);
}

/// Accumulates `src` into `dst`: `dst[i] += src[i]`.
#[inline]
pub fn add_into(dst: &mut [f32], src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if active_isa() == SimdIsa::Avx2 {
        // SAFETY: `active_isa()` verified AVX2, FMA, and OS YMM state support.
        unsafe { avx2::add_into(dst, src) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if active_isa() == SimdIsa::Neon {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::add_into(dst, src) };
        return;
    }
    scalar::add_into(dst, src);
}

/// Multiplies `dst` by `src` in place: `dst[i] *= src[i]`.
#[inline]
pub fn mul_into(dst: &mut [f32], src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if active_isa() == SimdIsa::Avx2 {
        // SAFETY: `active_isa()` verified AVX2, FMA, and OS YMM state support.
        unsafe { avx2::mul_into(dst, src) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if active_isa() == SimdIsa::Neon {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::mul_into(dst, src) };
        return;
    }
    scalar::mul_into(dst, src);
}

/// Fused multiply-add into `dst`: `dst[i] += src[i] * scale`.
#[inline]
pub fn mul_add(dst: &mut [f32], src: &[f32], scale: f32) {
    #[cfg(target_arch = "x86_64")]
    if active_isa() == SimdIsa::Avx2 {
        // SAFETY: `active_isa()` verified AVX2, FMA, and OS YMM state support.
        unsafe { avx2::mul_add(dst, src, scale) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if active_isa() == SimdIsa::Neon {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::mul_add(dst, src, scale) };
        return;
    }
    scalar::mul_add(dst, src, scale);
}

/// Subtracts `b` from `a` into `dst`: `dst[i] = a[i] - b[i]`.
#[inline]
pub fn sub_slices(dst: &mut [f32], a: &[f32], b: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if active_isa() == SimdIsa::Avx2 {
        // SAFETY: `active_isa()` verified AVX2, FMA, and OS YMM state support.
        unsafe { avx2::sub_slices(dst, a, b) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if active_isa() == SimdIsa::Neon {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::sub_slices(dst, a, b) };
        return;
    }
    scalar::sub_slices(dst, a, b);
}

/// Accumulates complex magnitude squared: `dst[i] += re[i]^2 + im[i]^2`.
#[inline]
pub fn complex_mag_sq_acc(dst: &mut [f32], re: &[f32], im: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if active_isa() == SimdIsa::Avx2 {
        // SAFETY: `active_isa()` verified AVX2, FMA, and OS YMM state support.
        unsafe { avx2::complex_mag_sq_acc(dst, re, im) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if active_isa() == SimdIsa::Neon {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::complex_mag_sq_acc(dst, re, im) };
        return;
    }
    scalar::complex_mag_sq_acc(dst, re, im);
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
    #[cfg(target_arch = "x86_64")]
    if active_isa() == SimdIsa::Avx2 {
        // SAFETY: `active_isa()` verified AVX2, FMA, and OS YMM state support.
        unsafe { avx2::complex_mac(acc_re, acc_im, a_re, a_im, b_re, b_im) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if active_isa() == SimdIsa::Neon {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::complex_mac(acc_re, acc_im, a_re, a_im, b_re, b_im) };
        return;
    }
    scalar::complex_mac(acc_re, acc_im, a_re, a_im, b_re, b_im);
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
    #[cfg(target_arch = "x86_64")]
    if active_isa() == SimdIsa::Avx2 {
        // SAFETY: `active_isa()` verified AVX2, FMA, and OS YMM state support.
        unsafe {
            avx2::complex_conj_mac_scale(acc_re, acc_im, a_re, a_im, b_re, b_im, scale_inv, mu);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if active_isa() == SimdIsa::Neon {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            neon::complex_conj_mac_scale(acc_re, acc_im, a_re, a_im, b_re, b_im, scale_inv, mu);
        }
        return;
    }
    scalar::complex_conj_mac_scale(acc_re, acc_im, a_re, a_im, b_re, b_im, scale_inv, mu);
}

/// Quantized INT8 matrix-vector multiply with per-row dequantization scale:
/// `output[r] = row_scales[r] * sum_c (weights_i8[r * cols + c] as f32) * input[c]`.
#[inline]
pub fn matvec_i8_f32(weights_i8: &[i8], row_scales: &[f32], input: &[f32], output: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if active_isa() == SimdIsa::Avx2 {
        // SAFETY: `active_isa()` verified AVX2, FMA, and OS YMM state support.
        unsafe { avx2::matvec_i8_f32(weights_i8, row_scales, input, output) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if active_isa() == SimdIsa::Neon {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::matvec_i8_f32(weights_i8, row_scales, input, output) };
        return;
    }
    scalar::matvec_i8_f32(weights_i8, row_scales, input, output);
}

/// Enables hardware Flush-to-Zero (FTZ) and Denormals-Are-Zero (DAZ) on the
/// current thread and returns the previous control register state.
#[inline]
pub fn enter_ftz_daz() -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        // Bit 15 = FTZ (_MM_FLUSH_ZERO_ON = 0x8000)
        // Bit 6  = DAZ (_MM_DENORMALS_ZERO_ON = 0x0040)
        const FTZ_DAZ_MASK: u32 = 0x8040;
        let mut prev: u32 = 0;
        // SAFETY: SSE2 `stmxcsr`/`ldmxcsr` is always available on x86_64 and
        // operates strictly on the current thread's MXCSR register.
        unsafe {
            core::arch::asm!(
                "stmxcsr [{prev}]",
                prev = in(reg) &mut prev,
                options(nostack, preserves_flags)
            );
            let next = prev | FTZ_DAZ_MASK;
            core::arch::asm!(
                "ldmxcsr [{next}]",
                next = in(reg) &next,
                options(nostack, preserves_flags)
            );
        }
        prev
    }

    #[cfg(target_arch = "aarch64")]
    {
        let prev: u64;
        // SAFETY: Reading and setting FPCR bit 24 (FZ) is unprivileged and
        // strictly thread-local on AArch64.
        unsafe {
            core::arch::asm!(
                "mrs {}, fpcr",
                out(reg) prev,
                options(nomem, nostack, preserves_flags)
            );
            let next = prev | (1_u64 << 24);
            core::arch::asm!(
                "msr fpcr, {}",
                in(reg) next,
                options(nomem, nostack, preserves_flags)
            );
        }
        prev as u32
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        0
    }
}

/// Restores the hardware floating-point control register state returned by
/// [`enter_ftz_daz`].
#[inline]
pub fn exit_ftz_daz(prev: u32) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: Restores the MXCSR register saved by `enter_ftz_daz` on the
        // same thread.
        unsafe {
            core::arch::asm!(
                "ldmxcsr [{prev}]",
                prev = in(reg) &prev,
                options(nostack, preserves_flags)
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: Restores FPCR bit 24 (FZ) from the saved state on the same
        // thread without perturbing unrelated upper FPCR bits.
        unsafe {
            let cur: u64;
            core::arch::asm!(
                "mrs {}, fpcr",
                out(reg) cur,
                options(nomem, nostack, preserves_flags)
            );
            let restored = (cur & !(1_u64 << 24)) | ((prev as u64) & (1_u64 << 24));
            core::arch::asm!(
                "msr fpcr, {}",
                in(reg) restored,
                options(nomem, nostack, preserves_flags)
            );
        }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = prev;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    const TEST_LENGTHS: [usize; 7] = [0, 1, 7, 15, 64, 480, 513];
    const MAX_DELTA: f32 = 1.0e-5;

    fn deterministic_f32(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9);
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let signed = (s as i32) as f32 / (i32::MAX as f32);
                signed * 0.5
            })
            .collect()
    }

    fn deterministic_pos_f32(len: usize, seed: u32) -> Vec<f32> {
        deterministic_f32(len, seed)
            .into_iter()
            .map(|v| v.abs() + 0.05)
            .collect()
    }

    fn deterministic_i8(len: usize, seed: u32) -> Vec<i8> {
        let mut s = seed.wrapping_add(0x85EB_CA6B);
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 24) as i8
            })
            .collect()
    }

    fn assert_slice_close(actual: &[f32], expected: &[f32], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            let delta = (a - e).abs();
            assert!(
                delta < MAX_DELTA,
                "{label}[{i}]: actual={a}, expected={e}, delta={delta} >= {MAX_DELTA}"
            );
        }
    }

    #[test]
    fn isa_detection_and_diag_flag_consistent() {
        let isa = active_isa();
        let flag = diag_flag();
        match isa {
            SimdIsa::Avx2 => assert_eq!(flag, crate::STATUS_SIMD_AVX2),
            SimdIsa::Neon => assert_eq!(flag, crate::STATUS_SIMD_NEON),
            SimdIsa::Scalar => assert_eq!(flag, 0),
        }
    }

    #[test]
    fn dot_product_matches_scalar_across_lengths_and_unaligned_offsets() {
        for &len in &TEST_LENGTHS {
            let a_backing = deterministic_f32(len + 3, 10 + len as u32);
            let b_backing = deterministic_f32(len + 5, 20 + len as u32);
            let a = &a_backing[1..1 + len];
            let b = &b_backing[3..3 + len];

            let expected = scalar::dot_product(a, b);
            let actual = dot_product(a, b);
            let delta = (actual - expected).abs();
            assert!(
                delta < MAX_DELTA,
                "dot_product len={len}: actual={actual}, expected={expected}, delta={delta}"
            );
        }
    }

    #[test]
    fn fir_convolve_64_matches_scalar() {
        let h_vec = deterministic_f32(64, 101);
        let c_vec = deterministic_f32(64, 202);
        let mut h = [0.0_f32; 64];
        let mut c = [0.0_f32; 64];
        h.copy_from_slice(&h_vec);
        c.copy_from_slice(&c_vec);

        let expected = scalar::fir_convolve_64(&h, &c);
        let actual = fir_convolve_64(&h, &c);
        let delta = (actual - expected).abs();
        assert!(
            delta < MAX_DELTA,
            "fir_convolve_64: actual={actual}, expected={expected}, delta={delta}"
        );
    }

    #[test]
    fn sum_sq_and_max_abs_match_scalar() {
        for &len in &TEST_LENGTHS {
            let x_backing = deterministic_f32(len + 3, 300 + len as u32);
            let x = &x_backing[1..1 + len];

            let exp_sq = scalar::sum_sq(x);
            let act_sq = sum_sq(x);
            assert!(
                (act_sq - exp_sq).abs() < MAX_DELTA,
                "sum_sq len={len}: actual={act_sq}, expected={exp_sq}"
            );

            let exp_max = scalar::max_abs(x);
            let act_max = max_abs(x);
            assert!(
                (act_max - exp_max).abs() < MAX_DELTA,
                "max_abs len={len}: actual={act_max}, expected={exp_max}"
            );
        }
    }

    #[test]
    fn vector_elementwise_ops_match_scalar() {
        for &len in &TEST_LENGTHS {
            let init = deterministic_f32(len + 3, 400 + len as u32);
            let src_backing = deterministic_f32(len + 5, 500 + len as u32);
            let src = &src_backing[2..2 + len];

            // scale
            let mut dst_simd = init[1..1 + len].to_vec();
            let mut dst_ref = dst_simd.clone();
            scale(&mut dst_simd, -0.731);
            scalar::scale(&mut dst_ref, -0.731);
            assert_slice_close(&dst_simd, &dst_ref, "scale");

            // add_into
            let mut dst_simd = init[1..1 + len].to_vec();
            let mut dst_ref = dst_simd.clone();
            add_into(&mut dst_simd, src);
            scalar::add_into(&mut dst_ref, src);
            assert_slice_close(&dst_simd, &dst_ref, "add_into");

            // mul_into
            let mut dst_simd = init[1..1 + len].to_vec();
            let mut dst_ref = dst_simd.clone();
            mul_into(&mut dst_simd, src);
            scalar::mul_into(&mut dst_ref, src);
            assert_slice_close(&dst_simd, &dst_ref, "mul_into");

            // mul_add
            let mut dst_simd = init[1..1 + len].to_vec();
            let mut dst_ref = dst_simd.clone();
            mul_add(&mut dst_simd, src, 0.425);
            scalar::mul_add(&mut dst_ref, src, 0.425);
            assert_slice_close(&dst_simd, &dst_ref, "mul_add");

            // sub_slices
            let mut dst_simd = vec![0.0_f32; len];
            let mut dst_ref = vec![0.0_f32; len];
            sub_slices(&mut dst_simd, &init[1..1 + len], src);
            scalar::sub_slices(&mut dst_ref, &init[1..1 + len], src);
            assert_slice_close(&dst_simd, &dst_ref, "sub_slices");

            // complex_mag_sq_acc
            let mut dst_simd = init[1..1 + len].to_vec();
            let mut dst_ref = dst_simd.clone();
            let im_backing = deterministic_f32(len + 7, 550 + len as u32);
            let im = &im_backing[3..3 + len];
            complex_mag_sq_acc(&mut dst_simd, src, im);
            scalar::complex_mag_sq_acc(&mut dst_ref, src, im);
            assert_slice_close(&dst_simd, &dst_ref, "complex_mag_sq_acc");
        }
    }

    #[test]
    fn complex_mac_and_conj_mac_scale_match_scalar() {
        for &len in &TEST_LENGTHS {
            let acc_re_init = deterministic_f32(len + 3, 600 + len as u32);
            let acc_im_init = deterministic_f32(len + 3, 650 + len as u32);
            let a_re = deterministic_f32(len + 5, 700 + len as u32);
            let a_im = deterministic_f32(len + 5, 750 + len as u32);
            let b_re = deterministic_f32(len + 7, 800 + len as u32);
            let b_im = deterministic_f32(len + 7, 850 + len as u32);
            let scale_inv = deterministic_pos_f32(len + 3, 900 + len as u32);

            let mut s_acc_re = acc_re_init[1..1 + len].to_vec();
            let mut s_acc_im = acc_im_init[1..1 + len].to_vec();
            let mut r_acc_re = s_acc_re.clone();
            let mut r_acc_im = s_acc_im.clone();

            complex_mac(
                &mut s_acc_re,
                &mut s_acc_im,
                &a_re[2..2 + len],
                &a_im[2..2 + len],
                &b_re[3..3 + len],
                &b_im[3..3 + len],
            );
            scalar::complex_mac(
                &mut r_acc_re,
                &mut r_acc_im,
                &a_re[2..2 + len],
                &a_im[2..2 + len],
                &b_re[3..3 + len],
                &b_im[3..3 + len],
            );
            assert_slice_close(&s_acc_re, &r_acc_re, "complex_mac_re");
            assert_slice_close(&s_acc_im, &r_acc_im, "complex_mac_im");

            let mut s_acc_re = acc_re_init[1..1 + len].to_vec();
            let mut s_acc_im = acc_im_init[1..1 + len].to_vec();
            let mut r_acc_re = s_acc_re.clone();
            let mut r_acc_im = s_acc_im.clone();

            complex_conj_mac_scale(
                &mut s_acc_re,
                &mut s_acc_im,
                &a_re[2..2 + len],
                &a_im[2..2 + len],
                &b_re[3..3 + len],
                &b_im[3..3 + len],
                &scale_inv[1..1 + len],
                0.25,
            );
            scalar::complex_conj_mac_scale(
                &mut r_acc_re,
                &mut r_acc_im,
                &a_re[2..2 + len],
                &a_im[2..2 + len],
                &b_re[3..3 + len],
                &b_im[3..3 + len],
                &scale_inv[1..1 + len],
                0.25,
            );
            assert_slice_close(&s_acc_re, &r_acc_re, "complex_conj_mac_scale_re");
            assert_slice_close(&s_acc_im, &r_acc_im, "complex_conj_mac_scale_im");
        }
    }

    #[test]
    fn matvec_i8_f32_matches_scalar_across_shapes() {
        let rows = 13_usize;
        for &cols in &TEST_LENGTHS {
            let weights = deterministic_i8(rows * cols + 5, 1000 + cols as u32);
            let scales = deterministic_pos_f32(rows, 1100 + cols as u32);
            let input_backing = deterministic_f32(cols + 3, 1200 + cols as u32);
            // Scale input down slightly so INT8 sum over 513 elements stays well within f32 precision.
            let input: Vec<f32> = input_backing[1..1 + cols]
                .iter()
                .map(|&v| v * 0.01)
                .collect();
            let scales_small: Vec<f32> = scales.iter().map(|&s| s * 0.01).collect();

            let mut out_simd = vec![0.0_f32; rows];
            let mut out_ref = vec![0.0_f32; rows];

            matvec_i8_f32(
                &weights[3..3 + rows * cols],
                &scales_small,
                &input,
                &mut out_simd,
            );
            scalar::matvec_i8_f32(
                &weights[3..3 + rows * cols],
                &scales_small,
                &input,
                &mut out_ref,
            );
            assert_slice_close(&out_simd, &out_ref, "matvec_i8_f32");
        }
    }
}
