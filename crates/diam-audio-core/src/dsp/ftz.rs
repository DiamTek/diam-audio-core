use core::marker::PhantomData;

/// Anti-denormal DC offset injected where software protection is desired in
/// addition to hardware FTZ/DAZ.
pub const ANTI_DENORMAL_OFFSET: f32 = 1.0e-24_f32;

/// RAII guard that enables CPU Flush-to-Zero (FTZ) and Denormals-Are-Zero (DAZ)
/// on entry and restores the previous control register state on drop.
///
/// `!Send` and `!Sync` because MXCSR / FPCR are thread-local hardware registers.
#[must_use = "FtzGuard restores FTZ/DAZ immediately if dropped"]
pub struct FtzGuard {
    prev_state: u32,
    _not_send_sync: PhantomData<*mut ()>,
}

impl FtzGuard {
    /// Enables hardware FTZ and DAZ for the current thread until the returned
    /// guard is dropped.
    #[inline]
    pub fn enter() -> Self {
        Self {
            prev_state: crate::simd::enter_ftz_daz(),
            _not_send_sync: PhantomData,
        }
    }

    /// Returns the saved control register value prior to entering this guard.
    #[inline]
    pub const fn previous_state(&self) -> u32 {
        self.prev_state
    }
}

impl Drop for FtzGuard {
    #[inline]
    fn drop(&mut self) {
        crate::simd::exit_ftz_daz(self.prev_state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::hint::black_box;

    #[test]
    fn anti_denormal_constant_matches_spec() {
        assert_eq!(ANTI_DENORMAL_OFFSET, 1.0e-24_f32);
        assert!(ANTI_DENORMAL_OFFSET.is_normal());
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(never)]
    fn runtime_mul(a: f32, b: f32) -> f32 {
        black_box(black_box(a) * black_box(b))
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(never)]
    fn runtime_add(a: f32, b: f32) -> f32 {
        black_box(black_box(a) + black_box(b))
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn ftz_guard_flushes_subnormals_and_restores_on_drop() {
        let normal_small = 1.0e-30_f32;
        let scale = 1.0e-12_f32;
        let subnormal_input = 1.0e-40_f32;
        let one = 1.0_f32;
        let zero = 0.0_f32;

        // Baseline: subnormal arithmetic outside FTZ guard produces non-zero subnormal
        let baseline_mul = runtime_mul(normal_small, scale);
        assert!(
            baseline_mul != 0.0_f32 && baseline_mul.is_subnormal(),
            "expected non-zero subnormal outside FtzGuard, got {baseline_mul:e}"
        );

        {
            let _guard = FtzGuard::enter();

            // FTZ: normal * normal -> underflows into subnormal range -> flushed to 0.0
            let ftz_mul = runtime_mul(normal_small, scale);
            assert_eq!(
                ftz_mul.to_bits(),
                0,
                "expected FTZ multiplication underflow to flush to +0.0, got {ftz_mul:e}"
            );

            // DAZ + FTZ: subnormal * 1.0 -> input treated as 0.0 -> 0.0
            let daz_mul = runtime_mul(subnormal_input, one);
            assert_eq!(
                daz_mul.to_bits(),
                0,
                "expected DAZ multiplication with subnormal input to flush to +0.0, got {daz_mul:e}"
            );

            // DAZ + FTZ: subnormal + 0.0 -> input treated as 0.0 -> 0.0
            let daz_add = runtime_add(subnormal_input, zero);
            assert_eq!(
                daz_add.to_bits(),
                0,
                "expected DAZ addition with subnormal input to flush to +0.0, got {daz_add:e}"
            );
        }

        // After Drop: hardware state is restored cleanly
        let after_mul = runtime_mul(normal_small, scale);
        assert!(
            after_mul != 0.0_f32 && after_mul.is_subnormal(),
            "expected subnormal behavior to be restored after FtzGuard drop, got {after_mul:e}"
        );

        let after_daz = runtime_mul(subnormal_input, one);
        assert_eq!(
            after_daz.to_bits(),
            subnormal_input.to_bits(),
            "expected subnormal input preservation after FtzGuard drop"
        );
    }

    #[test]
    fn nested_ftz_guards_restore_outer_state() {
        let normal_small = 1.0e-30_f32;
        let scale = 1.0e-12_f32;

        {
            let _outer = FtzGuard::enter();
            {
                let _inner = FtzGuard::enter();
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                assert_eq!(runtime_mul(normal_small, scale), 0.0_f32);
            }
            // Inner drop must NOT disable FTZ while outer guard is active
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            assert_eq!(runtime_mul(normal_small, scale), 0.0_f32);
        }

        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        assert!(runtime_mul(normal_small, scale) != 0.0_f32);
        let _ = (normal_small, scale);
    }
}
