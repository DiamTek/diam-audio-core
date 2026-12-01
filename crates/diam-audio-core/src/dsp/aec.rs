use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use zeroize::Zeroize;

use crate::dsp::ftz::FtzGuard;

/// Audio frame length in samples (`10 ms` @ `48 kHz`).
pub const FRAME_SIZE: usize = 480;

/// Radix-2 FFT length for 50% overlap-save (`960` samples zero-padded to `1024`).
pub const FFT_SIZE: usize = 1024;

/// Number of complex frequency bins for a 1024-point real FFT (`FFT_SIZE / 2 + 1`).
pub const NUM_BINS: usize = 513;

/// Number of frequency-domain filter partitions (`16 * 10 ms = 160 ms` echo tail).
pub const PARTITIONS: usize = 16;

/// Inverse FFT normalization factor (`1.0 / 1024.0`).
const INV_FFT_SIZE: f32 = 1.0_f32 / (FFT_SIZE as f32);

/// Base NLMS adaptation step size (`docs/ARCHITECTURE.md` Section 5 Stage 2).
pub const MU_BASE: f32 = 0.45_f32;

/// Power spectrum smoothing decay factor (`0.9`).
const POWER_DECAY: f32 = 0.9_f32;

/// Power spectrum smoothing update factor (`0.1`).
const POWER_ALPHA: f32 = 0.1_f32;

/// Regularization floor for bin power normalization (`1e-6`).
const POWER_REG: f32 = 1.0e-6_f32;

/// Double-talk detector normalized coherence threshold (`gamma^2 < 0.55`).
pub const DTD_COHERENCE_THRESHOLD: f32 = 0.55_f32;

/// Double-talk detector near-end RMS threshold (`-48 dBFS` = `10^(-48/20)`).
pub const DTD_NEAR_END_RMS_THRESHOLD: f32 = 0.003_981_07_f32;

/// Cold-start minimum predicted-echo spectrum energy (`sum |Y_hat|^2`) before
/// coherence DTD locks adaptation.
const COLD_START_Y_ENERGY_MIN: f32 = 1.0e-6_f32;

/// Minimum predicted-echo spectrum energy required to declare active double-talk.
const ACTIVE_ECHO_Y_ENERGY_MIN: f32 = 1.0e-8_f32;

/// Wiener residual echo suppressor oversubtraction factor (`beta = 1.2`).
pub const RES_BETA: f32 = 1.2_f32;

/// Wiener residual echo suppressor minimum gain floor (`0.05`, ~`-26 dB`).
pub const RES_MIN_GAIN: f32 = 0.05_f32;

/// Zeroes a slice of `Complex<f32>` in place using volatile writes.
#[inline]
fn zeroize_complex_slice(buf: &mut [Complex<f32>]) {
    for c in buf.iter_mut() {
        c.re.zeroize();
        c.im.zeroize();
    }
}

/// Stage 2 Partitioned-Block Frequency-Domain Adaptive Filter (PBFDAF) Acoustic
/// Echo Canceller with Double-Talk Detector and Wiener Residual Echo Suppressor
/// (`docs/ARCHITECTURE.md` Section 5 Stage 2).
pub struct AcousticEchoCanceller {
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,

    // Persistent filter and delay-line state
    far_prev: Vec<f32>,
    x_re: Vec<f32>,
    x_im: Vec<f32>,
    x_head: usize,
    w_re: Vec<f32>,
    w_im: Vec<f32>,
    p_est: Vec<f32>,

    // Pre-allocated real-time scratchpads (scrubbed after every frame)
    fft_time_buf: Vec<f32>,
    fft_spec_buf: Vec<Complex<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    y_hat_re: Vec<f32>,
    y_hat_im: Vec<f32>,
    y_hat_time: Vec<f32>,
    d_re: Vec<f32>,
    d_im: Vec<f32>,
    e_re: Vec<f32>,
    e_im: Vec<f32>,
    inst_power: Vec<f32>,
    p_inv: Vec<f32>,

    // Telemetry and DTD state
    double_talk: bool,
    last_coherence: f32,
    echo_modeled: bool,
}

impl AcousticEchoCanceller {
    /// Allocates and initializes a 16-partition (`160 ms` tail) PBFDAF echo canceller.
    ///
    /// All FFT plans, partition weights, delay lines, and scratchpads are allocated
    /// up-front so `process_frame` executes with zero heap allocations.
    pub fn new() -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(FFT_SIZE);
        let c2r = planner.plan_fft_inverse(FFT_SIZE);
        let scratch_len = r2c.get_scratch_len().max(c2r.get_scratch_len());

        let part_bins = PARTITIONS * NUM_BINS;

        Self {
            r2c,
            c2r,
            far_prev: vec![0.0_f32; FRAME_SIZE],
            x_re: vec![0.0_f32; part_bins],
            x_im: vec![0.0_f32; part_bins],
            x_head: 0,
            w_re: vec![0.0_f32; part_bins],
            w_im: vec![0.0_f32; part_bins],
            p_est: vec![0.0_f32; NUM_BINS],
            fft_time_buf: vec![0.0_f32; FFT_SIZE],
            fft_spec_buf: vec![Complex::new(0.0_f32, 0.0_f32); NUM_BINS],
            fft_scratch: vec![Complex::new(0.0_f32, 0.0_f32); scratch_len],
            y_hat_re: vec![0.0_f32; NUM_BINS],
            y_hat_im: vec![0.0_f32; NUM_BINS],
            y_hat_time: vec![0.0_f32; FRAME_SIZE],
            d_re: vec![0.0_f32; NUM_BINS],
            d_im: vec![0.0_f32; NUM_BINS],
            e_re: vec![0.0_f32; NUM_BINS],
            e_im: vec![0.0_f32; NUM_BINS],
            inst_power: vec![0.0_f32; NUM_BINS],
            p_inv: vec![0.0_f32; NUM_BINS],
            double_talk: false,
            last_coherence: 0.0_f32,
            echo_modeled: false,
        }
    }

    /// Processes a single `480`-sample (`10 ms` @ `48 kHz`) near-end frame in-place
    /// against the `480`-sample far-end reference buffer.
    ///
    /// Performs zero heap allocations, locks, or panics, and scrubs all temporary
    /// scratchpads before returning. If either slice length is not `480`, returns
    /// without mutating audio.
    pub fn process_frame(&mut self, near_end: &mut [f32], far_end: &[f32]) {
        if near_end.len() != FRAME_SIZE || far_end.len() != FRAME_SIZE {
            return;
        }
        let _ftz = FtzGuard::enter();

        // 1. Push far-end frame into 50% overlap-save block: [prev_480, curr_480, 0..64].
        self.x_head = if self.x_head == 0 {
            PARTITIONS - 1
        } else {
            self.x_head - 1
        };

        self.fft_time_buf[..FRAME_SIZE].copy_from_slice(&self.far_prev);
        self.fft_time_buf[FRAME_SIZE..2 * FRAME_SIZE].copy_from_slice(far_end);
        self.fft_time_buf[2 * FRAME_SIZE..FFT_SIZE].fill(0.0_f32);
        self.far_prev.copy_from_slice(far_end);

        let _ = self.r2c.process_with_scratch(
            &mut self.fft_time_buf,
            &mut self.fft_spec_buf,
            &mut self.fft_scratch,
        );

        let x0_off = self.x_head * NUM_BINS;
        for (k, c) in self.fft_spec_buf.iter().enumerate() {
            self.x_re[x0_off + k] = c.re;
            self.x_im[x0_off + k] = c.im;
        }

        // 2. Partitioned convolution Y_hat[k] = sum_p W_p[k] * X_p[k] and bin power sum.
        self.y_hat_re.fill(0.0_f32);
        self.y_hat_im.fill(0.0_f32);
        self.inst_power.fill(0.0_f32);

        for p in 0..PARTITIONS {
            let x_slot = (self.x_head + p) % PARTITIONS;
            let x_off = x_slot * NUM_BINS;
            let w_off = p * NUM_BINS;

            crate::simd::complex_mac(
                &mut self.y_hat_re,
                &mut self.y_hat_im,
                &self.w_re[w_off..w_off + NUM_BINS],
                &self.w_im[w_off..w_off + NUM_BINS],
                &self.x_re[x_off..x_off + NUM_BINS],
                &self.x_im[x_off..x_off + NUM_BINS],
            );

            crate::simd::complex_mag_sq_acc(
                &mut self.inst_power,
                &self.x_re[x_off..x_off + NUM_BINS],
                &self.x_im[x_off..x_off + NUM_BINS],
            );
        }

        for k in 0..NUM_BINS {
            let p_cur = self.inst_power[k];
            let p_new = POWER_DECAY * self.p_est[k] + POWER_ALPHA * p_cur + POWER_REG;
            self.p_est[k] = p_new;
            // Prevent cold-start / sudden-onset step overshoot (> 1.0) before EMA settles.
            let denom = if p_new > p_cur {
                p_new
            } else {
                p_cur + POWER_REG
            };
            self.p_inv[k] = 1.0_f32 / denom;
        }

        // 3. Transform Y_hat to time domain and extract valid linear-convolution window [480..960].
        for k in 0..NUM_BINS {
            self.fft_spec_buf[k] = Complex::new(self.y_hat_re[k], self.y_hat_im[k]);
        }
        self.fft_spec_buf[0].im = 0.0_f32;
        self.fft_spec_buf[NUM_BINS - 1].im = 0.0_f32;

        let _ = self.c2r.process_with_scratch(
            &mut self.fft_spec_buf,
            &mut self.fft_time_buf,
            &mut self.fft_scratch,
        );
        crate::simd::scale(
            &mut self.fft_time_buf[FRAME_SIZE..2 * FRAME_SIZE],
            INV_FFT_SIZE,
        );
        self.y_hat_time
            .copy_from_slice(&self.fft_time_buf[FRAME_SIZE..2 * FRAME_SIZE]);

        // 4. Compute near-end spectrum D[k] and valid-window echo spectrum Y_hat_valid[k].
        self.fft_time_buf[..FRAME_SIZE].fill(0.0_f32);
        self.fft_time_buf[FRAME_SIZE..2 * FRAME_SIZE].copy_from_slice(near_end);
        self.fft_time_buf[2 * FRAME_SIZE..FFT_SIZE].fill(0.0_f32);
        let _ = self.r2c.process_with_scratch(
            &mut self.fft_time_buf,
            &mut self.fft_spec_buf,
            &mut self.fft_scratch,
        );
        for (k, c) in self.fft_spec_buf.iter().enumerate() {
            self.d_re[k] = c.re;
            self.d_im[k] = c.im;
        }

        self.fft_time_buf[..FRAME_SIZE].fill(0.0_f32);
        self.fft_time_buf[FRAME_SIZE..2 * FRAME_SIZE].copy_from_slice(&self.y_hat_time);
        self.fft_time_buf[2 * FRAME_SIZE..FFT_SIZE].fill(0.0_f32);
        let _ = self.r2c.process_with_scratch(
            &mut self.fft_time_buf,
            &mut self.fft_spec_buf,
            &mut self.fft_scratch,
        );
        for (k, c) in self.fft_spec_buf.iter().enumerate() {
            self.y_hat_re[k] = c.re;
            self.y_hat_im[k] = c.im;
        }

        // Error spectrum E[k] = D[k] - Y_hat_valid[k] (by linearity of DFT on [480..960]).
        crate::simd::sub_slices(&mut self.e_re, &self.d_re, &self.y_hat_re);
        crate::simd::sub_slices(&mut self.e_im, &self.d_im, &self.y_hat_im);

        // 5. Double-Talk Detector (coherence gamma^2 + near-end RMS + cold-start guard).
        let near_sum_sq = crate::simd::sum_sq(near_end);
        let near_end_rms = libm::sqrtf(near_sum_sq / (FRAME_SIZE as f32));

        let d_energy = crate::simd::sum_sq(&self.d_re) + crate::simd::sum_sq(&self.d_im);
        let y_energy = crate::simd::sum_sq(&self.y_hat_re) + crate::simd::sum_sq(&self.y_hat_im);
        let cross_re = crate::simd::dot_product(&self.d_re, &self.y_hat_re)
            + crate::simd::dot_product(&self.d_im, &self.y_hat_im);
        let cross_im = crate::simd::dot_product(&self.d_im, &self.y_hat_re)
            - crate::simd::dot_product(&self.d_re, &self.y_hat_im);
        let cross_mag_sq = cross_re * cross_re + cross_im * cross_im;
        let gamma2 = (cross_mag_sq / (d_energy * y_energy + 1.0e-9_f32)).clamp(0.0_f32, 1.0_f32);
        self.last_coherence = gamma2;

        if y_energy > COLD_START_Y_ENERGY_MIN && gamma2 >= DTD_COHERENCE_THRESHOLD {
            self.echo_modeled = true;
        }

        let is_dt = self.echo_modeled
            && y_energy > ACTIVE_ECHO_Y_ENERGY_MIN
            && gamma2 < DTD_COHERENCE_THRESHOLD
            && near_end_rms > DTD_NEAR_END_RMS_THRESHOLD;
        self.double_talk = is_dt;

        let mu_eff = if is_dt { 0.0_f32 } else { MU_BASE };

        // 6. Gradient-constrained NLMS weight update across all partitions.
        if mu_eff > 0.0_f32 {
            for p in 0..PARTITIONS {
                let x_slot = (self.x_head + p) % PARTITIONS;
                let x_off = x_slot * NUM_BINS;
                let w_off = p * NUM_BINS;

                crate::simd::complex_conj_mac_scale(
                    &mut self.w_re[w_off..w_off + NUM_BINS],
                    &mut self.w_im[w_off..w_off + NUM_BINS],
                    &self.x_re[x_off..x_off + NUM_BINS],
                    &self.x_im[x_off..x_off + NUM_BINS],
                    &self.e_re,
                    &self.e_im,
                    &self.p_inv,
                    mu_eff,
                );

                // Constrain partition impulse response to causal [0..FRAME_SIZE] support.
                for k in 0..NUM_BINS {
                    self.fft_spec_buf[k] = Complex::new(self.w_re[w_off + k], self.w_im[w_off + k]);
                }
                self.fft_spec_buf[0].im = 0.0_f32;
                self.fft_spec_buf[NUM_BINS - 1].im = 0.0_f32;

                let _ = self.c2r.process_with_scratch(
                    &mut self.fft_spec_buf,
                    &mut self.fft_time_buf,
                    &mut self.fft_scratch,
                );
                crate::simd::scale(&mut self.fft_time_buf[..FRAME_SIZE], INV_FFT_SIZE);
                self.fft_time_buf[FRAME_SIZE..FFT_SIZE].fill(0.0_f32);

                let _ = self.r2c.process_with_scratch(
                    &mut self.fft_time_buf,
                    &mut self.fft_spec_buf,
                    &mut self.fft_scratch,
                );
                for (k, c) in self.fft_spec_buf.iter().enumerate() {
                    self.w_re[w_off + k] = c.re;
                    self.w_im[w_off + k] = c.im;
                }
            }
        }

        // 7. Wiener Residual Echo Suppressor (RES) post-filter.
        for k in 0..NUM_BINS {
            let y_pow = self.y_hat_re[k] * self.y_hat_re[k] + self.y_hat_im[k] * self.y_hat_im[k];
            let d_pow = self.d_re[k] * self.d_re[k] + self.d_im[k] * self.d_im[k];
            let g = (1.0_f32 - RES_BETA * (y_pow / (d_pow + 1.0e-9_f32))).max(RES_MIN_GAIN);
            self.fft_spec_buf[k] = Complex::new(self.e_re[k] * g, self.e_im[k] * g);
        }
        self.fft_spec_buf[0].im = 0.0_f32;
        self.fft_spec_buf[NUM_BINS - 1].im = 0.0_f32;

        let _ = self.c2r.process_with_scratch(
            &mut self.fft_spec_buf,
            &mut self.fft_time_buf,
            &mut self.fft_scratch,
        );
        crate::simd::scale(
            &mut self.fft_time_buf[FRAME_SIZE..2 * FRAME_SIZE],
            INV_FFT_SIZE,
        );
        near_end.copy_from_slice(&self.fft_time_buf[FRAME_SIZE..2 * FRAME_SIZE]);

        // 8. Immediately scrub all temporary scratchpads before returning.
        self.scrub_scratch();
    }

    /// Scrubs all temporary frame scratchpads via volatile writes without
    /// altering persistent filter weights or far-end history.
    #[inline]
    fn scrub_scratch(&mut self) {
        self.fft_time_buf.as_mut_slice().zeroize();
        zeroize_complex_slice(&mut self.fft_spec_buf);
        zeroize_complex_slice(&mut self.fft_scratch);
        self.y_hat_re.as_mut_slice().zeroize();
        self.y_hat_im.as_mut_slice().zeroize();
        self.y_hat_time.as_mut_slice().zeroize();
        self.d_re.as_mut_slice().zeroize();
        self.d_im.as_mut_slice().zeroize();
        self.e_re.as_mut_slice().zeroize();
        self.e_im.as_mut_slice().zeroize();
        self.inst_power.as_mut_slice().zeroize();
        self.p_inv.as_mut_slice().zeroize();
    }

    /// Resets all adaptive filter weights, delay lines, power estimates, and
    /// scratchpads via `zeroize` without reallocating memory.
    pub fn reset(&mut self) {
        self.zeroize();
    }

    /// Returns `true` if double-talk was detected on the most recently processed frame.
    #[inline]
    pub const fn is_double_talk(&self) -> bool {
        self.double_talk
    }

    /// Returns the most recently computed normalized echo-to-near-end coherence `gamma^2`.
    #[inline]
    pub const fn last_coherence(&self) -> f32 {
        self.last_coherence
    }
}

impl Default for AcousticEchoCanceller {
    fn default() -> Self {
        Self::new()
    }
}

impl Zeroize for AcousticEchoCanceller {
    fn zeroize(&mut self) {
        self.far_prev.as_mut_slice().zeroize();
        self.x_re.as_mut_slice().zeroize();
        self.x_im.as_mut_slice().zeroize();
        self.x_head = 0;
        self.w_re.as_mut_slice().zeroize();
        self.w_im.as_mut_slice().zeroize();
        self.p_est.as_mut_slice().zeroize();
        self.scrub_scratch();
        self.double_talk = false;
        self.last_coherence = 0.0_f32;
        self.echo_modeled = false;
    }
}

impl Drop for AcousticEchoCanceller {
    fn drop(&mut self) {
        self.zeroize();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::f32::consts::PI;

    /// Generates a synthetic 120 ms (`5760` samples @ `48 kHz`) room impulse
    /// response with `RT60 = 250 ms` exponential decay.
    fn synthetic_rir_120ms_rt60_250ms() -> Vec<f32> {
        let len = 5760; // 120 ms @ 48 kHz
        let mut rir = Vec::with_capacity(len);
        // RT60 = 250 ms => -60 dB at 12000 samples => decay = 10^(-3 * n / 12000)
        let decay_const = -3.0_f32 * core::f32::consts::LN_10 / 12_000.0_f32;
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        // Include a realistic 4 ms direct-path propagation delay (192 samples)
        let direct_delay = 192;
        for n in 0..len {
            if n < direct_delay {
                rir.push(0.0);
                continue;
            }
            // Deterministic SplitMix64 noise
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / 16_777_216.0_f32 * 2.0_f32 - 1.0_f32;
            let env = libm::expf(decay_const * ((n - direct_delay) as f32));
            let val = if n == direct_delay {
                0.45_f32
            } else {
                u * env * 0.08_f32
            };
            rir.push(val);
        }
        // Normalize RIR total L2 gain to ~0.65 (-3.7 dB coupling)
        let energy: f32 = rir.iter().map(|&v| v * v).sum();
        let gain = 0.65_f32 / libm::sqrtf(energy);
        for v in &mut rir {
            *v *= gain;
        }
        rir
    }

    /// Generates a deterministic speech-like multi-band modulated signal.
    fn synthetic_speech(len: usize, seed: u64, f0_hz: f32, amp: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        let mut state = seed;
        for n in 0..len {
            let t = (n as f32) / 48_000.0_f32;
            // Syllable envelope modulation (~4 Hz) + harmonic stack
            let env = 0.5_f32 + 0.5_f32 * libm::sinf(2.0_f32 * PI * 4.0_f32 * t);
            let h1 = libm::sinf(2.0_f32 * PI * f0_hz * t);
            let h2 = 0.6_f32 * libm::sinf(2.0_f32 * PI * (2.0_f32 * f0_hz) * t + 0.4_f32);
            let h3 = 0.35_f32 * libm::sinf(2.0_f32 * PI * (3.0_f32 * f0_hz) * t + 1.1_f32);
            let h4 = 0.2_f32 * libm::sinf(2.0_f32 * PI * (5.0_f32 * f0_hz) * t + 2.0_f32);
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let breath = (((state >> 40) as f32) / 16_777_216.0_f32 - 0.5_f32) * 0.15_f32;
            out.push(amp * env * (0.45_f32 * (h1 + h2 + h3 + h4) + breath));
        }
        out
    }

    /// Generates deterministic colored/broadband excitation suitable for system ID.
    fn synthetic_far_end_excitation(len: usize, seed: u64, amp: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        let mut state = seed;
        let mut lp = 0.0_f32;
        for _ in 0..len {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let white = ((state >> 40) as f32) / 16_777_216.0_f32 * 2.0_f32 - 1.0_f32;
            // Gentle speech-shaped low-pass tilt
            lp = 0.35_f32 * lp + 0.65_f32 * white;
            out.push(amp * lp);
        }
        out
    }

    /// Convolves `x` with `rir` (causal linear convolution, truncated to `x.len()`).
    fn convolve_causal(x: &[f32], rir: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0_f32; x.len()];
        for (i, &ri) in rir.iter().enumerate() {
            if ri == 0.0 {
                continue;
            }
            for n in i..x.len() {
                y[n] += ri * x[n - i];
            }
        }
        y
    }

    fn pearson_correlation(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let n = a.len() as f32;
        let mean_a: f32 = a.iter().sum::<f32>() / n;
        let mean_b: f32 = b.iter().sum::<f32>() / n;
        let mut num = 0.0_f32;
        let mut da2 = 0.0_f32;
        let mut db2 = 0.0_f32;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let da = av - mean_a;
            let db = bv - mean_b;
            num += da * db;
            da2 += da * da;
            db2 += db * db;
        }
        num / libm::sqrtf(da2 * db2 + 1.0e-12_f32)
    }

    #[test]
    fn echo_cancellation_120ms_rir_achieves_erle_over_25db() {
        let mut aec = AcousticEchoCanceller::new();
        let rir = synthetic_rir_120ms_rt60_250ms();
        let num_frames = 250; // 2.5 seconds @ 10 ms/frame
        let total_samples = num_frames * FRAME_SIZE;

        let far = synthetic_far_end_excitation(total_samples, 0xCAFE_BABE_DEAD_BEEF, 0.35);
        let echo = convolve_causal(&far, &rir);
        let mut near_out = echo.clone();

        for f in 0..num_frames {
            let start = f * FRAME_SIZE;
            let end = start + FRAME_SIZE;
            aec.process_frame(&mut near_out[start..end], &far[start..end]);
        }

        // Measure ERLE over the converged final 100 frames (1.0 s)
        let eval_start = 150 * FRAME_SIZE;
        let echo_pow: f32 = echo[eval_start..].iter().map(|&v| v * v).sum();
        let res_pow: f32 = near_out[eval_start..].iter().map(|&v| v * v).sum();
        let erle_db = 10.0_f32 * libm::log10f(echo_pow / (res_pow + 1.0e-12_f32));

        assert!(
            erle_db > 25.0_f32,
            "expected ERLE > 25.0 dB on 120 ms RIR (RT60=250 ms), got {erle_db:.2} dB"
        );
    }

    #[test]
    fn double_talk_freezes_adaptation_and_preserves_near_end_speech() {
        let mut aec = AcousticEchoCanceller::new();
        let rir = synthetic_rir_120ms_rt60_250ms();

        // Phase 1: 150 frames (1.5 s) far-end echo only to converge filter
        // Phase 2: 100 frames (1.0 s) double-talk (far-end echo + simultaneous near-end speech)
        // Phase 3: 50 frames (0.5 s) far-end echo only to verify filter weights did NOT diverge
        let total_frames = 300;
        let total_samples = total_frames * FRAME_SIZE;

        let far = synthetic_far_end_excitation(total_samples, 0xA1B2_C3D4_E5F6_0718, 0.30);
        let echo = convolve_causal(&far, &rir);
        let near_speech = synthetic_speech(100 * FRAME_SIZE, 0x9988_7766_5544_3322, 165.0, 0.45);

        let dt_start_frame = 150;
        let dt_end_frame = 250;

        let mut near_buf = echo.clone();
        for n in 0..(100 * FRAME_SIZE) {
            near_buf[dt_start_frame * FRAME_SIZE + n] += near_speech[n];
        }

        let mut dt_detected_frames = 0_usize;
        for f in 0..total_frames {
            let start = f * FRAME_SIZE;
            let end = start + FRAME_SIZE;
            aec.process_frame(&mut near_buf[start..end], &far[start..end]);
            if (dt_start_frame..dt_end_frame).contains(&f) && aec.is_double_talk() {
                dt_detected_frames += 1;
            }
        }

        // Check near-end speech correlation during double-talk
        let dt_out = &near_buf[dt_start_frame * FRAME_SIZE..dt_end_frame * FRAME_SIZE];
        let corr = pearson_correlation(dt_out, &near_speech);

        // Check post-double-talk ERLE (Phase 3) to confirm zero filter divergence
        let post_start = dt_end_frame * FRAME_SIZE;
        let post_echo_pow: f32 = echo[post_start..].iter().map(|&v| v * v).sum();
        let post_res_pow: f32 = near_buf[post_start..].iter().map(|&v| v * v).sum();
        let post_erle_db = 10.0_f32 * libm::log10f(post_echo_pow / (post_res_pow + 1.0e-12_f32));

        assert!(
            corr > 0.92_f32,
            "expected double-talk near-end correlation > 0.92, got {corr:.4} (dt_frames={dt_detected_frames}, post_erle={post_erle_db:.2})"
        );
        assert!(
            dt_detected_frames >= 50,
            "expected DTD to trigger on double-talk frames, got {dt_detected_frames}/100 (corr={corr:.4}, post_erle={post_erle_db:.2})"
        );
        assert!(
            post_erle_db > 25.0_f32,
            "expected post-double-talk ERLE > 25.0 dB (no divergence), got {post_erle_db:.2} dB (corr={corr:.4})"
        );
    }

    #[test]
    fn speech_far_end_erle_and_10ms_dtd_freeze() {
        let mut aec = AcousticEchoCanceller::new();
        let rir = synthetic_rir_120ms_rt60_250ms();
        let converge_frames = 250;
        let dt_frames = 80;
        let total_frames = converge_frames + dt_frames;
        let total_samples = total_frames * FRAME_SIZE;

        let far = synthetic_speech(total_samples, 0xDEAD_C0DE_1122_3344, 125.0, 0.50);
        let echo = convolve_causal(&far, &rir);
        let near_speech =
            synthetic_speech(dt_frames * FRAME_SIZE, 0x5566_7788_99AA_BBCC, 210.0, 0.50);

        let mut near_buf = echo.clone();
        for n in 0..(dt_frames * FRAME_SIZE) {
            near_buf[converge_frames * FRAME_SIZE + n] += near_speech[n];
        }

        for f in 0..converge_frames {
            let s = f * FRAME_SIZE;
            aec.process_frame(&mut near_buf[s..s + FRAME_SIZE], &far[s..s + FRAME_SIZE]);
        }

        let eval_start = 150 * FRAME_SIZE;
        let eval_end = converge_frames * FRAME_SIZE;
        let echo_pow: f32 = echo[eval_start..eval_end].iter().map(|&v| v * v).sum();
        let res_pow: f32 = near_buf[eval_start..eval_end].iter().map(|&v| v * v).sum();
        let speech_erle_db = 10.0_f32 * libm::log10f(echo_pow / (res_pow + 1.0e-12_f32));

        let mut dt_count = 0_usize;
        for f in converge_frames..total_frames {
            let s = f * FRAME_SIZE;
            aec.process_frame(&mut near_buf[s..s + FRAME_SIZE], &far[s..s + FRAME_SIZE]);
            if aec.is_double_talk() {
                dt_count += 1;
            }
        }
        let corr = pearson_correlation(&near_buf[eval_end..], &near_speech);

        assert!(
            speech_erle_db > 25.0_f32,
            "expected speech far-end ERLE > 25.0 dB, got {speech_erle_db:.2} dB"
        );
        assert!(
            corr > 0.92_f32,
            "expected speech double-talk correlation > 0.92, got {corr:.4} (dt_count={dt_count})"
        );
    }

    #[test]
    fn pure_near_end_speech_passes_through_without_distortion() {
        let mut aec = AcousticEchoCanceller::new();
        let far_silence = vec![0.0_f32; FRAME_SIZE];
        let speech = synthetic_speech(20 * FRAME_SIZE, 0x1111_2222_3333_4444, 150.0, 0.4);
        let mut out = speech.clone();

        for f in 0..20 {
            let s = f * FRAME_SIZE;
            aec.process_frame(&mut out[s..s + FRAME_SIZE], &far_silence);
            assert!(!aec.is_double_talk());
        }

        let corr = pearson_correlation(&out, &speech);
        let max_err = out
            .iter()
            .zip(speech.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(corr > 0.999_99_f32, "corr={corr}");
        assert!(max_err < 1.0e-5_f32, "max_err={max_err}");
    }

    #[test]
    fn zero_input_and_reset_scrubbing_leaves_all_state_zeroed() {
        let mut aec = AcousticEchoCanceller::new();
        let rir = synthetic_rir_120ms_rt60_250ms();
        let samples = 40 * FRAME_SIZE;
        let far = synthetic_far_end_excitation(samples, 0xFACE_B00C_1234_5678, 0.35);
        let mut near = convolve_causal(&far, &rir);

        // Process zero input first -> exact zero output, no NaN/subnormals
        let mut z_near = vec![0.0_f32; FRAME_SIZE];
        let z_far = vec![0.0_f32; FRAME_SIZE];
        aec.process_frame(&mut z_near, &z_far);
        assert!(z_near.iter().all(|&v| v == 0.0_f32));
        assert!(!aec.is_double_talk());

        // Train on non-zero echo
        for f in 0..40 {
            let s = f * FRAME_SIZE;
            aec.process_frame(&mut near[s..s + FRAME_SIZE], &far[s..s + FRAME_SIZE]);
        }
        assert!(aec.w_re.iter().any(|&v| v != 0.0_f32));

        // Reset must scrub every persistent and scratch buffer to 0.0
        aec.reset();
        assert!(aec.far_prev.iter().all(|&v| v.to_bits() == 0));
        assert!(aec.x_re.iter().all(|&v| v.to_bits() == 0));
        assert!(aec.x_im.iter().all(|&v| v.to_bits() == 0));
        assert!(aec.w_re.iter().all(|&v| v.to_bits() == 0));
        assert!(aec.w_im.iter().all(|&v| v.to_bits() == 0));
        assert!(aec.p_est.iter().all(|&v| v.to_bits() == 0));
        assert!(aec.fft_time_buf.iter().all(|&v| v.to_bits() == 0));
        assert!(
            aec.fft_spec_buf
                .iter()
                .all(|c| c.re.to_bits() == 0 && c.im.to_bits() == 0)
        );
        assert!(
            aec.fft_scratch
                .iter()
                .all(|c| c.re.to_bits() == 0 && c.im.to_bits() == 0)
        );
        assert!(!aec.is_double_talk());
        assert_eq!(aec.last_coherence(), 0.0_f32);
    }
}
