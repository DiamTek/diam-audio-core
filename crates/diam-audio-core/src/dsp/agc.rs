use zeroize::Zeroize;

/// Target RMS level for Stage 4 AGC: `-18.0 dBFS` (`10^(-18/20)`).
pub const AGC_TARGET_RMS: f32 = 0.125_892_54;

/// Minimum AGC linear gain: `-12.0 dB` (`10^(-12/20)`).
pub const AGC_MIN_GAIN: f32 = 0.251_188_64;

/// Maximum AGC linear gain: `+24.0 dB` (`10^(+24/20)`).
pub const AGC_MAX_GAIN: f32 = 15.848_932;

/// VAD gate minimum mean Stage 3 band gain threshold.
pub const VAD_BAND_GAIN_THRESHOLD: f32 = 0.35;

/// VAD gate minimum frame RMS threshold: `-52.0 dBFS` (`10^(-52/20)`).
pub const VAD_RMS_THRESHOLD: f32 = 0.002_511_886_4;

/// AGC per-sample attack smoothing coefficient (`5.0 ms` @ `48 kHz`):
/// `1 - exp(-1 / (0.005 * 48000))`.
pub const AGC_ALPHA_ATTACK: f32 = 0.004_158_006_6;

/// AGC per-sample release smoothing coefficient (`120.0 ms` @ `48 kHz`):
/// `1 - exp(-1 / (0.120 * 48000))`.
pub const AGC_ALPHA_RELEASE: f32 = 0.000_173_596;

/// Lookahead brickwall limiter delay line length (`2.0 ms` @ `48 kHz`).
pub const LIMITER_LOOKAHEAD_SAMPLES: usize = 96;

/// Lookahead brickwall limiter ceiling: `-1.0 dBFS` (`0.89125` linear).
pub const LIMITER_CEILING: f32 = 0.891_25;

/// Lookahead limiter per-sample release coefficient (`40.0 ms` @ `48 kHz`).
pub const LIMITER_RELEASE_COEFF: f32 = 0.999_48;

/// Lookahead limiter per-sample attack smoothing over the 96-sample (`2.0 ms`) window:
/// `1 - exp(-5 / 96)` achieves >99.3% convergence within the 2.0 ms lookahead horizon.
const LIMITER_ALPHA_ATTACK: f32 = 0.050_747_29;

/// VAD-gated RMS Automatic Gain Control (`docs/ARCHITECTURE.md` Section 5.4).
#[derive(Debug, Clone)]
pub struct VoiceAgc {
    gain: f32,
    vad_active: bool,
}

impl VoiceAgc {
    /// Creates a new `VoiceAgc` initialized at unity gain (`1.0`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            gain: 1.0,
            vad_active: false,
        }
    }

    /// Returns the current linear AGC gain in `[0.25118864, 15.848932]`.
    #[inline]
    pub const fn current_gain(&self) -> f32 {
        self.gain
    }

    /// Returns whether the VAD gate was active on the most recently processed frame.
    #[inline]
    pub const fn is_vad_active(&self) -> bool {
        self.vad_active
    }

    /// Processes an audio frame in-place using Stage 3 band gains for the VAD gate.
    ///
    /// When `mean(band_gains) > 0.35 && frame_rms > -52.0 dBFS`, the AGC envelope
    /// tracks `-18.0 dBFS` target RMS with asymmetric 5 ms attack / 120 ms release.
    /// Otherwise, gain adjustment is frozen so background hiss is not amplified.
    pub fn process_frame(&mut self, frame: &mut [f32], band_gains: &[f32]) {
        if frame.is_empty() {
            self.vad_active = false;
            return;
        }

        let mean_band_gain = if band_gains.is_empty() {
            0.0
        } else {
            let mut sum = 0.0_f32;
            for &g in band_gains {
                sum += g;
            }
            sum / (band_gains.len() as f32)
        };

        let sum_sq = crate::simd::sum_sq(frame);
        let raw_rms = libm::sqrtf(sum_sq / (frame.len() as f32));
        let frame_rms = if raw_rms.is_finite() { raw_rms } else { 0.0 };

        let vad = mean_band_gain > VAD_BAND_GAIN_THRESHOLD && frame_rms > VAD_RMS_THRESHOLD;
        self.vad_active = vad;

        if !vad {
            crate::simd::scale(frame, self.gain);
            return;
        }

        let desired_gain = (AGC_TARGET_RMS / frame_rms.max(1.0e-12_f32))
            .clamp(AGC_MIN_GAIN, AGC_MAX_GAIN);

        for sample in frame.iter_mut() {
            let alpha = if desired_gain < self.gain {
                AGC_ALPHA_ATTACK
            } else {
                AGC_ALPHA_RELEASE
            };
            self.gain += alpha * (desired_gain - self.gain);
            *sample *= self.gain;
        }
    }

    /// Resets AGC gain to unity (`1.0`) and clears VAD state.
    #[inline]
    pub fn reset(&mut self) {
        self.gain = 1.0;
        self.vad_active = false;
    }
}

impl Default for VoiceAgc {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Zeroize for VoiceAgc {
    #[inline]
    fn zeroize(&mut self) {
        self.gain.zeroize();
        self.vad_active = false;
    }
}

impl Drop for VoiceAgc {
    #[inline]
    fn drop(&mut self) {
        self.zeroize();
    }
}

/// 96-sample (`2.0 ms` @ `48 kHz`) lookahead brickwall limiter (`-1.0 dBFS` ceiling).
#[derive(Debug, Clone)]
pub struct LookaheadLimiter {
    delay_buf: [f32; LIMITER_LOOKAHEAD_SAMPLES],
    write_idx: usize,
    gain: f32,
}

impl LookaheadLimiter {
    /// Creates a new `LookaheadLimiter` with zeroed 96-sample delay line and unity gain.
    #[inline]
    pub const fn new() -> Self {
        Self {
            delay_buf: [0.0_f32; LIMITER_LOOKAHEAD_SAMPLES],
            write_idx: 0,
            gain: 1.0,
        }
    }

    /// Returns the current smoothed limiter gain in `(0.0, 1.0]`.
    #[inline]
    pub const fn current_gain(&self) -> f32 {
        self.gain
    }

    /// Processes a single sample through the 96-sample lookahead brickwall limiter.
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let safe_x = if x.is_finite() { x } else { 0.0_f32 };
        let delayed = self.delay_buf[self.write_idx];
        self.delay_buf[self.write_idx] = safe_x;
        self.write_idx += 1;
        if self.write_idx >= LIMITER_LOOKAHEAD_SAMPLES {
            self.write_idx = 0;
        }

        let peak_96 = crate::simd::max_abs(&self.delay_buf);
        let target_gain = if peak_96 > LIMITER_CEILING {
            LIMITER_CEILING / peak_96
        } else {
            1.0
        };

        if target_gain < self.gain {
            self.gain += LIMITER_ALPHA_ATTACK * (target_gain - self.gain);
        } else {
            self.gain = LIMITER_RELEASE_COEFF * self.gain
                + (1.0 - LIMITER_RELEASE_COEFF) * target_gain;
        }

        let abs_delayed = delayed.abs();
        let max_safe_gain = if abs_delayed > LIMITER_CEILING {
            (LIMITER_CEILING * 0.999_999_f32) / abs_delayed
        } else {
            1.0
        };

        let applied_gain = self.gain.min(max_safe_gain);
        self.gain = applied_gain;

        (delayed * applied_gain).clamp(-LIMITER_CEILING, LIMITER_CEILING)
    }

    /// Processes an audio frame in-place with zero heap allocations.
    pub fn process_in_place(&mut self, frame: &mut [f32]) {
        for s in frame.iter_mut() {
            *s = self.process_sample(*s);
        }
    }

    /// Resets limiter gain to `1.0` and scrubs the lookahead delay buffer via `zeroize`.
    pub fn reset(&mut self) {
        self.delay_buf.zeroize();
        self.write_idx = 0;
        self.gain = 1.0;
    }
}

impl Default for LookaheadLimiter {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Zeroize for LookaheadLimiter {
    #[inline]
    fn zeroize(&mut self) {
        self.delay_buf.zeroize();
        self.write_idx = 0;
        self.gain.zeroize();
    }
}

impl Drop for LookaheadLimiter {
    #[inline]
    fn drop(&mut self) {
        self.zeroize();
    }
}

/// Combined Stage 4 processor: VAD-gated RMS AGC followed by 2 ms lookahead
/// brickwall limiter (`-1.0 dBFS`).
#[derive(Debug, Clone)]
pub struct AgcLimiter {
    pub agc: VoiceAgc,
    pub limiter: LookaheadLimiter,
}

impl AgcLimiter {
    /// Creates a new `AgcLimiter`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            agc: VoiceAgc::new(),
            limiter: LookaheadLimiter::new(),
        }
    }

    /// Processes a frame in-place through VAD-gated AGC then the lookahead limiter.
    #[inline]
    pub fn process_frame(&mut self, frame: &mut [f32], band_gains: &[f32]) {
        self.agc.process_frame(frame, band_gains);
        self.limiter.process_in_place(frame);
    }

    /// Resets both AGC and limiter states without allocating.
    #[inline]
    pub fn reset(&mut self) {
        self.agc.reset();
        self.limiter.reset();
    }
}

impl Default for AgcLimiter {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Zeroize for AgcLimiter {
    #[inline]
    fn zeroize(&mut self) {
        self.agc.zeroize();
        self.limiter.zeroize();
    }
}