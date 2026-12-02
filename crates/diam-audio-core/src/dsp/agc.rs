use zeroize::Zeroize;

use crate::dsp::biquad::BiquadSection;
use crate::dsp::ftz::FtzGuard;

/// Target RMS level for Stage 4 AGC: `-18.0 dBFS` (`10^(-18/20)`).
pub const AGC_TARGET_RMS: f32 = 0.125_892_54;

/// Minimum AGC linear gain: `-12.0 dB` (`10^(-12/20)`).
pub const AGC_MIN_GAIN: f32 = 0.251_188_64;

/// Maximum AGC linear gain: `+9.0 dB` (`10^(+9/20)`).
pub const AGC_MAX_GAIN: f32 = 1.995_262_3;

/// VAD gate minimum mean Stage 3 band gain threshold.
pub const VAD_BAND_GAIN_THRESHOLD: f32 = 0.35;

/// VAD gate minimum frame RMS threshold: `-42.0 dBFS` (`10^(-42/20)`).
pub const VAD_RMS_THRESHOLD: f32 = 0.007_943_282;

/// AGC VAD hangover window before smooth release (`150.0 ms` @ `48 kHz` = `7,200` samples).
pub const AGC_HANGOVER_SAMPLES: usize = 7_200;

/// AGC per-sample attack smoothing coefficient (`5.0 ms` @ `48 kHz`):
/// `1 - exp(-1 / (0.005 * 48000))`.
pub const AGC_ALPHA_ATTACK: f32 = 0.004_158_006_6;

/// AGC per-sample release smoothing coefficient (`120.0 ms` @ `48 kHz`):
/// `1 - exp(-1 / (0.120 * 48000))`.
pub const AGC_ALPHA_RELEASE: f32 = 0.000_173_596;

/// De-esser sidechain center frequency (Hz).
pub const DEESS_CENTER_HZ: f64 = 7_200.0;

/// De-esser sidechain bandpass Q factor.
pub const DEESS_Q: f64 = 3.2;

/// De-esser envelope attack (`1.5 ms` @ `48 kHz`): `1 - exp(-1 / (0.0015 * 48000))`.
pub const DEESS_ALPHA_ATTACK: f32 = 0.013_792_76;

/// De-esser envelope release (`25.0 ms` @ `48 kHz`): `1 - exp(-1 / (0.025 * 48000))`.
pub const DEESS_ALPHA_RELEASE: f32 = 0.000_832_986;

/// De-esser maximum attenuation (`-4.5 dB` = `10^(-4.5/20)`).
pub const DEESS_MIN_GAIN: f32 = 0.595_662_1;

/// De-esser sidechain detection threshold (`-24.0 dBFS` = `10^(-24/20)`).
pub const DEESS_THRESHOLD: f32 = 0.125_892_54;

/// Vocal compressor threshold (dBFS).
pub const COMP_THRESHOLD_DB: f32 = -18.0;

/// Vocal compressor soft-knee width (dB).
pub const COMP_KNEE_DB: f32 = 6.0;

/// Vocal compressor ratio (`3.5:1`).
pub const COMP_RATIO: f32 = 3.5;

/// Vocal compressor makeup gain (`+1.0 dB`).
pub const COMP_MAKEUP_DB: f32 = 1.0;

/// Vocal compressor attack (`10.0 ms` @ `48 kHz`): `1 - exp(-1 / (0.010 * 48000))`.
pub const COMP_ALPHA_ATTACK: f32 = 0.002_081_167;

/// Vocal compressor release (`60.0 ms` @ `48 kHz`): `1 - exp(-1 / (0.060 * 48000))`.
pub const COMP_ALPHA_RELEASE: f32 = 0.000_347_162;

/// Lookahead brickwall limiter delay line length (`2.0 ms` @ `48 kHz`).
pub const LIMITER_LOOKAHEAD_SAMPLES: usize = 96;

/// Lookahead brickwall limiter ceiling: `-1.0 dBFS` (`0.89125` linear).
pub const LIMITER_CEILING: f32 = 0.891_25;

/// Lookahead limiter per-sample release coefficient (`40.0 ms` @ `48 kHz`).
pub const LIMITER_RELEASE_COEFF: f32 = 0.999_48;

/// Lookahead limiter per-sample attack smoothing over the 96-sample (`2.0 ms`) window:
/// `1 - exp(-5 / 96)` achieves >99.3% convergence within the 2.0 ms lookahead horizon.
const LIMITER_ALPHA_ATTACK: f32 = 0.050_747_29;

/// Split-band sibilance de-esser using a `6.5 kHz` (`Q = 2.0`) `f64` DF2T bandpass
/// sidechain detector (`1.5 ms` attack / `25 ms` release, up to `6.0 dB` attenuation).
#[derive(Debug, Clone)]
pub struct DeEsser {
    bandpass: BiquadSection,
    env: f32,
    gain: f32,
}

impl DeEsser {
    /// Creates a new `DeEsser` tuned for `48,000 Hz` broadcast voice processing.
    pub fn new() -> Self {
        Self {
            bandpass: BiquadSection::bandpass(DEESS_CENTER_HZ, 48_000.0, DEESS_Q),
            env: 0.0,
            gain: 1.0,
        }
    }

    /// Returns the most recently applied sibilance-band linear gain in `[0.50118723, 1.0]`.
    #[inline]
    pub const fn current_gain(&self) -> f32 {
        self.gain
    }

    /// Processes a single sample through the split-band de-esser.
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let safe_x = if x.is_finite() { x } else { 0.0_f32 };
        let sib = self.bandpass.process_sample(safe_x);
        let level = sib.abs();
        let alpha = if level > self.env {
            DEESS_ALPHA_ATTACK
        } else {
            DEESS_ALPHA_RELEASE
        };
        self.env += alpha * (level - self.env);

        let gain = if self.env > DEESS_THRESHOLD {
            (DEESS_THRESHOLD / self.env).clamp(DEESS_MIN_GAIN, 1.0)
        } else {
            1.0
        };
        self.gain = gain;

        (safe_x - sib) + gain * sib
    }

    /// Processes an audio frame in-place with zero heap allocations.
    pub fn process_in_place(&mut self, frame: &mut [f32]) {
        let _ftz = FtzGuard::enter();
        for s in frame.iter_mut() {
            *s = self.process_sample(*s);
        }
    }

    /// Resets sidechain filter and envelope states without allocating.
    #[inline]
    pub fn reset(&mut self) {
        self.bandpass.reset();
        self.env = 0.0;
        self.gain = 1.0;
    }
}

impl Default for DeEsser {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Zeroize for DeEsser {
    #[inline]
    fn zeroize(&mut self) {
        self.bandpass.zeroize();
        self.env.zeroize();
        self.gain.zeroize();
    }
}

impl Drop for DeEsser {
    #[inline]
    fn drop(&mut self) {
        self.zeroize();
    }
}

/// Broadcast `3.5:1` soft-knee vocal compressor (`-20 dBFS` threshold, `6 dB` knee width,
/// `10 ms` attack, `60 ms` release, `+3.5 dB` makeup gain).
#[derive(Debug, Clone)]
pub struct VocalCompressor {
    env_sq: f32,
    gr_db: f32,
    gain: f32,
}

impl VocalCompressor {
    /// Creates a new `VocalCompressor` initialized with zero envelope and `+3.5 dB` makeup gain.
    #[inline]
    pub const fn new() -> Self {
        Self {
            env_sq: 0.0,
            gr_db: 0.0,
            gain: 1.496_235_7,
        }
    }

    /// Returns the most recently computed compressor linear gain (including `+3.5 dB` makeup).
    #[inline]
    pub const fn current_gain(&self) -> f32 {
        self.gain
    }

    /// Processes a single sample through the soft-knee RMS vocal compressor.
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let safe_x = if x.is_finite() { x } else { 0.0_f32 };
        let x_sq = safe_x * safe_x;
        // Symmetric RMS averager tracks true RMS without peak-rectification bias, while
        // asymmetric 10 ms attack / 60 ms release is applied in the gain-reduction domain.
        self.env_sq += COMP_ALPHA_ATTACK * (x_sq - self.env_sq);

        let env_rms = libm::sqrtf(self.env_sq.max(1.0e-24_f32));
        let x_db = 20.0_f32 * libm::log10f(env_rms.max(1.0e-12_f32));
        let half_knee = 0.5_f32 * COMP_KNEE_DB;
        let over = x_db - COMP_THRESHOLD_DB;

        let y_db = if over <= -half_knee {
            x_db
        } else if over < half_knee {
            let d = over + half_knee;
            x_db + ((1.0_f32 / COMP_RATIO) - 1.0_f32) * (d * d) / (2.0_f32 * COMP_KNEE_DB)
        } else {
            COMP_THRESHOLD_DB + over / COMP_RATIO
        };

        let target_gr_db = y_db - x_db;
        let alpha = if target_gr_db < self.gr_db {
            COMP_ALPHA_ATTACK
        } else {
            COMP_ALPHA_RELEASE
        };
        self.gr_db += alpha * (target_gr_db - self.gr_db);

        let total_gain_db = self.gr_db + COMP_MAKEUP_DB;
        let gain = libm::powf(10.0_f32, total_gain_db * 0.05_f32);
        self.gain = gain;
        safe_x * gain
    }

    /// Processes an audio frame in-place with zero heap allocations.
    pub fn process_in_place(&mut self, frame: &mut [f32]) {
        let _ftz = FtzGuard::enter();
        for s in frame.iter_mut() {
            *s = self.process_sample(*s);
        }
    }

    /// Resets envelope and gain state without allocating.
    #[inline]
    pub fn reset(&mut self) {
        self.env_sq = 0.0;
        self.gr_db = 0.0;
        self.gain = 1.496_235_7;
    }
}

impl Default for VocalCompressor {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Zeroize for VocalCompressor {
    #[inline]
    fn zeroize(&mut self) {
        self.env_sq.zeroize();
        self.gr_db.zeroize();
        self.gain.zeroize();
    }
}

impl Drop for VocalCompressor {
    #[inline]
    fn drop(&mut self) {
        self.zeroize();
    }
}

/// VAD-gated RMS Automatic Gain Control (`docs/ARCHITECTURE.md` Section 5.4)
/// with `+9.0 dB` max gain cap, `-42.0 dBFS` RMS gate, and `150 ms` hangover timer.
#[derive(Debug, Clone)]
pub struct VoiceAgc {
    gain: f32,
    vad_active: bool,
    hangover_samples: usize,
}

impl VoiceAgc {
    /// Creates a new `VoiceAgc` initialized at unity gain (`1.0`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            gain: 1.0,
            vad_active: false,
            hangover_samples: 0,
        }
    }

    /// Returns the current linear AGC gain in `[0.25118864, 2.818383]`.
    #[inline]
    pub const fn current_gain(&self) -> f32 {
        self.gain
    }

    /// Returns whether the VAD gate was active on the most recently processed frame.
    #[inline]
    pub const fn is_vad_active(&self) -> bool {
        self.vad_active
    }

    /// Returns remaining hangover samples (`0..=7200`) before smooth release toward unity.
    #[inline]
    pub const fn hangover_remaining(&self) -> usize {
        self.hangover_samples
    }

    /// Processes an audio frame in-place using Stage 3 band gains for the VAD gate.
    ///
    /// When `mean(band_gains) > 0.35 && frame_rms > -42.0 dBFS`, the AGC envelope
    /// tracks `-18.0 dBFS` target RMS with asymmetric 5 ms attack / 120 ms release and
    /// arms the `150 ms` (`7200`-sample) hangover timer. When inactive, gain is held
    /// throughout the `150 ms` hangover before smoothly releasing toward unity (`1.0`).
    pub fn process_frame(&mut self, frame: &mut [f32], band_gains: &[f32]) {
        if frame.is_empty() {
            self.vad_active = false;
            return;
        }
        let _ftz = FtzGuard::enter();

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

        if vad {
            self.hangover_samples = AGC_HANGOVER_SAMPLES;
            let desired_gain =
                (AGC_TARGET_RMS / frame_rms.max(1.0e-12_f32)).clamp(AGC_MIN_GAIN, AGC_MAX_GAIN);

            for sample in frame.iter_mut() {
                let alpha = if desired_gain < self.gain {
                    AGC_ALPHA_ATTACK
                } else {
                    AGC_ALPHA_RELEASE
                };
                self.gain += alpha * (desired_gain - self.gain);
                *sample *= self.gain;
            }
        } else if self.hangover_samples >= frame.len() {
            self.hangover_samples -= frame.len();
            crate::simd::scale(frame, self.gain);
        } else {
            for sample in frame.iter_mut() {
                if self.hangover_samples > 0 {
                    self.hangover_samples -= 1;
                } else {
                    self.gain += AGC_ALPHA_RELEASE * (1.0_f32 - self.gain);
                }
                *sample *= self.gain;
            }
        }
    }

    /// Resets AGC gain to unity (`1.0`), clears hangover timer, and clears VAD state.
    #[inline]
    pub fn reset(&mut self) {
        self.gain = 1.0;
        self.vad_active = false;
        self.hangover_samples = 0;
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
        self.hangover_samples = 0;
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
            self.gain =
                LIMITER_RELEASE_COEFF * self.gain + (1.0 - LIMITER_RELEASE_COEFF) * target_gain;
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
        let _ftz = FtzGuard::enter();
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

/// Combined Stage 4 processor: optional broadcast vocal conditioning ([`DeEsser`] +
/// [`VocalCompressor`]), followed by VAD-gated RMS [`VoiceAgc`] and 2 ms lookahead
/// [`LookaheadLimiter`] (`-1.0 dBFS`).
#[derive(Debug, Clone)]
pub struct AgcLimiter {
    pub de_esser: DeEsser,
    pub compressor: VocalCompressor,
    pub agc: VoiceAgc,
    pub limiter: LookaheadLimiter,
}

impl AgcLimiter {
    /// Creates a new `AgcLimiter`.
    pub fn new() -> Self {
        Self {
            de_esser: DeEsser::new(),
            compressor: VocalCompressor::new(),
            agc: VoiceAgc::new(),
            limiter: LookaheadLimiter::new(),
        }
    }

    /// Processes a frame in-place with full broadcast vocal conditioning
    /// (`DeEsser` -> `VocalCompressor` -> `VoiceAgc` -> `LookaheadLimiter`).
    #[inline]
    pub fn process_frame(&mut self, frame: &mut [f32], band_gains: &[f32]) {
        self.process_frame_with_bypass(frame, band_gains, false);
    }

    /// Processes a frame in-place, bypassing [`DeEsser`] and [`VocalCompressor`]
    /// when `bypass_vocal_conditioning` is `true`, while always executing [`VoiceAgc`]
    /// and [`LookaheadLimiter`].
    #[inline]
    pub fn process_frame_with_bypass(
        &mut self,
        frame: &mut [f32],
        band_gains: &[f32],
        bypass_vocal_conditioning: bool,
    ) {
        let _ftz = FtzGuard::enter();
        if !bypass_vocal_conditioning {
            self.de_esser.process_in_place(frame);
            self.compressor.process_in_place(frame);
        }
        self.agc.process_frame(frame, band_gains);
        self.limiter.process_in_place(frame);
    }

    /// Resets de-esser, compressor, AGC, and limiter states without allocating.
    #[inline]
    pub fn reset(&mut self) {
        self.de_esser.reset();
        self.compressor.reset();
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
        self.de_esser.zeroize();
        self.compressor.zeroize();
        self.agc.zeroize();
        self.limiter.zeroize();
    }
}