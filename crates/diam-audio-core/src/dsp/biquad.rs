use alloc::boxed::Box;
use core::f64::consts::PI;
use zeroize::Zeroize;

use crate::Error;
use crate::arena::{ArenaF32Slice, ArenaPool};
use crate::dsp::ftz::{ANTI_DENORMAL_OFFSET, FtzGuard};

/// Sub-audible Butterworth HPF cutoff frequency (Hz) from `docs/ARCHITECTURE.md` Section 5.1.1.
pub const HPF_CUTOFF_HZ: f64 = 20.0;

/// Ultrasonic Butterworth LPF cutoff frequency (Hz) from `docs/ARCHITECTURE.md` Section 5.1.2.
pub const LPF_CUTOFF_HZ: f64 = 20_000.0;

/// Internal native processing sample rate (Hz).
pub const NATIVE_SAMPLE_RATE_HZ: f64 = 48_000.0;

/// Exact 8th-order Butterworth pole Q factors for `k = 0, 1, 2, 3` (`docs/ARCHITECTURE.md` Section 5.1.2).
pub const BUTTERWORTH_8TH_Q: [f64; 4] = [0.509_795_58, 0.601_344_89, 0.899_976_22, 2.562_915_45];

/// Active symmetric tap count of the linear-phase ultrasonic brickwall FIR filter.
pub const BRICKWALL_FIR_TAPS: usize = 127;

/// Padded tap count (`2 * 64`) executed via two `crate::simd::fir_convolve_64` calls.
pub const BRICKWALL_FIR_PADDED_TAPS: usize = 128;

/// Double-buffered circular history ring length (`2 * 128`) for branchless contiguous windows.
pub const BRICKWALL_FIR_RING_LEN: usize = BRICKWALL_FIR_PADDED_TAPS * 2;

/// Kaiser shape parameter for the 127-tap ultrasonic brickwall FIR (`> 76 dB` stopband @ `>= 21.5 kHz`).
const BRICKWALL_FIR_BETA: f64 = 7.2;

/// Cutoff frequency (Hz) for the 127-tap ultrasonic brickwall FIR at `48 kHz`.
const BRICKWALL_FIR_CUTOFF_HZ: f64 = 20_500.0;

#[inline]
const fn const_abs(x: f64) -> f64 {
    if x < 0.0 { -x } else { x }
}

#[inline]
const fn const_sqrt(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut g = if x > 1.0 { x * 0.5 } else { 1.0 };
    let mut i = 0;
    while i < 24 {
        g = 0.5 * (g + x / g);
        i += 1;
    }
    g
}

#[inline]
const fn const_sin(x: f64) -> f64 {
    const TWO_PI: f64 = 2.0 * PI;
    let k = (x / TWO_PI) as i64;
    let mut r = x - (k as f64) * TWO_PI;
    if r > PI {
        r -= TWO_PI;
    } else if r < -PI {
        r += TWO_PI;
    }
    if r > PI * 0.5 {
        r = PI - r;
    } else if r < -PI * 0.5 {
        r = -PI - r;
    }

    let r2 = r * r;
    let mut term = r;
    let mut sum = r;
    let mut n = 1;
    while n <= 11 {
        let denom = ((2 * n) * (2 * n + 1)) as f64;
        term = -term * r2 / denom;
        sum += term;
        n += 1;
    }
    sum
}

#[inline]
const fn const_bessel_i0(x: f64) -> f64 {
    let half_x_sq = 0.25 * x * x;
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut k = 1;
    while k <= 28 {
        let kf = k as f64;
        term *= half_x_sq / (kf * kf);
        sum += term;
        k += 1;
    }
    sum
}

const fn generate_brickwall_fir_halves() -> ([f32; 64], [f32; 64]) {
    let mut raw = [0.0_f64; BRICKWALL_FIR_TAPS];
    let mid = ((BRICKWALL_FIR_TAPS - 1) / 2) as f64; // 63.0
    let inv_i0_beta = 1.0 / const_bessel_i0(BRICKWALL_FIR_BETA);
    let fc_norm = BRICKWALL_FIR_CUTOFF_HZ / NATIVE_SAMPLE_RATE_HZ;
    let two_fc = 2.0 * fc_norm;

    let mut sum = 0.0_f64;
    let mut n = 0;
    while n < BRICKWALL_FIR_TAPS {
        let d = (n as f64) - mid;
        let ratio = d / mid;
        let rad_sq = 1.0 - ratio * ratio;
        let win = if rad_sq > 0.0 {
            const_bessel_i0(BRICKWALL_FIR_BETA * const_sqrt(rad_sq)) * inv_i0_beta
        } else {
            inv_i0_beta
        };
        let sinc = if const_abs(d) < 1.0e-12 {
            two_fc
        } else {
            const_sin(PI * two_fc * d) / (PI * d)
        };
        let coeff = sinc * win;
        raw[n] = coeff;
        sum += coeff;
        n += 1;
    }

    let inv_sum = 1.0 / sum;
    let mut lo = [0.0_f32; 64];
    let mut hi = [0.0_f32; 64];

    // Index 0 of `lo` is zero-padded so active symmetric taps `0..127` align with
    // `[x[n - 126], ..., x[n]]` for an exact 63-sample linear-phase group delay.
    let mut i = 0;
    while i < 63 {
        lo[i + 1] = (raw[i] * inv_sum) as f32;
        i += 1;
    }
    let mut j = 0;
    while j < 64 {
        hi[j] = (raw[63 + j] * inv_sum) as f32;
        j += 1;
    }
    (lo, hi)
}

const BRICKWALL_FIR_COEFFS: ([f32; 64], [f32; 64]) = generate_brickwall_fir_halves();

/// First 64 coefficients (`[0.0, h[0..63]]`) of the symmetric 127-tap ultrasonic brickwall FIR.
pub static BRICKWALL_FIR_COEFFS_LO: [f32; 64] = BRICKWALL_FIR_COEFFS.0;

/// Second 64 coefficients (`h[63..127]`) of the symmetric 127-tap ultrasonic brickwall FIR.
pub static BRICKWALL_FIR_COEFFS_HI: [f32; 64] = BRICKWALL_FIR_COEFFS.1;

/// Direct Form II Transposed (DF2T) biquad IIR filter section.
///
/// Internal coefficients and delay states use `f64` so low-frequency poles
/// avoid coefficient quantization error while processing `f32` audio buffers
/// with zero heap allocations.
#[derive(Debug, Clone)]
pub struct BiquadSection {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
    pub z1: f64,
    pub z2: f64,
}

impl BiquadSection {
    /// Constructs a DF2T biquad section from normalized coefficients (`a0 = 1.0`).
    #[inline]
    pub const fn from_coeffs(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Designs a 2nd-order Butterworth high-pass biquad using the bilinear
    /// transform equations from `docs/ARCHITECTURE.md` Section 5.1.1.
    pub fn butterworth_hpf(fc_hz: f64, fs_hz: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * fc_hz / fs_hz;
        let cos_w0 = libm::cos(w0);
        let sin_w0 = libm::sin(w0);
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha;

        let b0 = (1.0 + cos_w0) / (2.0 * a0);
        let b1 = -(1.0 + cos_w0) / a0;
        let b2 = b0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;

        Self::from_coeffs(b0, b1, b2, a1, a2)
    }

    /// Designs a 2nd-order Butterworth low-pass biquad using the bilinear
    /// transform with quality factor `q`.
    pub fn butterworth_lpf(fc_hz: f64, fs_hz: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * fc_hz / fs_hz;
        let cos_w0 = libm::cos(w0);
        let sin_w0 = libm::sin(w0);
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha;

        let b0 = (1.0 - cos_w0) / (2.0 * a0);
        let b1 = (1.0 - cos_w0) / a0;
        let b2 = b0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;

        Self::from_coeffs(b0, b1, b2, a1, a2)
    }

    /// Designs an Audio EQ Cookbook peaking EQ biquad (`gain_db` at `fc_hz`, bandwidth `q`).
    pub fn peaking_eq(fc_hz: f64, fs_hz: f64, q: f64, gain_db: f64) -> Self {
        let a = libm::pow(10.0, gain_db / 40.0);
        let w0 = 2.0 * PI * fc_hz / fs_hz;
        let cos_w0 = libm::cos(w0);
        let sin_w0 = libm::sin(w0);
        let alpha = sin_w0 / (2.0 * q);

        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a;

        Self::from_coeffs(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)
    }

    /// Designs an Audio EQ Cookbook low-shelf biquad (`gain_db` below `fc_hz`, quality `q`).
    pub fn low_shelf(fc_hz: f64, fs_hz: f64, q: f64, gain_db: f64) -> Self {
        let a = libm::pow(10.0, gain_db / 40.0);
        let w0 = 2.0 * PI * fc_hz / fs_hz;
        let cos_w0 = libm::cos(w0);
        let sin_w0 = libm::sin(w0);
        let alpha = sin_w0 / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * libm::sqrt(a) * alpha;

        let b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha;

        Self::from_coeffs(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)
    }

    /// Designs an Audio EQ Cookbook high-shelf biquad (`gain_db` above `fc_hz`, quality `q`).
    pub fn high_shelf(fc_hz: f64, fs_hz: f64, q: f64, gain_db: f64) -> Self {
        let a = libm::pow(10.0, gain_db / 40.0);
        let w0 = 2.0 * PI * fc_hz / fs_hz;
        let cos_w0 = libm::cos(w0);
        let sin_w0 = libm::sin(w0);
        let alpha = sin_w0 / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * libm::sqrt(a) * alpha;

        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha;

        Self::from_coeffs(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)
    }

    /// Designs an Audio EQ Cookbook constant `0 dB` peak-gain bandpass biquad.
    pub fn bandpass(fc_hz: f64, fs_hz: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * fc_hz / fs_hz;
        let cos_w0 = libm::cos(w0);
        let sin_w0 = libm::sin(w0);
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha;

        let b0 = alpha / a0;
        let b1 = 0.0;
        let b2 = -alpha / a0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;

        Self::from_coeffs(b0, b1, b2, a1, a2)
    }

    /// Processes a single sample through Direct Form II Transposed equations.
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let xf = x as f64;
        let y = self.b0 * xf + self.z1;
        self.z1 = self.b1 * xf - self.a1 * y + self.z2;
        self.z2 = self.b2 * xf - self.a2 * y;
        y as f32
    }

    /// Processes a slice of samples in-place with zero heap allocations.
    #[inline]
    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        for s in samples.iter_mut() {
            *s = self.process_sample(*s);
        }
    }

    /// Scrubs filter delay states `z1` and `z2` via `zeroize`.
    #[inline]
    pub fn reset(&mut self) {
        self.z1.zeroize();
        self.z2.zeroize();
    }
}

impl Zeroize for BiquadSection {
    #[inline]
    fn zeroize(&mut self) {
        self.z1.zeroize();
        self.z2.zeroize();
    }
}

impl Drop for BiquadSection {
    #[inline]
    fn drop(&mut self) {
        self.zeroize();
    }
}

/// Broadcast vocal conditioning 5-band parametric EQ chain (`48 kHz` native):
/// 1. 80 Hz 2nd-order Butterworth HPF (`Q = 1/sqrt(2)`)
/// 2. +2.5 dB low-shelf warmth at 140 Hz (`Q = 0.707`)
/// 3. -3.5 dB mud cut at 320 Hz (`Q = 1.4`)
/// 4. +3.0 dB presence peak at 4.5 kHz (`Q = 1.2`)
/// 5. +2.0 dB air high-shelf at 10 kHz (`Q = 0.707`)
#[derive(Debug, Clone)]
pub struct VocalEqChain {
    stages: [BiquadSection; 5],
}

impl VocalEqChain {
    /// Creates the 5-band broadcast vocal EQ chain at `48,000 Hz`.
    pub fn new() -> Self {
        Self::with_sample_rate(NATIVE_SAMPLE_RATE_HZ)
    }

    /// Creates the 5-band broadcast vocal EQ chain at an explicit sample rate.
    pub fn with_sample_rate(fs_hz: f64) -> Self {
        let q_butter = 1.0 / libm::sqrt(2.0);
        Self {
            stages: [
                BiquadSection::butterworth_hpf(80.0, fs_hz, q_butter),
                BiquadSection::low_shelf(140.0, fs_hz, 0.707, 2.5),
                BiquadSection::peaking_eq(320.0, fs_hz, 1.4, -3.5),
                BiquadSection::peaking_eq(4_500.0, fs_hz, 1.2, 3.0),
                BiquadSection::high_shelf(10_000.0, fs_hz, 0.707, 2.0),
            ],
        }
    }

    /// Processes a single audio sample through all 5 vocal EQ stages.
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let mut y = x;
        for sec in self.stages.iter_mut() {
            y = sec.process_sample(y);
        }
        y
    }

    /// Processes a frame in-place with zero heap allocations.
    #[inline]
    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        let _ftz = FtzGuard::enter();
        for sec in self.stages.iter_mut() {
            sec.process_in_place(samples);
        }
    }

    /// Resets and zeroizes all vocal EQ filter states.
    #[inline]
    pub fn reset(&mut self) {
        for sec in self.stages.iter_mut() {
            sec.reset();
        }
    }
}

impl Default for VocalEqChain {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Zeroize for VocalEqChain {
    #[inline]
    fn zeroize(&mut self) {
        for sec in self.stages.iter_mut() {
            sec.zeroize();
        }
    }
}

#[derive(Debug)]
enum FirHistory {
    Arena(ArenaF32Slice),
    Standalone(Box<[f32; BRICKWALL_FIR_RING_LEN]>),
}

impl FirHistory {
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [f32] {
        match self {
            Self::Arena(slice) => slice.as_mut_slice(),
            Self::Standalone(boxed) => boxed.as_mut_slice(),
        }
    }

    #[inline]
    fn volatile_zeroize(&mut self) {
        match self {
            Self::Arena(slice) => slice.volatile_zeroize(),
            Self::Standalone(boxed) => boxed.as_mut_slice().zeroize(),
        }
    }
}

#[derive(Debug)]
enum LpfStage {
    Butterworth([BiquadSection; 4]),
    BrickwallFir {
        history: FirHistory,
        write_idx: usize,
    },
}

/// Stage 1 anti-fingerprinting brickwall filter chain (`48,000 Hz` native):
/// - Sub-audible 2nd-order Butterworth HPF (`20.0 Hz`, `Q = 1/sqrt(2)`)
/// - Ultrasonic LPF: either 8th-order Butterworth IIR or linear-phase symmetric
///   127-tap Kaiser brickwall FIR (`simd::fir_convolve_64`)
/// - Optional 5-band broadcast [`VocalEqChain`] (`bypass_vocal_eq = false`)
#[derive(Debug)]
pub struct AntiFingerprintFilterChain {
    hpf: BiquadSection,
    lpf: LpfStage,
    vocal_eq: VocalEqChain,
    bypass_vocal_eq: bool,
}

impl AntiFingerprintFilterChain {
    /// Creates the exact `docs/ARCHITECTURE.md` Section 5.1.1 & 5.1.2 filter chain:
    /// - 2nd-order Butterworth HPF at `20.0 Hz`, `Q = 1 / sqrt(2)`
    /// - 8th-order Butterworth LPF at `20,000.0 Hz` using `BUTTERWORTH_8TH_Q`
    /// - Vocal EQ bypassed by default (`bypass_vocal_eq = true`)
    pub fn new() -> Self {
        Self::with_sample_rate(NATIVE_SAMPLE_RATE_HZ)
    }

    /// Creates the exact `docs/ARCHITECTURE.md` Section 5.1.1 & 5.1.2 filter chain at an
    /// explicit sample rate (intended for `48,000.0 Hz` native processing).
    pub fn with_sample_rate(fs_hz: f64) -> Self {
        let q_hpf = 1.0 / libm::sqrt(2.0);
        let hpf = BiquadSection::butterworth_hpf(HPF_CUTOFF_HZ, fs_hz, q_hpf);
        let lpf = LpfStage::Butterworth([
            BiquadSection::butterworth_lpf(LPF_CUTOFF_HZ, fs_hz, BUTTERWORTH_8TH_Q[0]),
            BiquadSection::butterworth_lpf(LPF_CUTOFF_HZ, fs_hz, BUTTERWORTH_8TH_Q[1]),
            BiquadSection::butterworth_lpf(LPF_CUTOFF_HZ, fs_hz, BUTTERWORTH_8TH_Q[2]),
            BiquadSection::butterworth_lpf(LPF_CUTOFF_HZ, fs_hz, BUTTERWORTH_8TH_Q[3]),
        ]);
        Self {
            hpf,
            lpf,
            vocal_eq: VocalEqChain::with_sample_rate(fs_hz),
            bypass_vocal_eq: true,
        }
    }

    /// Creates a linear-phase symmetric 127-tap ultrasonic brickwall FIR filter chain
    /// (zero-padded to 128 taps and executed via two `simd::fir_convolve_64` calls)
    /// achieving `< 0.05 dB` passband ripple up to `19.5 kHz`, flat FIR group delay,
    /// and `> 65.0 dB` attenuation at `>= 21.5 kHz`.
    ///
    /// When `history` is `Some`, uses the caller-supplied `ArenaF32Slice` (`len >= 256`).
    /// When `history` is `None`, pre-allocates a standalone 256-sample double-buffered ring.
    pub fn new_brickwall_fir(history: Option<ArenaF32Slice>) -> Result<Self, Error> {
        let fir_history = match history {
            Some(slice) => {
                if slice.len() < BRICKWALL_FIR_RING_LEN {
                    return Err(Error::InvalidArg);
                }
                FirHistory::Arena(slice)
            }
            None => FirHistory::Standalone(Box::new([0.0_f32; BRICKWALL_FIR_RING_LEN])),
        };
        let q_hpf = 1.0 / libm::sqrt(2.0);
        let hpf = BiquadSection::butterworth_hpf(HPF_CUTOFF_HZ, NATIVE_SAMPLE_RATE_HZ, q_hpf);
        Ok(Self {
            hpf,
            lpf: LpfStage::BrickwallFir {
                history: fir_history,
                write_idx: 0,
            },
            vocal_eq: VocalEqChain::new(),
            bypass_vocal_eq: true,
        })
    }

    /// Carves a 256-sample (`1 KiB`) 64-byte-aligned circular history region from `arena`
    /// and constructs a linear-phase ultrasonic brickwall FIR filter chain.
    pub fn new_brickwall_fir_in_arena(arena: &mut ArenaPool) -> Result<Self, Error> {
        let slice = arena.alloc_f32_region(BRICKWALL_FIR_RING_LEN)?;
        Self::new_brickwall_fir(Some(slice))
    }

    /// Constructs a standalone linear-phase ultrasonic brickwall FIR filter chain
    /// without an external [`ArenaPool`].
    pub fn new_brickwall_fir_standalone() -> Self {
        let q_hpf = 1.0 / libm::sqrt(2.0);
        let hpf = BiquadSection::butterworth_hpf(HPF_CUTOFF_HZ, NATIVE_SAMPLE_RATE_HZ, q_hpf);
        Self {
            hpf,
            lpf: LpfStage::BrickwallFir {
                history: FirHistory::Standalone(Box::new([0.0_f32; BRICKWALL_FIR_RING_LEN])),
                write_idx: 0,
            },
            vocal_eq: VocalEqChain::new(),
            bypass_vocal_eq: true,
        }
    }

    /// Configures whether the 5-band broadcast [`VocalEqChain`] is bypassed.
    #[inline]
    pub fn with_bypass_vocal_eq(mut self, bypass: bool) -> Self {
        self.bypass_vocal_eq = bypass;
        self
    }

    /// Updates `bypass_vocal_eq` in place without allocating.
    #[inline]
    pub fn set_bypass_vocal_eq(&mut self, bypass: bool) {
        self.bypass_vocal_eq = bypass;
    }

    /// Returns `true` if the 5-band broadcast [`VocalEqChain`] is currently bypassed.
    #[inline]
    pub const fn is_vocal_eq_bypassed(&self) -> bool {
        self.bypass_vocal_eq
    }

    /// Processes a single audio sample through HPF + LPF (+ Vocal EQ when enabled).
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let mut y = self.hpf.process_sample(x);
        y = match &mut self.lpf {
            LpfStage::Butterworth(secs) => {
                y = secs[0].process_sample(y);
                y = secs[1].process_sample(y);
                y = secs[2].process_sample(y);
                secs[3].process_sample(y)
            }
            LpfStage::BrickwallFir { history, write_idx } => {
                Self::process_fir_sample(history, write_idx, y + ANTI_DENORMAL_OFFSET)
            }
        };
        if !self.bypass_vocal_eq {
            y = self.vocal_eq.process_sample(y);
        }
        y
    }

    #[inline]
    fn process_fir_sample(history: &mut FirHistory, write_idx: &mut usize, sample: f32) -> f32 {
        let buf = history.as_mut_slice();
        let w = *write_idx;
        buf[w] = sample;
        buf[w + BRICKWALL_FIR_PADDED_TAPS] = sample;
        let next_w = (w + 1) & (BRICKWALL_FIR_PADDED_TAPS - 1);
        *write_idx = next_w;

        let lo = match <&[f32; 64]>::try_from(&buf[next_w..next_w + 64]) {
            Ok(s) => s,
            Err(_) => return 0.0,
        };
        let hi = match <&[f32; 64]>::try_from(&buf[next_w + 64..next_w + 128]) {
            Ok(s) => s,
            Err(_) => return 0.0,
        };
        crate::simd::fir_convolve_64(lo, &BRICKWALL_FIR_COEFFS_LO)
            + crate::simd::fir_convolve_64(hi, &BRICKWALL_FIR_COEFFS_HI)
    }

    /// Processes a frame in-place with zero heap allocations.
    #[inline]
    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        let _ftz = FtzGuard::enter();
        self.hpf.process_in_place(samples);
        match &mut self.lpf {
            LpfStage::Butterworth(secs) => {
                for sec in secs.iter_mut() {
                    sec.process_in_place(samples);
                }
            }
            LpfStage::BrickwallFir { history, write_idx } => {
                for s in samples.iter_mut() {
                    *s = Self::process_fir_sample(history, write_idx, *s + ANTI_DENORMAL_OFFSET);
                }
            }
        }
        if !self.bypass_vocal_eq {
            self.vocal_eq.process_in_place(samples);
        }
    }

    /// Resets and zeroizes all filter delay states.
    #[inline]
    pub fn reset(&mut self) {
        self.hpf.reset();
        match &mut self.lpf {
            LpfStage::Butterworth(secs) => {
                for sec in secs.iter_mut() {
                    sec.reset();
                }
            }
            LpfStage::BrickwallFir { history, write_idx } => {
                history.volatile_zeroize();
                *write_idx = 0;
            }
        }
        self.vocal_eq.reset();
    }
}

impl Default for AntiFingerprintFilterChain {
    fn default() -> Self {
        Self::new()
    }
}

impl Zeroize for AntiFingerprintFilterChain {
    #[inline]
    fn zeroize(&mut self) {
        self.reset();
    }
}

impl Drop for AntiFingerprintFilterChain {
    #[inline]
    fn drop(&mut self) {
        self.zeroize();
    }
}
