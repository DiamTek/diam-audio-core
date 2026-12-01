use alloc::boxed::Box;
use core::f64::consts::PI;
use zeroize::Zeroize;

use crate::Error;

/// Number of polyphase branches in the resampler filter bank.
pub const NUM_PHASES: usize = 256;

/// Number of FIR taps per polyphase branch (`256 * 64 = 16,384` `f32` = `64 KiB`).
pub const TAPS_PER_PHASE: usize = 64;

/// Kaiser window shape parameter (`docs/ARCHITECTURE.md` Section 5.5).
pub const KAISER_BETA: f64 = 8.5;

/// Nominal base normalized low-pass cutoff (relative to input sample rate).
pub const BASE_CUTOFF_NORM: f64 = 0.45;

/// Proportional gain for the SPSC clock-drift PI controller.
pub const DRIFT_KP: f64 = 1.5e-7;

/// Integral gain for the SPSC clock-drift PI controller.
pub const DRIFT_KI: f64 = 2.0e-10;

/// Maximum fractional clock-drift trim (`±500 ppm` = `±0.0005`).
pub const MAX_DRIFT_TRIM: f64 = 0.0005;

/// Anti-windup bound for the PI integrator (`MAX_DRIFT_TRIM / DRIFT_KI`).
const MAX_INTEGRAL_ERR: f64 = MAX_DRIFT_TRIM / DRIFT_KI;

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
    while k <= 24 {
        let kf = k as f64;
        term *= half_x_sq / (kf * kf);
        sum += term;
        k += 1;
    }
    sum
}

const fn fill_kaiser_table(table: &mut [[f32; TAPS_PER_PHASE]], cutoff_norm: f64, beta: f64) {
    let inv_i0_beta = 1.0 / const_bessel_i0(beta);
    let half_taps = (TAPS_PER_PHASE / 2) as f64; // 32.0
    let two_fc = 2.0 * cutoff_norm;

    let mut p = 0;
    while p < NUM_PHASES {
        let mu = (p as f64) / (NUM_PHASES as f64);
        let mut raw = [0.0_f64; TAPS_PER_PHASE];
        let mut sum = 0.0_f64;

        let mut k = 0;
        while k < TAPS_PER_PHASE {
            let d = 31.0 + mu - (k as f64);
            let ratio = d / half_taps;
            let rad_sq = 1.0 - ratio * ratio;
            let win = if rad_sq > 0.0 {
                const_bessel_i0(beta * const_sqrt(rad_sq)) * inv_i0_beta
            } else {
                inv_i0_beta
            };

            let sinc = if const_abs(d) < 1.0e-12 {
                two_fc
            } else {
                let arg = PI * two_fc * d;
                const_sin(arg) / (PI * d)
            };

            let coeff = sinc * win;
            raw[k] = coeff;
            sum += coeff;
            k += 1;
        }

        let inv_sum = 1.0 / sum;
        let mut k2 = 0;
        while k2 < TAPS_PER_PHASE {
            table[p][k2] = (raw[k2] * inv_sum) as f32;
            k2 += 1;
        }

        p += 1;
    }
}

const fn generate_kaiser_table(cutoff_norm: f64, beta: f64) -> [[f32; TAPS_PER_PHASE]; NUM_PHASES] {
    let mut table = [[0.0_f32; TAPS_PER_PHASE]; NUM_PHASES];
    fill_kaiser_table(&mut table, cutoff_norm, beta);
    table
}

/// Static `64 KiB` polyphase FIR coefficient table (`256` phases × `64` taps)
/// used directly for upsampling and 1:1 clock-drift resampling.
#[allow(long_running_const_eval)]
pub static UPSAMPLE_COEFF_TABLE: [[f32; TAPS_PER_PHASE]; NUM_PHASES] =
    generate_kaiser_table(BASE_CUTOFF_NORM, KAISER_BETA);

#[derive(Clone)]
enum CoeffTable {
    Static(&'static [[f32; TAPS_PER_PHASE]; NUM_PHASES]),
    Owned(Box<[[f32; TAPS_PER_PHASE]]>),
}

impl CoeffTable {
    #[inline]
    fn as_phases(&self) -> &[[f32; TAPS_PER_PHASE]] {
        match self {
            Self::Static(t) => t.as_slice(),
            Self::Owned(t) => t,
        }
    }
}

impl core::fmt::Debug for CoeffTable {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Static(_) => f.write_str("CoeffTable::Static(64KiB)"),
            Self::Owned(_) => f.write_str("CoeffTable::Owned(64KiB)"),
        }
    }
}

/// Stage 5 SIMD-accelerated 256-phase, 64-tap Kaiser-windowed polyphase resampler
/// with a PI clock-drift controller (`±500 ppm` trim).
#[derive(Debug, Clone)]
pub struct PolyphaseResampler {
    in_rate: u32,
    out_rate: u32,
    base_step: f64,
    phase: f64,
    drift_integral: f64,
    drift_trim: f64,
    write_idx: usize,
    /// Mirrored 64-sample circular delay line (`[0..64]` duplicated in `[64..128]`)
    /// so `&history[write_idx..write_idx + 64]` is always contiguous and safe.
    history: [f32; TAPS_PER_PHASE * 2],
    coeffs: CoeffTable,
}

impl PolyphaseResampler {
    /// Creates a new `PolyphaseResampler` converting from `in_rate` to `out_rate`.
    ///
    /// Returns [`Error::UnsupportedRate`] if either sample rate is not in
    /// [`crate::SUPPORTED_SAMPLE_RATES`].
    pub fn new(in_rate: u32, out_rate: u32) -> Result<Self, Error> {
        if !crate::SUPPORTED_SAMPLE_RATES.contains(&in_rate)
            || !crate::SUPPORTED_SAMPLE_RATES.contains(&out_rate)
        {
            return Err(Error::UnsupportedRate);
        }

        let coeffs = if in_rate <= out_rate {
            CoeffTable::Static(&UPSAMPLE_COEFF_TABLE)
        } else {
            let cutoff = BASE_CUTOFF_NORM * (out_rate as f64 / in_rate as f64);
            let mut boxed = alloc::vec![[0.0_f32; TAPS_PER_PHASE]; NUM_PHASES].into_boxed_slice();
            fill_kaiser_table(&mut boxed, cutoff, KAISER_BETA);
            CoeffTable::Owned(boxed)
        };

        Ok(Self {
            in_rate,
            out_rate,
            base_step: (in_rate as f64) / (out_rate as f64),
            phase: 0.0,
            drift_integral: 0.0,
            drift_trim: 0.0,
            write_idx: 0,
            history: [0.0_f32; TAPS_PER_PHASE * 2],
            coeffs,
        })
    }

    /// Returns the configured input sample rate (Hz).
    #[inline]
    pub const fn in_rate(&self) -> u32 {
        self.in_rate
    }

    /// Returns the configured output sample rate (Hz).
    #[inline]
    pub const fn out_rate(&self) -> u32 {
        self.out_rate
    }

    /// Returns the current fractional clock-drift trim in `[-0.0005, +0.0005]`.
    #[inline]
    pub const fn current_drift_trim(&self) -> f64 {
        self.drift_trim
    }

    /// Returns the current effective phase step `Delta_phi = (in_rate/out_rate) * (1 + trim)`.
    #[inline]
    pub fn current_step(&self) -> f64 {
        self.base_step * (1.0 + self.drift_trim)
    }

    /// Updates the PI clock-drift controller from SPSC ring buffer fill deviation
    /// `fill_error = fill_ema - 960.0`, clamping trim to `±500 ppm` (`±0.0005`).
    #[inline]
    pub fn update_drift(&mut self, fill_error: f32) {
        if !fill_error.is_finite() {
            return;
        }
        let e_n = fill_error as f64;
        self.drift_integral =
            (self.drift_integral + e_n).clamp(-MAX_INTEGRAL_ERR, MAX_INTEGRAL_ERR);
        let raw_trim = DRIFT_KP * e_n + DRIFT_KI * self.drift_integral;
        self.drift_trim = raw_trim.clamp(-MAX_DRIFT_TRIM, MAX_DRIFT_TRIM);
    }

    /// Returns a conservative upper bound on output samples produced for `input_len`
    /// input samples, accounting for maximum `+500 ppm` drift trim.
    #[inline]
    pub fn max_output_len(&self, input_len: usize) -> usize {
        let min_step = self.base_step * (1.0 - MAX_DRIFT_TRIM);
        let max_est = ((input_len as f64) / min_step) + 4.0;
        max_est as usize
    }

    /// Resamples `input` into `output` using SIMD 64-tap polyphase FIR convolution
    /// (`crate::simd::fir_convolve_64`), returning the number of output samples written.
    ///
    /// Executes with zero heap allocations, zero locks, and zero panics.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) -> usize {
        let out_cap = output.len();
        if out_cap == 0 {
            return 0;
        }
        let _ftz = crate::dsp::ftz::FtzGuard::enter();
        let step = self.current_step();
        let table = self.coeffs.as_phases();
        let mut out_idx = 0usize;

        for &sample in input {
            // Push sample into mirrored 64-tap circular history buffer.
            let w = self.write_idx;
            self.history[w] = sample;
            self.history[w + TAPS_PER_PHASE] = sample;
            self.write_idx = (w + 1) & (TAPS_PER_PHASE - 1);

            let win_start = self.write_idx;
            let hist_slice = match <&[f32; TAPS_PER_PHASE]>::try_from(
                &self.history[win_start..win_start + TAPS_PER_PHASE],
            ) {
                Ok(h) => h,
                Err(_) => return out_idx,
            };

            while self.phase < 1.0 && out_idx < out_cap {
                let phase_pos = self.phase * (NUM_PHASES as f64);
                let p0 = (phase_pos as usize).min(NUM_PHASES - 1);
                let alpha = (phase_pos - (p0 as f64)) as f32;

                let y0 = crate::simd::fir_convolve_64(hist_slice, &table[p0]);
                let y = if p0 + 1 < NUM_PHASES {
                    let y1 = crate::simd::fir_convolve_64(hist_slice, &table[p0 + 1]);
                    y0 + alpha * (y1 - y0)
                } else {
                    let y_prev = crate::simd::fir_convolve_64(hist_slice, &table[NUM_PHASES - 2]);
                    y0 + alpha * (y0 - y_prev)
                };

                output[out_idx] = y;
                out_idx += 1;
                self.phase += step;
            }

            if self.phase < 1.0 {
                return out_idx;
            }
            self.phase -= 1.0;
        }

        out_idx
    }

    /// Resets phase, PI integrator, and scrubs the delay line via `zeroize`.
    pub fn reset(&mut self) {
        self.phase = 0.0;
        self.drift_integral = 0.0;
        self.drift_trim = 0.0;
        self.write_idx = 0;
        self.history.zeroize();
    }
}

impl Zeroize for PolyphaseResampler {
    #[inline]
    fn zeroize(&mut self) {
        self.history.zeroize();
        self.phase.zeroize();
        self.drift_integral.zeroize();
        self.drift_trim.zeroize();
        self.write_idx = 0;
    }
}

impl Drop for PolyphaseResampler {
    #[inline]
    fn drop(&mut self) {
        self.zeroize();
    }
}
