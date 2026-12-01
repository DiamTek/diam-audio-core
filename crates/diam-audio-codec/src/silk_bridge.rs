use zeroize::Zeroize;

use crate::CodecError;
use crate::range_coder::{RangeDecoder, RangeEncoder};

/// LP prediction order for the 0–8 kHz SILK hybrid bridge.
pub const LPC_ORDER: usize = 10;

/// Maximum 16 kHz frame size (`20 ms` @ `16 kHz`).
pub const MAX_SILK_SAMPLES: usize = 320;

/// Maximum 48 kHz frame size (`20 ms` @ `48 kHz`).
const MAX_48K_SAMPLES: usize = 960;

/// 9-tap symmetric low-pass FIR (`~8 kHz` cutoff at `48 kHz`, sum = 1.0) for 3:1 decimation.
const DECIM_FIR: [f32; 9] = [
    -0.02_f32, 0.0_f32, 0.09_f32, 0.25_f32, 0.36_f32, 0.25_f32, 0.09_f32, 0.0_f32, -0.02_f32,
];

/// Converts quantized reflection coefficients `k[0..10]` into stable LP predictor
/// coefficients `a[0..10]` via Levinson step-up recursion (`A(z) = 1 + sum a[i] z^-(i+1)`).
fn refl_to_lpc(k: &[f32; LPC_ORDER], a: &mut [f32; LPC_ORDER]) {
    let mut prev = [0.0_f32; LPC_ORDER];
    for i in 0..LPC_ORDER {
        let ki = k[i].clamp(-0.98_f32, 0.98_f32);
        a[i] = ki;
        for j in 0..i {
            a[j] = prev[j] + ki * prev[i - 1 - j];
        }
        prev[..=i].copy_from_slice(&a[..=i]);
    }
}

/// Computes autocorrelation `r[0..=10]` and order-10 Levinson-Durbin reflection coefficients `k`.
fn levinson_durbin_refl(x: &[f32], k_out: &mut [f32; LPC_ORDER]) {
    let mut r = [0.0_f32; LPC_ORDER + 1];
    let n = x.len();
    for lag in 0..=LPC_ORDER {
        let mut acc = 0.0_f32;
        for i in lag..n {
            acc += x[i] * x[i - lag];
        }
        r[lag] = acc;
    }
    // White-noise stabilization floor
    r[0] = r[0] * 1.000_5_f32 + 1.0e-8_f32;

    let mut a = [0.0_f32; LPC_ORDER];
    let mut a_prev = [0.0_f32; LPC_ORDER];
    let mut err = r[0];

    for i in 0..LPC_ORDER {
        let mut sum = r[i + 1];
        for j in 0..i {
            sum += a_prev[j] * r[i - j];
        }
        let ki = if err > 1.0e-12_f32 {
            (-sum / err).clamp(-0.98_f32, 0.98_f32)
        } else {
            0.0_f32
        };
        k_out[i] = ki;
        a[i] = ki;
        for j in 0..i {
            a[j] = a_prev[j] + ki * a_prev[i - 1 - j];
        }
        a_prev[..=i].copy_from_slice(&a[..=i]);
        err *= 1.0_f32 - ki * ki;
        if err <= 1.0e-12_f32 {
            for rem in k_out[i + 1..].iter_mut() {
                *rem = 0.0;
            }
            break;
        }
    }
}

#[inline]
const fn silk_params_for_bits(max_bits: u32) -> (usize, u32) {
    if max_bits < 32 {
        (0, 16)
    } else if max_bits < 54 {
        (2, 16)
    } else if max_bits < 84 {
        (6, 32)
    } else {
        (LPC_ORDER, 64)
    }
}

/// Pre-allocated Hybrid low-band (0–8 kHz) LP encoder (`10 ms` / `20 ms`, zero RT allocations).
pub struct SilkBridgeEncoder {
    samples_16k: usize,
    decim_hist: [f32; 8],
    ana_mem: [f32; LPC_ORDER],
    buf_16k: [f32; MAX_SILK_SAMPLES],
    residual: [f32; MAX_SILK_SAMPLES],
    k_refl: [f32; LPC_ORDER],
    a_lpc: [f32; LPC_ORDER],
}

impl SilkBridgeEncoder {
    /// Constructs a pre-allocated `SilkBridgeEncoder` for `frame_ms` (`10` or `20`).
    pub fn new(frame_ms: u8) -> Result<Self, CodecError> {
        if frame_ms != 10 && frame_ms != 20 {
            return Err(CodecError::InvalidConfig);
        }
        let samples_16k = if frame_ms == 20 { 320 } else { 160 };
        Ok(Self {
            samples_16k,
            decim_hist: [0.0_f32; 8],
            ana_mem: [0.0_f32; LPC_ORDER],
            buf_16k: [0.0_f32; MAX_SILK_SAMPLES],
            residual: [0.0_f32; MAX_SILK_SAMPLES],
            k_refl: [0.0_f32; LPC_ORDER],
            a_lpc: [0.0_f32; LPC_ORDER],
        })
    }

    /// Decimates 48 kHz `pcm_48k` to 16 kHz, performs order-10 Levinson-Durbin LP analysis,
    /// and writes quantized LP coefficients, subframe gains, and excitation into `enc`.
    pub fn encode_lowband(
        &mut self,
        pcm_48k: &[f32],
        enc: &mut RangeEncoder<'_>,
        max_bits: u32,
    ) -> Result<(), CodecError> {
        let n16 = self.samples_16k;
        let n48 = n16 * 3;
        if pcm_48k.len() != n48 || n48 > MAX_48K_SAMPLES {
            return Err(CodecError::InvalidConfig);
        }

        // 3:1 low-pass decimation with persistent 8-sample history.
        let mut padded = [0.0_f32; MAX_48K_SAMPLES + 8];
        padded[..8].copy_from_slice(&self.decim_hist);
        padded[8..8 + n48].copy_from_slice(pcm_48k);
        self.decim_hist.copy_from_slice(&pcm_48k[n48 - 8..n48]);

        for (i, dst) in self.buf_16k.iter_mut().enumerate().take(n16) {
            let base = i * 3;
            let mut acc = 0.0_f32;
            for (t, &c) in DECIM_FIR.iter().enumerate() {
                let s = padded[base + t];
                acc += if s.is_finite() { s } else { 0.0_f32 } * c;
            }
            *dst = acc;
        }
        padded.zeroize();

        // Adapt LPC order & gain resolution to bit budget so tiny packets never overflow.
        let (lpc_order, gain_levels) = silk_params_for_bits(max_bits);

        // Order-10 Levinson-Durbin reflection analysis
        levinson_durbin_refl(&self.buf_16k[..n16], &mut self.k_refl);
        for k_val in self.k_refl[lpc_order..].iter_mut() {
            *k_val = 0.0_f32;
        }

        // Quantize and encode reflection coefficients (5 bits = 32 levels each)
        for k_val in self.k_refl.iter_mut().take(lpc_order) {
            let q = (((*k_val + 0.98_f32) / 1.96_f32) * 31.0_f32 + 0.5_f32) as u32;
            let q = q.min(31);
            enc.encode_uint(q, 32);
            *k_val = (q as f32 / 31.0_f32) * 1.96_f32 - 0.98_f32;
        }
        refl_to_lpc(&self.k_refl, &mut self.a_lpc);

        // LP analysis filter to compute prediction residual
        let mut mem = self.ana_mem;
        for i in 0..n16 {
            let x = self.buf_16k[i];
            let mut pred = 0.0_f32;
            for j in 0..lpc_order {
                pred += self.a_lpc[j] * mem[j];
            }
            self.residual[i] = x - pred;
            for j in (1..LPC_ORDER).rev() {
                mem[j] = mem[j - 1];
            }
            mem[0] = x;
        }
        self.ana_mem = mem;

        // Encode 4 subframes: RMS gain + sign-shaped excitation
        let sub_len = n16 / 4;
        let max_qg = (gain_levels - 1) as f32;
        for sf in 0..4 {
            let start = sf * sub_len;
            let sub = &self.residual[start..start + sub_len];
            let mut sum_sq = 0.0_f32;
            for &v in sub.iter() {
                sum_sq += v * v;
            }
            let rms = libm::sqrtf(sum_sq / (sub_len as f32) + 1.0e-12_f32);
            let log2_g = libm::log2f(rms).clamp(-20.0_f32, 2.0_f32);
            let qg = (((log2_g + 20.0_f32) / 22.0_f32) * max_qg + 0.5_f32) as u32;
            let qg = qg.min(gain_levels - 1);
            enc.encode_uint(qg, gain_levels);
        }

        // Excitation signs within remaining bit budget (stride determined deterministically)
        let rem_bits = max_bits.saturating_sub(enc.tell_bits());
        let stride = if rem_bits >= n16 as u32 {
            1
        } else if rem_bits >= (n16 / 2) as u32 {
            2
        } else {
            4
        };
        let mut idx = 0usize;
        while idx < n16 && enc.tell_bits() + 2 <= max_bits {
            let bit = if self.residual[idx] >= 0.0 { 1 } else { 0 };
            enc.encode_bits(bit, 1);
            idx += stride;
        }

        self.scrub_scratch();
        Ok(())
    }

    #[inline]
    fn scrub_scratch(&mut self) {
        self.buf_16k.zeroize();
        self.residual.zeroize();
        self.k_refl.zeroize();
        self.a_lpc.zeroize();
    }

    /// Resets decimation & LP analysis filter state without reallocating.
    pub fn reset(&mut self) {
        self.decim_hist.zeroize();
        self.ana_mem.zeroize();
        self.scrub_scratch();
    }
}

impl Zeroize for SilkBridgeEncoder {
    fn zeroize(&mut self) {
        self.reset();
    }
}

impl Drop for SilkBridgeEncoder {
    fn drop(&mut self) {
        self.zeroize();
    }
}

/// Pre-allocated Hybrid low-band (0–8 kHz) LP decoder (`10 ms` / `20 ms`, zero RT allocations).
pub struct SilkBridgeDecoder {
    samples_16k: usize,
    syn_mem: [f32; LPC_ORDER],
    last_16k_sample: f32,
    buf_16k: [f32; MAX_SILK_SAMPLES],
    residual: [f32; MAX_SILK_SAMPLES],
    k_refl: [f32; LPC_ORDER],
    a_lpc: [f32; LPC_ORDER],
    last_gains: [f32; 4],
}

impl SilkBridgeDecoder {
    /// Constructs a pre-allocated `SilkBridgeDecoder` for `frame_ms` (`10` or `20`).
    pub fn new(frame_ms: u8) -> Result<Self, CodecError> {
        if frame_ms != 10 && frame_ms != 20 {
            return Err(CodecError::InvalidConfig);
        }
        let samples_16k = if frame_ms == 20 { 320 } else { 160 };
        Ok(Self {
            samples_16k,
            syn_mem: [0.0_f32; LPC_ORDER],
            last_16k_sample: 0.0_f32,
            buf_16k: [0.0_f32; MAX_SILK_SAMPLES],
            residual: [0.0_f32; MAX_SILK_SAMPLES],
            k_refl: [0.0_f32; LPC_ORDER],
            a_lpc: [0.0_f32; LPC_ORDER],
            last_gains: [0.0_f32; 4],
        })
    }

    /// Decodes LP parameters and excitation from `dec` and synthesizes 48 kHz `out_48k`.
    pub fn decode_lowband(
        &mut self,
        dec: &mut RangeDecoder<'_>,
        out_48k: &mut [f32],
        max_bits: u32,
    ) -> Result<(), CodecError> {
        let n16 = self.samples_16k;
        let n48 = n16 * 3;
        if out_48k.len() != n48 {
            return Err(CodecError::BufferTooSmall);
        }

        let (lpc_order, gain_levels) = silk_params_for_bits(max_bits);
        for k_val in self.k_refl.iter_mut().take(lpc_order) {
            let q = dec.decode_uint(32);
            *k_val = (q as f32 / 31.0_f32) * 1.96_f32 - 0.98_f32;
        }
        for k_val in self.k_refl[lpc_order..].iter_mut() {
            *k_val = 0.0_f32;
        }
        refl_to_lpc(&self.k_refl, &mut self.a_lpc);

        let sub_len = n16 / 4;
        let max_qg = (gain_levels - 1) as f32;
        for gain_slot in &mut self.last_gains {
            let qg = dec.decode_uint(gain_levels);
            let log2_g = (qg as f32 / max_qg) * 22.0_f32 - 20.0_f32;
            *gain_slot = if qg == 0 { 0.0 } else { libm::exp2f(log2_g) };
        }

        self.residual[..n16].fill(0.0_f32);
        let rem_bits = max_bits.saturating_sub(dec.tell_bits());
        let stride = if rem_bits >= n16 as u32 {
            1
        } else if rem_bits >= (n16 / 2) as u32 {
            2
        } else {
            4
        };
        let stride_gain = libm::sqrtf(stride as f32);
        let mut idx = 0usize;
        while idx < n16 && dec.tell_bits() + 2 <= max_bits {
            let bit = dec.decode_bits(1);
            let sf = idx / sub_len;
            let gain = self.last_gains[sf] * stride_gain;
            let s = if bit != 0 { 1.0_f32 } else { -1.0_f32 };
            self.residual[idx] = s * gain;
            idx += stride;
        }

        // Order-10 IIR LP synthesis filter: y[n] = e[n] - sum a[j]*y[n-j-1]
        let mut mem = self.syn_mem;
        for i in 0..n16 {
            let mut pred = 0.0_f32;
            for j in 0..lpc_order {
                pred += self.a_lpc[j] * mem[j];
            }
            let y = (self.residual[i] - pred).clamp(-2.0_f32, 2.0_f32);
            self.buf_16k[i] = y;
            for j in (1..LPC_ORDER).rev() {
                mem[j] = mem[j - 1];
            }
            mem[0] = y;
        }
        self.syn_mem = mem;

        // 1:3 linear interpolation upsampling to 48 kHz
        let mut prev = self.last_16k_sample;
        for (i, &cur) in self.buf_16k.iter().enumerate().take(n16) {
            let base = i * 3;
            out_48k[base] = prev * (2.0_f32 / 3.0_f32) + cur * (1.0_f32 / 3.0_f32);
            out_48k[base + 1] = prev * (1.0_f32 / 3.0_f32) + cur * (2.0_f32 / 3.0_f32);
            out_48k[base + 2] = cur;
            prev = cur;
        }
        self.last_16k_sample = prev;

        self.scrub_scratch();
        Ok(())
    }

    /// Generates smooth 48 kHz PLC decay for the low band when a packet is lost.
    pub fn decode_plc(&mut self, out_48k: &mut [f32]) -> Result<(), CodecError> {
        let n16 = self.samples_16k;
        let n48 = n16 * 3;
        if out_48k.len() != n48 {
            return Err(CodecError::BufferTooSmall);
        }

        for gain_slot in &mut self.last_gains {
            *gain_slot *= 0.707_106_77_f32;
        }
        let mut mem = self.syn_mem;
        let mut sign = 1.0_f32;
        let sub_len = n16 / 4;
        for i in 0..n16 {
            let mut pred = 0.0_f32;
            for j in 0..LPC_ORDER {
                pred += self.a_lpc[j] * mem[j];
            }
            // Gently excite with decaying frame gain every 4 samples with alternating sign
            let exc = if (i & 3) == 0 {
                sign = -sign;
                self.last_gains[i / sub_len] * 0.35_f32 * sign
            } else {
                0.0_f32
            };
            let y = (exc - 0.94_f32 * pred).clamp(-2.0_f32, 2.0_f32);
            self.buf_16k[i] = y;
            for j in (1..LPC_ORDER).rev() {
                mem[j] = mem[j - 1];
            }
            mem[0] = y;
        }
        self.syn_mem = mem;

        let mut prev = self.last_16k_sample;
        for (i, &cur) in self.buf_16k.iter().enumerate().take(n16) {
            let base = i * 3;
            out_48k[base] = prev * (2.0_f32 / 3.0_f32) + cur * (1.0_f32 / 3.0_f32);
            out_48k[base + 1] = prev * (1.0_f32 / 3.0_f32) + cur * (2.0_f32 / 3.0_f32);
            out_48k[base + 2] = cur;
            prev = cur;
        }
        self.last_16k_sample = prev;
        self.scrub_scratch();
        Ok(())
    }

    #[inline]
    fn scrub_scratch(&mut self) {
        self.buf_16k.zeroize();
        self.residual.zeroize();
        self.k_refl.zeroize();
    }

    /// Resets synthesis state without reallocating.
    pub fn reset(&mut self) {
        self.syn_mem.zeroize();
        self.last_16k_sample.zeroize();
        self.a_lpc.zeroize();
        self.last_gains.zeroize();
        self.scrub_scratch();
    }
}

impl Zeroize for SilkBridgeDecoder {
    fn zeroize(&mut self) {
        self.reset();
    }
}

impl Drop for SilkBridgeDecoder {
    fn drop(&mut self) {
        self.zeroize();
    }
}
