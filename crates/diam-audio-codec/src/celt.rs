use core::f32::consts::FRAC_PI_2;
use zeroize::Zeroize;

use crate::mdct::MdctProcessor;
use crate::range_coder::{ilog_u32, RangeDecoder, RangeEncoder};
use crate::CodecError;

/// Number of Fullband CELT frequency bands (`20 Hz` to `20,000 Hz`).
pub const NUM_EBANDS: usize = 21;

/// Maximum MDCT frame size supported (`20 ms` @ `48 kHz`).
pub const MAX_FRAME_SAMPLES: usize = 960;

/// RFC 6716 Table 55 Fullband eBand boundaries in 5 ms units (`200 Hz` per unit).
pub const EBAND5MS: [usize; NUM_EBANDS + 1] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100,
];

/// Perceptual bit-allocation priority bias per band (favoring 0..4 kHz speech formants).
const BAND_PRIORITY: [i32; NUM_EBANDS] = [
    10, 10, 10, 10, 9, 9, 9, 9, 8, 8, 7, 7, 6, 6, 5, 4, 3, 2, 2, 1, 1,
];

const MAX_PVQ_DIM: usize = 8;
const MAX_PVQ_PULSES: usize = 24;

const fn build_pvq_table() -> [[u32; MAX_PVQ_PULSES + 1]; MAX_PVQ_DIM + 1] {
    let mut t = [[0_u32; MAX_PVQ_PULSES + 1]; MAX_PVQ_DIM + 1];
    let mut k = 0;
    while k <= MAX_PVQ_DIM {
        t[k][0] = 1;
        k += 1;
    }
    let mut p = 1;
    while p <= MAX_PVQ_PULSES {
        t[1][p] = 2;
        p += 1;
    }
    let mut kk = 2;
    while kk <= MAX_PVQ_DIM {
        let mut pp = 1;
        while pp <= MAX_PVQ_PULSES {
            t[kk][pp] = t[kk - 1][pp] + t[kk][pp - 1] + t[kk - 1][pp - 1];
            pp += 1;
        }
        kk += 1;
    }
    t
}

/// Precomputed PVQ codebook sizes `V(K, P)` for `K <= 8`, `P <= 24`.
/// Max entry is `V(8, 24) = 2,063,115,392 < 2^31`.
pub const PVQ_V: [[u32; MAX_PVQ_PULSES + 1]; MAX_PVQ_DIM + 1] = build_pvq_table();

/// Greedy RFC 6716 `alg_quant`-style PVQ pulse search on `x[..k]`.
pub fn pvq_search(x: &[f32], k: usize, pulses: usize, y: &mut [i32]) {
    for v in y[..k].iter_mut() {
        *v = 0;
    }
    if k == 0 || pulses == 0 {
        return;
    }

    let mut l1 = 0.0_f32;
    for &v in x[..k].iter() {
        if v.is_finite() {
            l1 += libm::fabsf(v);
        }
    }
    if !l1.is_finite() || l1 < 1.0e-12_f32 {
        y[0] = pulses as i32;
        return;
    }

    let mut used = 0usize;
    let mut xy = 0.0_f32;
    let mut yy = 0.0_f32;

    // Conservative initial L1 projection (`trunc` + tiny safety margin guarantees `used <= pulses`).
    let scale = (pulses as f32) / (l1 * (1.0_f32 + 1.0e-5_f32) + 1.0e-12_f32);
    for i in 0..k {
        let xi = if x[i].is_finite() { x[i] } else { 0.0_f32 };
        let q = (xi * scale) as i32;
        y[i] = q;
        used += q.unsigned_abs() as usize;
        xy += xi * (q as f32);
        yy += (q * q) as f32;
    }

    // Defensive guard against any rare float rounding excess.
    while used > pulses {
        for yi in y[..k].iter_mut() {
            if used <= pulses {
                break;
            }
            if *yi > 0 {
                *yi -= 1;
                used -= 1;
            } else if *yi < 0 {
                *yi += 1;
                used -= 1;
            }
        }
    }

    // Greedily assign remaining pulses to maximize cosine similarity `(x.y)^2 / (y.y)`.
    while used < pulses {
        let mut best_i = 0usize;
        let mut best_sign = if x[0] < 0.0 { -1_i32 } else { 1_i32 };
        let mut best_num = -1.0_f32;
        let mut best_den = 1.0_f32;

        for i in 0..k {
            let xi = if x[i].is_finite() { x[i] } else { 0.0_f32 };
            let sign = if xi < 0.0 { -1_i32 } else { 1_i32 };
            let cur_y = y[i];
            let new_xy = xy + (sign as f32) * xi;
            let new_yy = yy + 2.0_f32 * ((cur_y * sign) as f32) + 1.0_f32;
            let num = new_xy * new_xy;
            if i == 0 || num * best_den > best_num * new_yy {
                best_i = i;
                best_sign = sign;
                best_num = num;
                best_den = new_yy;
            }
        }

        let old_y = y[best_i];
        y[best_i] = old_y + best_sign;
        let x_best = if x[best_i].is_finite() { x[best_i] } else { 0.0_f32 };
        xy += (best_sign as f32) * x_best;
        yy += 2.0_f32 * ((old_y * best_sign) as f32) + 1.0_f32;
        used += 1;
    }
}

/// Encodes integer pulse vector `y[..k]` (`sum |y| == p`) into `[0, PVQ_V[k][p])`.
pub fn cwrsi(y: &[i32], k: usize, p: usize) -> u32 {
    let mut idx = 0_u32;
    let mut p_rem = p;
    for (i, &yi) in y.iter().enumerate().take(k) {
        if p_rem == 0 {
            break;
        }
        let rem_k = k - 1 - i;
        let s = yi.unsigned_abs() as usize;
        if s > 0 {
            idx += PVQ_V[rem_k][p_rem];
            let mut m = 1usize;
            while m < s {
                idx += 2 * PVQ_V[rem_k][p_rem - m];
                m += 1;
            }
            if yi < 0 {
                idx += PVQ_V[rem_k][p_rem - s];
            }
            p_rem -= s;
        }
    }
    idx
}

/// Decodes PVQ index `idx` in `[0, PVQ_V[k][p])` back into integer pulse vector `y[..k]`.
pub fn icwrs(k: usize, p: usize, mut idx: u32, y: &mut [i32]) {
    let mut p_rem = p;
    for (i, dst) in y.iter_mut().enumerate().take(k) {
        if p_rem == 0 {
            *dst = 0;
            continue;
        }
        let rem_k = k - 1 - i;
        let v_zero = PVQ_V[rem_k][p_rem];
        if idx < v_zero {
            *dst = 0;
            continue;
        }
        idx -= v_zero;
        let mut s = 1usize;
        while s < p_rem {
            let block = 2 * PVQ_V[rem_k][p_rem - s];
            if idx < block {
                break;
            }
            idx -= block;
            s += 1;
        }
        let half = PVQ_V[rem_k][p_rem - s];
        if idx < half {
            *dst = s as i32;
        } else {
            idx -= half;
            *dst = -(s as i32);
        }
        p_rem -= s;
    }
}

#[inline]
fn normalize_pvq_to_f32(y: &[i32], out: &mut [f32]) {
    let mut sum_sq = 0.0_f32;
    for &v in y.iter() {
        let vf = v as f32;
        sum_sq += vf * vf;
    }
    if sum_sq <= 0.0 {
        for v in out.iter_mut() {
            *v = 0.0;
        }
        return;
    }
    let inv = 1.0_f32 / libm::sqrtf(sum_sq);
    for (o, &v) in out.iter_mut().zip(y.iter()) {
        *o = (v as f32) * inv;
    }
}

#[inline]
fn normalize_unit_l2(x: &mut [f32]) -> f32 {
    let mut sum_sq = 0.0_f32;
    for &v in x.iter() {
        if v.is_finite() {
            sum_sq += v * v;
        }
    }
    if !sum_sq.is_finite() || sum_sq <= 1.0e-16_f32 {
        for v in x.iter_mut() {
            *v = 0.0;
        }
        return 0.0;
    }
    let norm = libm::sqrtf(sum_sq);
    let inv = 1.0_f32 / norm;
    for v in x.iter_mut() {
        *v = if v.is_finite() { *v * inv } else { 0.0_f32 };
    }
    norm
}

#[inline]
fn compute_pulses_for_bits(k: usize, bits_avail: u32) -> usize {
    if k == 0 || k > MAX_PVQ_DIM || bits_avail < 2 {
        return 0;
    }
    let mut best_p = 0usize;
    let mut p = 1usize;
    while p <= MAX_PVQ_PULSES {
        let v = PVQ_V[k][p];
        let req_bits = if v <= 1 { 0 } else { ilog_u32(v - 1) };
        if req_bits <= bits_avail {
            best_p = p;
            p += 1;
        } else {
            break;
        }
    }
    best_p
}

/// Deterministic bit allocation across all 21 bands driven purely by decoded `coarse_q`
/// and `rem_bits` so encoder and decoder compute the exact same allocation.
fn allocate_band_bits(
    coarse_q: &[i32; NUM_EBANDS],
    rem_bits: u32,
    fine_bits: &mut [u32; NUM_EBANDS],
    pvq_bits: &mut [u32; NUM_EBANDS],
    lm_scale: usize,
) {
    fine_bits.fill(0);
    pvq_bits.fill(0);
    if rem_bits < 8 {
        return;
    }

    let mut weights = [0_i32; NUM_EBANDS];
    let mut weight_sum = 0_i32;
    let mut max_q = -24_i32;
    for &q in coarse_q.iter() {
        if q > max_q {
            max_q = q;
        }
    }

    for b in 0..NUM_EBANDS {
        if coarse_q[b] <= -22 || coarse_q[b] < max_q - 16 {
            continue;
        }
        let w = ((coarse_q[b] + 22).max(1) * 2 + BAND_PRIORITY[b]).max(1);
        weights[b] = w;
        weight_sum += w;
    }

    if weight_sum <= 0 {
        return;
    }

    // First distribute fine energy bits (up to 3 bits per active band, capped at 1/3 of rem_bits).
    let mut bits_left = rem_bits;
    let max_fine_budget = rem_bits / 3;
    let mut fine_used = 0_u32;
    for b in 0..NUM_EBANDS {
        if weights[b] == 0 {
            continue;
        }
        let target_fine = if b < 14 { 3 } else { 2 };
        if fine_used + target_fine <= max_fine_budget {
            fine_bits[b] = target_fine;
            fine_used += target_fine;
            bits_left -= target_fine;
        }
    }

    // Distribute remaining bits proportionally to active bands for PVQ shapes.
    let mut allocated = 0_u32;
    for b in 0..NUM_EBANDS {
        if weights[b] == 0 {
            continue;
        }
        let width = (EBAND5MS[b + 1] - EBAND5MS[b]) * lm_scale;
        let max_band_bits = (width as u32) * 7;
        let share = ((bits_left as i64 * weights[b] as i64) / weight_sum as i64) as u32;
        let clamped = share.min(max_band_bits);
        pvq_bits[b] = clamped;
        allocated += clamped;
    }

    // Waterfill leftover bits into highest-priority active bands.
    let mut extra = bits_left.saturating_sub(allocated);
    let mut b = 0usize;
    while extra > 0 && b < NUM_EBANDS {
        if weights[b] > 0 {
            let width = (EBAND5MS[b + 1] - EBAND5MS[b]) * lm_scale;
            let cap = (width as u32) * 7;
            if pvq_bits[b] < cap {
                let add = extra.min(6).min(cap - pvq_bits[b]);
                pvq_bits[b] += add;
                extra -= add;
            }
        }
        b += 1;
    }

    // Upgrade fine energy precision up to 7 bits/band when surplus bits remain (great for tonal signals).
    if extra > 0 {
        for pass in 0..4 {
            let _ = pass;
            for b in 0..NUM_EBANDS {
                if extra == 0 {
                    break;
                }
                if weights[b] > 0 && fine_bits[b] < 7 {
                    fine_bits[b] += 1;
                    extra -= 1;
                }
            }
        }
    }
}

#[inline]
fn fold_unit_band(dst: &mut [f32], full_spectrum: &[f32], start_bin: usize, seed: u32) {
    let k = dst.len();
    if k == 0 {
        return;
    }
    let mut copied = false;
    if start_bin >= k {
        let src_start = (start_bin / 2).min(start_bin - k);
        dst.copy_from_slice(&full_spectrum[src_start..src_start + k]);
        if normalize_unit_l2(dst) > 0.0 {
            copied = true;
        }
    }
    if !copied {
        let mut s = seed ^ 0x9E37_79B9;
        for v in dst.iter_mut() {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            *v = if (s & 1) == 0 { 1.0 } else { -1.0 };
        }
        normalize_unit_l2(dst);
    }
}

fn quant_band_encode(
    enc: &mut RangeEncoder<'_>,
    x: &mut [f32],
    full_spectrum: &[f32],
    start_bin: usize,
    bits_avail: u32,
    pvq_scratch: &mut [i32; MAX_PVQ_DIM],
) {
    let k = x.len();
    if k == 0 {
        return;
    }
    if k <= MAX_PVQ_DIM {
        let pulses = compute_pulses_for_bits(k, bits_avail);
        if pulses == 0 {
            fold_unit_band(x, full_spectrum, start_bin, start_bin as u32);
            return;
        }
        pvq_search(x, k, pulses, &mut pvq_scratch[..k]);
        let idx = cwrsi(&pvq_scratch[..k], k, pulses);
        enc.encode_uint(idx, PVQ_V[k][pulses]);
        normalize_pvq_to_f32(&pvq_scratch[..k], x);
        return;
    }

    if bits_avail < 6 {
        fold_unit_band(x, full_spectrum, start_bin, start_bin as u32);
        return;
    }

    let k1 = k / 2;
    let (left, right) = x.split_at_mut(k1);
    let n1 = normalize_unit_l2(left);
    let n2 = normalize_unit_l2(right);

    let theta = if n1 == 0.0 && n2 == 0.0 {
        0.0_f32
    } else {
        libm::atan2f(n2, n1).clamp(0.0, FRAC_PI_2)
    };

    let n_theta = if bits_avail >= 16 { 16_u32 } else { 8_u32 };
    let max_idx = n_theta - 1;
    let qtheta = ((theta / FRAC_PI_2) * (max_idx as f32) + 0.5_f32) as u32;
    let qtheta = qtheta.min(max_idx);
    enc.encode_uint(qtheta, n_theta);

    let theta_hat = (qtheta as f32) * (FRAC_PI_2 / (max_idx as f32));
    let cos_t = libm::cosf(theta_hat);
    let sin_t = libm::sinf(theta_hat);

    let theta_bits = ilog_u32(max_idx);
    let rem = bits_avail.saturating_sub(theta_bits);
    let bits1 = ((rem as f32) * (cos_t * cos_t) + 0.5_f32) as u32;
    let bits1 = bits1.min(rem);
    let bits2 = rem - bits1;

    if qtheta > 0 && qtheta < max_idx {
        quant_band_encode(enc, left, full_spectrum, start_bin, bits1, pvq_scratch);
        quant_band_encode(enc, right, full_spectrum, start_bin + k1, bits2, pvq_scratch);
    } else if qtheta == 0 {
        quant_band_encode(enc, left, full_spectrum, start_bin, rem, pvq_scratch);
        for v in right.iter_mut() {
            *v = 0.0;
        }
    } else {
        for v in left.iter_mut() {
            *v = 0.0;
        }
        quant_band_encode(enc, right, full_spectrum, start_bin + k1, rem, pvq_scratch);
    }

    for v in left.iter_mut() {
        *v *= cos_t;
    }
    for v in right.iter_mut() {
        *v *= sin_t;
    }
}

fn quant_band_decode(
    dec: &mut RangeDecoder<'_>,
    out: &mut [f32],
    full_spectrum: &[f32],
    start_bin: usize,
    bits_avail: u32,
    pvq_scratch: &mut [i32; MAX_PVQ_DIM],
) {
    let k = out.len();
    if k == 0 {
        return;
    }
    if k <= MAX_PVQ_DIM {
        let pulses = compute_pulses_for_bits(k, bits_avail);
        if pulses == 0 {
            fold_unit_band(out, full_spectrum, start_bin, start_bin as u32);
            return;
        }
        let idx = dec.decode_uint(PVQ_V[k][pulses]);
        icwrs(k, pulses, idx, &mut pvq_scratch[..k]);
        normalize_pvq_to_f32(&pvq_scratch[..k], out);
        return;
    }

    if bits_avail < 6 {
        fold_unit_band(out, full_spectrum, start_bin, start_bin as u32);
        return;
    }

    let k1 = k / 2;
    let n_theta = if bits_avail >= 16 { 16_u32 } else { 8_u32 };
    let max_idx = n_theta - 1;
    let qtheta = dec.decode_uint(n_theta);

    let theta_hat = (qtheta as f32) * (FRAC_PI_2 / (max_idx as f32));
    let cos_t = libm::cosf(theta_hat);
    let sin_t = libm::sinf(theta_hat);

    let theta_bits = ilog_u32(max_idx);
    let rem = bits_avail.saturating_sub(theta_bits);
    let bits1 = ((rem as f32) * (cos_t * cos_t) + 0.5_f32) as u32;
    let bits1 = bits1.min(rem);
    let bits2 = rem - bits1;

    let (left_slice, right_slice) = out.split_at_mut(k1);

    if qtheta > 0 && qtheta < max_idx {
        quant_band_decode(dec, left_slice, full_spectrum, start_bin, bits1, pvq_scratch);
        quant_band_decode(
            dec,
            right_slice,
            full_spectrum,
            start_bin + k1,
            bits2,
            pvq_scratch,
        );
    } else if qtheta == 0 {
        quant_band_decode(dec, left_slice, full_spectrum, start_bin, rem, pvq_scratch);
        for v in right_slice.iter_mut() {
            *v = 0.0;
        }
    } else {
        for v in left_slice.iter_mut() {
            *v = 0.0;
        }
        quant_band_decode(
            dec,
            right_slice,
            full_spectrum,
            start_bin + k1,
            rem,
            pvq_scratch,
        );
    }

    for v in left_slice.iter_mut() {
        *v *= cos_t;
    }
    for v in right_slice.iter_mut() {
        *v *= sin_t;
    }
}

/// 48 kHz Fullband CELT encoder (`10 ms` / `20 ms`, mono / stereo) with zero RT allocations.
pub struct CeltEncoder {
    channels: usize,
    frame_samples: usize,
    lm_scale: usize,
    mdct: [MdctProcessor; 2],
    mdct_bins: [[f32; MAX_FRAME_SAMPLES]; 2],
    band_energy: [[f32; NUM_EBANDS]; 2],
    coarse_q: [[i32; NUM_EBANDS]; 2],
    fine_bits: [[u32; NUM_EBANDS]; 2],
    pvq_bits: [[u32; NUM_EBANDS]; 2],
    pvq_scratch: [i32; MAX_PVQ_DIM],
}

impl CeltEncoder {
    /// Constructs a pre-allocated `CeltEncoder` for `channels` (`1 | 2`) and `frame_ms` (`10 | 20`).
    pub fn new(channels: u8, frame_ms: u8) -> Result<Self, CodecError> {
        if (channels != 1 && channels != 2) || (frame_ms != 10 && frame_ms != 20) {
            return Err(CodecError::InvalidConfig);
        }
        let frame_samples = if frame_ms == 20 { 960 } else { 480 };
        let lm_scale = if frame_ms == 20 { 8 } else { 4 };
        Ok(Self {
            channels: channels as usize,
            frame_samples,
            lm_scale,
            mdct: [
                MdctProcessor::new(frame_samples)?,
                MdctProcessor::new(frame_samples)?,
            ],
            mdct_bins: [[0.0_f32; MAX_FRAME_SAMPLES]; 2],
            band_energy: [[0.0_f32; NUM_EBANDS]; 2],
            coarse_q: [[0; NUM_EBANDS]; 2],
            fine_bits: [[0; NUM_EBANDS]; 2],
            pvq_bits: [[0; NUM_EBANDS]; 2],
            pvq_scratch: [0; MAX_PVQ_DIM],
        })
    }

    /// Encodes planar 48 kHz `ch0` (and `ch1` if stereo) into `out_payload` up to `target_bytes`,
    /// returning the exact compressed payload byte length.
    pub fn encode_planar(
        &mut self,
        ch0: &[f32],
        ch1: Option<&[f32]>,
        out_payload: &mut [u8],
        target_bytes: usize,
    ) -> Result<usize, CodecError> {
        let n = self.frame_samples;
        if ch0.len() != n {
            return Err(CodecError::InvalidConfig);
        }
        if self.channels == 2 {
            let c1 = ch1.ok_or(CodecError::InvalidConfig)?;
            if c1.len() != n {
                return Err(CodecError::InvalidConfig);
            }
            self.mdct[0].forward(ch0, &mut self.mdct_bins[0][..n])?;
            self.mdct[1].forward(c1, &mut self.mdct_bins[1][..n])?;

            // Mid/Side transform
            for k in 0..n {
                let l = self.mdct_bins[0][k];
                let r = self.mdct_bins[1][k];
                self.mdct_bins[0][k] = 0.5_f32 * (l + r);
                self.mdct_bins[1][k] = 0.5_f32 * (l - r);
            }
        } else {
            self.mdct[0].forward(ch0, &mut self.mdct_bins[0][..n])?;
        }

        let target_bytes = target_bytes.min(out_payload.len());
        if target_bytes < 4 {
            return Err(CodecError::BufferTooSmall);
        }

        let coded_bins = EBAND5MS[NUM_EBANDS] * self.lm_scale;
        let mut enc = RangeEncoder::new(&mut out_payload[..target_bytes]);
        let total_bits = (target_bytes as u32) * 8 - 16;

        // Compute true band energies & normalize shapes
        let mut ch_power = [0.0_f32; 2];
        for ch in 0..self.channels {
            for b in 0..NUM_EBANDS {
                let s = EBAND5MS[b] * self.lm_scale;
                let e = EBAND5MS[b + 1] * self.lm_scale;
                let norm = normalize_unit_l2(&mut self.mdct_bins[ch][s..e]);
                self.band_energy[ch][b] = norm;
                ch_power[ch] += norm * norm;
            }
        }

        // Stereo Mid/Side bit split ratio in 1..=7 eighths for Mid
        let mid_eighths = if self.channels == 2 {
            let tot = ch_power[0] + ch_power[1] + 1.0e-12_f32;
            let ratio = ((ch_power[0] / tot) * 8.0_f32 + 0.5_f32) as u32;
            let r = ratio.clamp(4, 7);
            enc.encode_uint(r - 1, 7);
            r
        } else {
            8
        };

        // Coarse band energy quantization (1.0 in log2 = ~6.02 dB coarse step)
        for ch in 0..self.channels {
            let mut pred = -4_i32;
            for b in 0..NUM_EBANDS {
                let eb = self.band_energy[ch][b].max(1.0e-7_f32);
                let log2_e = libm::log2f(eb);
                let q = (libm::roundf(log2_e) as i32).clamp(-22, 12);
                let delta = q - pred;
                enc.encode_laplace(delta, 10_000, 11_000);
                self.coarse_q[ch][b] = q;
                pred = q;
            }
        }

        let rem_bits = total_bits.saturating_sub(enc.tell_bits());
        let ch_bits = if self.channels == 2 {
            let b0 = (rem_bits * mid_eighths) / 8;
            [b0, rem_bits.saturating_sub(b0)]
        } else {
            [rem_bits, 0]
        };

        for ch in 0..self.channels {
            allocate_band_bits(
                &self.coarse_q[ch],
                ch_bits[ch],
                &mut self.fine_bits[ch],
                &mut self.pvq_bits[ch],
                self.lm_scale,
            );

            // Fine energy refinement bits
            for b in 0..NUM_EBANDS {
                let fb = self.fine_bits[ch][b];
                if fb == 0 {
                    continue;
                }
                let eb = self.band_energy[ch][b].max(1.0e-7_f32);
                let log2_e = libm::log2f(eb);
                let err = (log2_e - (self.coarse_q[ch][b] as f32)).clamp(-0.5_f32, 0.499_9_f32);
                let levels = 1_u32 << fb;
                let qf = (((err + 0.5_f32) * (levels as f32)) as u32).min(levels - 1);
                enc.encode_bits(qf, fb);
            }

            // PVQ band shape coding
            for b in 0..NUM_EBANDS {
                let s = EBAND5MS[b] * self.lm_scale;
                let e = EBAND5MS[b + 1] * self.lm_scale;
                let bits = self.pvq_bits[ch][b];
                let mut band_copy = [0.0_f32; MAX_FRAME_SAMPLES];
                let width = e - s;
                band_copy[..width].copy_from_slice(&self.mdct_bins[ch][s..e]);
                quant_band_encode(
                    &mut enc,
                    &mut band_copy[..width],
                    &self.mdct_bins[ch][..coded_bins],
                    s,
                    bits,
                    &mut self.pvq_scratch,
                );
                band_copy[..width].zeroize();
            }
        }

        let written = enc.finish_exact()?;
        self.scrub_scratch();
        Ok(written)
    }

    #[inline]
    fn scrub_scratch(&mut self) {
        self.mdct_bins[0].zeroize();
        self.mdct_bins[1].zeroize();
        self.band_energy[0].zeroize();
        self.band_energy[1].zeroize();
        self.coarse_q[0].zeroize();
        self.coarse_q[1].zeroize();
        self.fine_bits[0].zeroize();
        self.fine_bits[1].zeroize();
        self.pvq_bits[0].zeroize();
        self.pvq_bits[1].zeroize();
        self.pvq_scratch.zeroize();
    }

    /// Resets MDCT overlap state and scrubs scratchpads without reallocating.
    pub fn reset(&mut self) {
        self.mdct[0].reset();
        self.mdct[1].reset();
        self.scrub_scratch();
    }
}

impl Zeroize for CeltEncoder {
    fn zeroize(&mut self) {
        self.mdct[0].zeroize();
        self.mdct[1].zeroize();
        self.scrub_scratch();
    }
}

impl Drop for CeltEncoder {
    fn drop(&mut self) {
        self.zeroize();
    }
}

/// 48 kHz Fullband CELT decoder (`10 ms` / `20 ms`, mono / stereo) with PLC and zero RT allocations.
pub struct CeltDecoder {
    channels: usize,
    frame_samples: usize,
    lm_scale: usize,
    mdct: [MdctProcessor; 2],
    mdct_bins: [[f32; MAX_FRAME_SAMPLES]; 2],
    band_energy: [[f32; NUM_EBANDS]; 2],
    last_band_energy: [[f32; NUM_EBANDS]; 2],
    last_shape: [[f32; MAX_FRAME_SAMPLES]; 2],
    coarse_q: [[i32; NUM_EBANDS]; 2],
    fine_bits: [[u32; NUM_EBANDS]; 2],
    pvq_bits: [[u32; NUM_EBANDS]; 2],
    pvq_scratch: [i32; MAX_PVQ_DIM],
    plc_rng: u32,
    plc_loss_streak: u32,
}

impl CeltDecoder {
    /// Constructs a pre-allocated `CeltDecoder` for `channels` (`1 | 2`) and `frame_ms` (`10 | 20`).
    pub fn new(channels: u8, frame_ms: u8) -> Result<Self, CodecError> {
        if (channels != 1 && channels != 2) || (frame_ms != 10 && frame_ms != 20) {
            return Err(CodecError::InvalidConfig);
        }
        let frame_samples = if frame_ms == 20 { 960 } else { 480 };
        let lm_scale = if frame_ms == 20 { 8 } else { 4 };
        Ok(Self {
            channels: channels as usize,
            frame_samples,
            lm_scale,
            mdct: [
                MdctProcessor::new(frame_samples)?,
                MdctProcessor::new(frame_samples)?,
            ],
            mdct_bins: [[0.0_f32; MAX_FRAME_SAMPLES]; 2],
            band_energy: [[0.0_f32; NUM_EBANDS]; 2],
            last_band_energy: [[0.0_f32; NUM_EBANDS]; 2],
            last_shape: [[0.0_f32; MAX_FRAME_SAMPLES]; 2],
            coarse_q: [[0; NUM_EBANDS]; 2],
            fine_bits: [[0; NUM_EBANDS]; 2],
            pvq_bits: [[0; NUM_EBANDS]; 2],
            pvq_scratch: [0; MAX_PVQ_DIM],
            plc_rng: 0x6D2B_79F5,
            plc_loss_streak: 0,
        })
    }

    /// Decodes a CELT payload into planar 48 kHz `ch0` (and `ch1` if stereo).
    pub fn decode_planar(
        &mut self,
        payload: &[u8],
        ch0: &mut [f32],
        ch1: Option<&mut [f32]>,
    ) -> Result<(), CodecError> {
        let n = self.frame_samples;
        if ch0.len() != n {
            return Err(CodecError::BufferTooSmall);
        }
        if self.channels == 2 {
            let c1 = ch1.as_deref().ok_or(CodecError::InvalidConfig)?;
            if c1.len() != n {
                return Err(CodecError::BufferTooSmall);
            }
        }
        if payload.len() < 4 {
            return Err(CodecError::CorruptPacket);
        }

        let coded_bins = EBAND5MS[NUM_EBANDS] * self.lm_scale;
        let mut dec = RangeDecoder::new(payload);
        let total_bits = (payload.len() as u32) * 8 - 16;

        let mid_eighths = if self.channels == 2 {
            dec.decode_uint(7) + 1
        } else {
            8
        };

        for ch in 0..self.channels {
            let mut pred = -4_i32;
            for slot in self.coarse_q[ch].iter_mut().take(NUM_EBANDS) {
                let delta = dec.decode_laplace(10_000, 11_000);
                let q = (pred + delta).clamp(-22, 12);
                *slot = q;
                pred = q;
            }
        }

        let rem_bits = total_bits.saturating_sub(dec.tell_bits());
        let ch_bits = if self.channels == 2 {
            let b0 = (rem_bits * mid_eighths) / 8;
            [b0, rem_bits.saturating_sub(b0)]
        } else {
            [rem_bits, 0]
        };

        for ch in 0..self.channels {
            allocate_band_bits(
                &self.coarse_q[ch],
                ch_bits[ch],
                &mut self.fine_bits[ch],
                &mut self.pvq_bits[ch],
                self.lm_scale,
            );

            for b in 0..NUM_EBANDS {
                let fb = self.fine_bits[ch][b];
                let log2_e = if fb > 0 {
                    let qf = dec.decode_bits(fb);
                    let levels = 1_u32 << fb;
                    let err = ((qf as f32) + 0.5_f32) / (levels as f32) - 0.5_f32;
                    (self.coarse_q[ch][b] as f32) + err
                } else {
                    self.coarse_q[ch][b] as f32
                };
                let eb = if self.coarse_q[ch][b] <= -22 {
                    0.0_f32
                } else {
                    libm::exp2f(log2_e)
                };
                self.band_energy[ch][b] = eb;
            }

            self.mdct_bins[ch][..n].fill(0.0_f32);
            for b in 0..NUM_EBANDS {
                let s = EBAND5MS[b] * self.lm_scale;
                let e = EBAND5MS[b + 1] * self.lm_scale;
                let width = e - s;
                let bits = self.pvq_bits[ch][b];
                let mut band_out = [0.0_f32; MAX_FRAME_SAMPLES];
                quant_band_decode(
                    &mut dec,
                    &mut band_out[..width],
                    &self.mdct_bins[ch][..coded_bins],
                    s,
                    bits,
                    &mut self.pvq_scratch,
                );
                let eb = self.band_energy[ch][b];
                self.last_shape[ch][s..e].copy_from_slice(&band_out[..width]);
                for (dst, &u) in self.mdct_bins[ch][s..e].iter_mut().zip(band_out[..width].iter()) {
                    *dst = u * eb;
                }
                band_out[..width].zeroize();
            }

            self.last_band_energy[ch] = self.band_energy[ch];
        }

        if dec.has_error() {
            self.scrub_scratch();
            return Err(CodecError::CorruptPacket);
        }

        self.plc_loss_streak = 0;

        if self.channels == 2 {
            // Inverse Mid/Side transform
            for k in 0..n {
                let m = self.mdct_bins[0][k];
                let s = self.mdct_bins[1][k];
                self.mdct_bins[0][k] = m + s;
                self.mdct_bins[1][k] = m - s;
            }
            self.mdct[0].inverse(&self.mdct_bins[0][..n], ch0)?;
            if let Some(c1) = ch1 {
                self.mdct[1].inverse(&self.mdct_bins[1][..n], c1)?;
            }
        } else {
            self.mdct[0].inverse(&self.mdct_bins[0][..n], ch0)?;
        }

        self.scrub_scratch();
        Ok(())
    }

    /// Generates smooth Packet Loss Concealment (PLC) audio by decaying the last decoded
    /// band energies and synthesizing phase-jittered MDCT shapes through IMDCT overlap-add.
    pub fn decode_plc(
        &mut self,
        ch0: &mut [f32],
        ch1: Option<&mut [f32]>,
    ) -> Result<(), CodecError> {
        let n = self.frame_samples;
        if ch0.len() != n {
            return Err(CodecError::BufferTooSmall);
        }
        if self.channels == 2 {
            let c1 = ch1.as_deref().ok_or(CodecError::InvalidConfig)?;
            if c1.len() != n {
                return Err(CodecError::BufferTooSmall);
            }
        }

        self.plc_loss_streak = self.plc_loss_streak.saturating_add(1);
        // -3.0 dB decay per lost frame, muting completely after 20 consecutive lost frames.
        let decay = if self.plc_loss_streak > 20 {
            0.0_f32
        } else {
            0.707_106_77_f32
        };

        for ch in 0..self.channels {
            self.mdct_bins[ch][..n].fill(0.0_f32);
            for b in 0..NUM_EBANDS {
                self.last_band_energy[ch][b] *= decay;
                let eb = self.last_band_energy[ch][b];
                if eb <= 1.0e-7_f32 {
                    continue;
                }
                let s = EBAND5MS[b] * self.lm_scale;
                let e = EBAND5MS[b + 1] * self.lm_scale;
                for k in s..e {
                    // Preserve low-band harmonic signs with mild high-band phase randomization.
                    let sign = if b < 8 {
                        1.0_f32
                    } else {
                        self.plc_rng ^= self.plc_rng << 13;
                        self.plc_rng ^= self.plc_rng >> 17;
                        self.plc_rng ^= self.plc_rng << 5;
                        if (self.plc_rng & 1) == 0 {
                            1.0_f32
                        } else {
                            -1.0_f32
                        }
                    };
                    self.mdct_bins[ch][k] = self.last_shape[ch][k] * eb * sign;
                }
            }
        }

        if self.channels == 2 {
            for k in 0..n {
                let m = self.mdct_bins[0][k];
                let s = self.mdct_bins[1][k];
                self.mdct_bins[0][k] = m + s;
                self.mdct_bins[1][k] = m - s;
            }
            self.mdct[0].inverse(&self.mdct_bins[0][..n], ch0)?;
            if let Some(c1) = ch1 {
                self.mdct[1].inverse(&self.mdct_bins[1][..n], c1)?;
            }
        } else {
            self.mdct[0].inverse(&self.mdct_bins[0][..n], ch0)?;
        }

        self.scrub_scratch();
        Ok(())
    }

    #[inline]
    fn scrub_scratch(&mut self) {
        self.mdct_bins[0].zeroize();
        self.mdct_bins[1].zeroize();
        self.band_energy[0].zeroize();
        self.band_energy[1].zeroize();
        self.coarse_q[0].zeroize();
        self.coarse_q[1].zeroize();
        self.fine_bits[0].zeroize();
        self.fine_bits[1].zeroize();
        self.pvq_bits[0].zeroize();
        self.pvq_bits[1].zeroize();
        self.pvq_scratch.zeroize();
    }

    /// Resets decoder overlap, PLC history, and scratchpads without reallocating.
    pub fn reset(&mut self) {
        self.mdct[0].reset();
        self.mdct[1].reset();
        self.last_band_energy[0].zeroize();
        self.last_band_energy[1].zeroize();
        self.last_shape[0].zeroize();
        self.last_shape[1].zeroize();
        self.plc_rng = 0x6D2B_79F5;
        self.plc_loss_streak = 0;
        self.scrub_scratch();
    }
}

impl Zeroize for CeltDecoder {
    fn zeroize(&mut self) {
        self.reset();
    }
}

impl Drop for CeltDecoder {
    fn drop(&mut self) {
        self.zeroize();
    }
}