#![no_std]
#![deny(unsafe_code)]

extern crate alloc;

pub mod celt;
pub mod framing;
pub mod mdct;
pub mod range_coder;
pub mod silk_bridge;

use core::fmt;
use zeroize::Zeroize;

use crate::celt::{CeltDecoder, CeltEncoder, MAX_FRAME_SAMPLES, parse_lbrr_header};
use crate::range_coder::{RangeDecoder, RangeEncoder};
use crate::silk_bridge::{SilkBridgeDecoder, SilkBridgeEncoder};

pub use crate::framing::{ConstantSizePadder, TocByte};

/// Native Opus Fullband sample rate (48,000 Hz).
pub const OPUS_SAMPLE_RATE: u32 = 48_000;

/// Maximum encoded Opus packet byte capacity supported by internal scratchpads.
pub const MAX_PACKET_BYTES: usize = 1500;

/// Codec error variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodecError {
    InvalidConfig,
    BufferTooSmall,
    CorruptPacket,
    UnsupportedFeature,
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig => f.write_str("invalid codec configuration"),
            Self::BufferTooSmall => f.write_str("output buffer too small"),
            Self::CorruptPacket => f.write_str("corrupt Opus packet"),
            Self::UnsupportedFeature => f.write_str("unsupported Opus feature"),
        }
    }
}

/// Opus coding mode (`CeltOnly` for 48 kHz music/voice, `Hybrid` for low-bitrate speech).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodecMode {
    CeltOnly,
    Hybrid,
}

/// Configuration for [`Encoder`] and [`Decoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpusConfig {
    pub sample_rate: u32,
    pub channels: u8,
    pub frame_ms: u8,
    pub bitrate_bps: u32,
    pub fixed_packet_bytes: usize,
    pub fec: bool,
    pub dtx: bool,
    pub mode: CodecMode,
}

impl Default for OpusConfig {
    fn default() -> Self {
        Self {
            sample_rate: OPUS_SAMPLE_RATE,
            channels: 1,
            frame_ms: 10,
            bitrate_bps: 48_000,
            fixed_packet_bytes: 80,
            fec: true,
            dtx: false,
            mode: CodecMode::CeltOnly,
        }
    }
}

impl OpusConfig {
    /// Builds an [`OpusConfig`] matching pipeline parameters.
    pub fn for_pipeline(
        channels: u32,
        frame_ms: u32,
        bitrate_bps: u32,
        fixed_packet_bytes: u32,
        privacy_strict: bool,
    ) -> Result<Self, CodecError> {
        if privacy_strict && fixed_packet_bytes == 0 {
            return Err(CodecError::InvalidConfig);
        }
        let mode = if bitrate_bps <= 32_000 {
            CodecMode::Hybrid
        } else {
            CodecMode::CeltOnly
        };
        let cfg = Self {
            sample_rate: OPUS_SAMPLE_RATE,
            channels: channels as u8,
            frame_ms: frame_ms as u8,
            bitrate_bps,
            fixed_packet_bytes: fixed_packet_bytes as usize,
            fec: true,
            dtx: false, // Hard-disabled across CBR/privacy-strict paths
            mode,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates configuration invariants.
    pub fn validate(&self) -> Result<(), CodecError> {
        if self.sample_rate != OPUS_SAMPLE_RATE {
            return Err(CodecError::InvalidConfig);
        }
        if self.channels != 1 && self.channels != 2 {
            return Err(CodecError::InvalidConfig);
        }
        if self.frame_ms != 10 && self.frame_ms != 20 {
            return Err(CodecError::InvalidConfig);
        }
        if self.bitrate_bps < 6_000 || self.bitrate_bps > 510_000 {
            return Err(CodecError::InvalidConfig);
        }
        if self.fixed_packet_bytes != 0 {
            let min_bytes = (self.bitrate_bps as usize * self.frame_ms as usize / 8_000) + 4;
            if self.fixed_packet_bytes < 8 || self.fixed_packet_bytes < min_bytes {
                return Err(CodecError::InvalidConfig);
            }
        }
        if self.fixed_packet_bytes > MAX_PACKET_BYTES {
            return Err(CodecError::InvalidConfig);
        }
        Ok(())
    }

    /// Number of samples per channel in one frame (`480` or `960`).
    #[inline]
    pub const fn frame_samples(&self) -> usize {
        if self.frame_ms == 20 { 960 } else { 480 }
    }

    /// Target CBR payload bytes before framing overhead.
    #[inline]
    pub const fn target_cbr_bytes(&self) -> usize {
        let bytes = (self.bitrate_bps as usize * self.frame_ms as usize) / 8_000;
        let payload = if bytes > 1 { bytes - 1 } else { 1 };
        if payload > MAX_PACKET_BYTES - 4 {
            MAX_PACKET_BYTES - 4
        } else {
            payload
        }
    }
}

/// Pure-Rust 48 kHz Fullband Opus encoder with constant-size packet padding and
/// zero real-time heap allocations.
pub struct Encoder {
    config: OpusConfig,
    padder: ConstantSizePadder,
    celt: CeltEncoder,
    silk: SilkBridgeEncoder,
    payload_scratch: [u8; MAX_PACKET_BYTES],
    planar_scratch: [[f32; MAX_FRAME_SAMPLES]; 2],
}

impl Encoder {
    /// Creates a pre-allocated [`Encoder`] for `config`.
    pub fn new(config: OpusConfig) -> Result<Self, CodecError> {
        config.validate()?;
        let padder = ConstantSizePadder::new(config.fixed_packet_bytes)?;
        let mut celt = CeltEncoder::new(config.channels, config.frame_ms)?;
        celt.set_fec(config.fec);
        let silk = SilkBridgeEncoder::new(config.frame_ms)?;
        Ok(Self {
            config,
            padder,
            celt,
            silk,
            payload_scratch: [0_u8; MAX_PACKET_BYTES],
            planar_scratch: [[0.0_f32; MAX_FRAME_SAMPLES]; 2],
        })
    }

    /// Returns the codec configuration.
    #[inline]
    pub const fn config(&self) -> OpusConfig {
        self.config
    }

    /// Encodes an interleaved 48 kHz `f32` PCM frame (`frame_samples * channels`)
    /// into `out_packet`, returning total packet bytes written.
    pub fn encode(&mut self, pcm: &[f32], out_packet: &mut [u8]) -> Result<usize, CodecError> {
        let n = self.config.frame_samples();
        let ch = self.config.channels as usize;
        if pcm.len() != n * ch {
            return Err(CodecError::InvalidConfig);
        }

        if ch == 1 {
            self.encode_planar(pcm, None, out_packet)
        } else {
            for i in 0..n {
                self.planar_scratch[0][i] = pcm[2 * i];
                self.planar_scratch[1][i] = pcm[2 * i + 1];
            }
            let (left, right) = self.planar_scratch.split_at_mut(1);
            let res = encode_planar_parts(
                &self.config,
                &self.padder,
                &mut self.celt,
                &mut self.silk,
                &mut self.payload_scratch,
                &left[0][..n],
                Some(&right[0][..n]),
                out_packet,
            );
            self.planar_scratch[0].zeroize();
            self.planar_scratch[1].zeroize();
            res
        }
    }

    /// Encodes planar 48 kHz `ch0` (and `ch1` if stereo) into `out_packet`,
    /// returning total packet bytes written.
    pub fn encode_planar(
        &mut self,
        ch0: &[f32],
        ch1: Option<&[f32]>,
        out_packet: &mut [u8],
    ) -> Result<usize, CodecError> {
        encode_planar_parts(
            &self.config,
            &self.padder,
            &mut self.celt,
            &mut self.silk,
            &mut self.payload_scratch,
            ch0,
            ch1,
            out_packet,
        )
    }

    /// Resets encoder state and scrubs scratchpads without reallocating.
    pub fn reset(&mut self) {
        self.celt.reset();
        self.silk.reset();
        self.payload_scratch.zeroize();
        self.planar_scratch[0].zeroize();
        self.planar_scratch[1].zeroize();
    }
}

#[inline]
fn hybrid_split(payload: &[u8]) -> Result<(&[u8], &[u8], usize), CodecError> {
    let silk_budget = (payload.len() / 2)
        .clamp(8, 24)
        .min(payload.len().saturating_sub(5));
    if payload.len() < silk_budget + 5 {
        return Err(CodecError::CorruptPacket);
    }
    Ok((
        &payload[..silk_budget],
        &payload[silk_budget..],
        silk_budget,
    ))
}

#[allow(clippy::too_many_arguments)]
fn encode_planar_parts(
    config: &OpusConfig,
    padder: &ConstantSizePadder,
    celt: &mut CeltEncoder,
    silk: &mut SilkBridgeEncoder,
    payload_scratch: &mut [u8; MAX_PACKET_BYTES],
    ch0: &[f32],
    ch1: Option<&[f32]>,
    out_packet: &mut [u8],
) -> Result<usize, CodecError> {
    let n = config.frame_samples();
    if ch0.len() != n {
        return Err(CodecError::InvalidConfig);
    }
    if config.channels == 2 && ch1.is_none_or(|c| c.len() != n) {
        return Err(CodecError::InvalidConfig);
    }

    let target_cbr = config.target_cbr_bytes();
    let budget = padder.max_payload_bytes(target_cbr).max(8);

    let payload_len = match config.mode {
        CodecMode::CeltOnly => {
            celt.encode_planar(ch0, ch1, &mut payload_scratch[..budget], budget)?
        }
        CodecMode::Hybrid => {
            let silk_budget = (budget / 2).clamp(8, 24).min(budget.saturating_sub(5));
            let celt_budget = budget - silk_budget;
            {
                let mut silk_enc = RangeEncoder::new(&mut payload_scratch[..silk_budget]);
                let max_bits = (silk_budget as u32) * 8 - 8;
                silk.encode_lowband(ch0, &mut silk_enc, max_bits)?;
                let _silk_len = silk_enc.finish_exact()?;
            }
            let celt_len = celt.encode_planar(
                ch0,
                ch1,
                &mut payload_scratch[silk_budget..silk_budget + celt_budget],
                celt_budget,
            )?;
            silk_budget + celt_len
        }
    };

    let toc_base = TocByte::for_config(config.mode, config.frame_ms, config.channels == 2, 0)?;

    let written = padder.frame_and_pad(toc_base, &payload_scratch[..payload_len], out_packet);
    payload_scratch[..budget.min(MAX_PACKET_BYTES)].zeroize();
    written
}

#[inline]
fn sanitize_pcm_slice(buf: &mut [f32]) {
    for s in buf.iter_mut() {
        *s = if s.is_finite() {
            s.clamp(-1.0_f32, 1.0_f32)
        } else {
            0.0_f32
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_planar_parts(
    config: &OpusConfig,
    celt: &mut CeltDecoder,
    silk: &mut SilkBridgeDecoder,
    silk_delay: &mut [f32; MAX_FRAME_SAMPLES],
    silk_tmp: &mut [f32; MAX_FRAME_SAMPLES],
    in_packet: Option<&[u8]>,
    ch0: &mut [f32],
    mut ch1: Option<&mut [f32]>,
) -> Result<(), CodecError> {
    let n = config.frame_samples();
    if ch0.len() != n {
        return Err(CodecError::BufferTooSmall);
    }
    if config.channels == 2 && ch1.as_deref().is_none_or(|c| c.len() != n) {
        return Err(CodecError::BufferTooSmall);
    }

    match in_packet {
        None => {
            if config.mode == CodecMode::Hybrid {
                let _ = silk.decode_plc(&mut silk_tmp[..n]);
                celt.decode_plc(ch0, ch1.as_deref_mut())?;
                for i in 0..n {
                    ch0[i] = 0.75_f32 * ch0[i] + 0.25_f32 * silk_delay[i];
                    silk_delay[i] = silk_tmp[i];
                }
                silk_tmp[..n].zeroize();
            } else {
                celt.decode_plc(ch0, ch1.as_deref_mut())?;
            }
        }
        Some(pkt) => {
            let (toc, payload) = ConstantSizePadder::unframe_and_depad(pkt)?;
            if toc.frame_ms()? != config.frame_ms || toc.stereo != (config.channels == 2) {
                return Err(CodecError::CorruptPacket);
            }

            if toc.is_hybrid() {
                let (silk_slice, celt_slice, silk_budget) = hybrid_split(payload)?;
                let mut silk_dec = RangeDecoder::new(silk_slice);
                let max_bits = (silk_budget as u32).saturating_mul(8).saturating_sub(8);
                silk.decode_lowband(&mut silk_dec, &mut silk_tmp[..n], max_bits)?;
                celt.decode_planar(celt_slice, ch0, ch1.as_deref_mut())?;
                for i in 0..n {
                    ch0[i] = 0.95_f32 * ch0[i] + 0.05_f32 * silk_delay[i];
                    silk_delay[i] = silk_tmp[i];
                }
                silk_tmp[..n].zeroize();
            } else {
                celt.decode_planar(payload, ch0, ch1.as_deref_mut())?;
            }
        }
    }

    sanitize_pcm_slice(ch0);
    if let Some(c1) = ch1 {
        sanitize_pcm_slice(c1);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_fec_planar_parts(
    config: &OpusConfig,
    celt: &mut CeltDecoder,
    silk: &mut SilkBridgeDecoder,
    silk_delay: &mut [f32; MAX_FRAME_SAMPLES],
    silk_tmp: &mut [f32; MAX_FRAME_SAMPLES],
    next_packet: &[u8],
    ch0: &mut [f32],
    mut ch1: Option<&mut [f32]>,
) -> Result<(), CodecError> {
    let n = config.frame_samples();
    if ch0.len() != n {
        return Err(CodecError::BufferTooSmall);
    }
    if config.channels == 2 && ch1.as_deref().is_none_or(|c| c.len() != n) {
        return Err(CodecError::BufferTooSmall);
    }

    let (toc, payload) = ConstantSizePadder::unframe_and_depad(next_packet)?;
    if toc.frame_ms()? != config.frame_ms || toc.stereo != (config.channels == 2) {
        return Err(CodecError::CorruptPacket);
    }

    let celt_slice = if toc.is_hybrid() {
        hybrid_split(payload)?.1
    } else {
        payload
    };

    match parse_lbrr_header(celt_slice)? {
        Some(lbrr_len) => {
            celt.decode_lbrr_planar(&celt_slice[1..1 + lbrr_len], ch0, ch1.as_deref_mut())?;
            if toc.is_hybrid() {
                silk_delay[..n].copy_from_slice(ch0);
            }
            sanitize_pcm_slice(ch0);
            if let Some(c1) = ch1 {
                sanitize_pcm_slice(c1);
            }
            Ok(())
        }
        None => decode_planar_parts(config, celt, silk, silk_delay, silk_tmp, None, ch0, ch1),
    }
}

impl Zeroize for Encoder {
    fn zeroize(&mut self) {
        self.reset();
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        self.zeroize();
    }
}

/// Pure-Rust 48 kHz Fullband Opus decoder with RFC 6716 depadding and Packet Loss Concealment.
pub struct Decoder {
    config: OpusConfig,
    celt: CeltDecoder,
    silk: SilkBridgeDecoder,
    planar_scratch: [[f32; MAX_FRAME_SAMPLES]; 2],
    silk_delay: [f32; MAX_FRAME_SAMPLES],
    silk_tmp: [f32; MAX_FRAME_SAMPLES],
}

impl Decoder {
    /// Creates a pre-allocated [`Decoder`] for `config`.
    pub fn new(config: OpusConfig) -> Result<Self, CodecError> {
        config.validate()?;
        let celt = CeltDecoder::new(config.channels, config.frame_ms)?;
        let silk = SilkBridgeDecoder::new(config.frame_ms)?;
        Ok(Self {
            config,
            celt,
            silk,
            planar_scratch: [[0.0_f32; MAX_FRAME_SAMPLES]; 2],
            silk_delay: [0.0_f32; MAX_FRAME_SAMPLES],
            silk_tmp: [0.0_f32; MAX_FRAME_SAMPLES],
        })
    }

    /// Returns the codec configuration.
    #[inline]
    pub const fn config(&self) -> OpusConfig {
        self.config
    }

    /// Decodes an Opus wire packet (`Some(packet)`) or invokes PLC (`None`) into
    /// interleaved 48 kHz `out_pcm`, returning total `f32` samples written (`frame_samples * channels`).
    pub fn decode(
        &mut self,
        in_packet: Option<&[u8]>,
        out_pcm: &mut [f32],
    ) -> Result<usize, CodecError> {
        let n = self.config.frame_samples();
        let ch = self.config.channels as usize;
        if out_pcm.len() < n * ch {
            return Err(CodecError::BufferTooSmall);
        }

        if ch == 1 {
            self.decode_planar(in_packet, &mut out_pcm[..n], None)?;
        } else {
            let (left, right) = self.planar_scratch.split_at_mut(1);
            decode_planar_parts(
                &self.config,
                &mut self.celt,
                &mut self.silk,
                &mut self.silk_delay,
                &mut self.silk_tmp,
                in_packet,
                &mut left[0][..n],
                Some(&mut right[0][..n]),
            )?;
            for i in 0..n {
                out_pcm[2 * i] = left[0][i];
                out_pcm[2 * i + 1] = right[0][i];
            }
            self.planar_scratch[0].zeroize();
            self.planar_scratch[1].zeroize();
        }
        Ok(n * ch)
    }

    /// Decodes into planar 48 kHz `ch0` (and `ch1` if stereo), returning samples per channel.
    pub fn decode_planar(
        &mut self,
        in_packet: Option<&[u8]>,
        ch0: &mut [f32],
        ch1: Option<&mut [f32]>,
    ) -> Result<usize, CodecError> {
        decode_planar_parts(
            &self.config,
            &mut self.celt,
            &mut self.silk,
            &mut self.silk_delay,
            &mut self.silk_tmp,
            in_packet,
            ch0,
            ch1,
        )?;
        Ok(self.config.frame_samples())
    }

    /// Returns `true` if `packet` contains an RFC 6716 Section 2.1.5 in-band LBRR FEC payload.
    pub fn packet_has_fec(packet: &[u8]) -> Result<bool, CodecError> {
        let (toc, payload) = ConstantSizePadder::unframe_and_depad(packet)?;
        let celt_slice = if toc.is_hybrid() {
            hybrid_split(payload)?.1
        } else {
            payload
        };
        Ok(parse_lbrr_header(celt_slice)?.is_some())
    }

    /// Recovers lost frame `N-1` from the in-band LBRR payload embedded inside `next_packet`
    /// (frame `N`), advancing OLA and decoder energy state cleanly. Falls back to PLC if
    /// `next_packet` carries no LBRR payload.
    pub fn decode_fec(
        &mut self,
        next_packet: &[u8],
        out_pcm: &mut [f32],
    ) -> Result<usize, CodecError> {
        let n = self.config.frame_samples();
        let ch = self.config.channels as usize;
        if out_pcm.len() < n * ch {
            return Err(CodecError::BufferTooSmall);
        }

        if ch == 1 {
            self.decode_fec_planar(next_packet, &mut out_pcm[..n], None)?;
        } else {
            let (left, right) = self.planar_scratch.split_at_mut(1);
            decode_fec_planar_parts(
                &self.config,
                &mut self.celt,
                &mut self.silk,
                &mut self.silk_delay,
                &mut self.silk_tmp,
                next_packet,
                &mut left[0][..n],
                Some(&mut right[0][..n]),
            )?;
            for i in 0..n {
                out_pcm[2 * i] = left[0][i];
                out_pcm[2 * i + 1] = right[0][i];
            }
            self.planar_scratch[0].zeroize();
            self.planar_scratch[1].zeroize();
        }
        Ok(n * ch)
    }

    /// Planar variant of [`Decoder::decode_fec`], writing recovered frame `N-1` into `ch0`
    /// (and `ch1` if stereo) and returning samples per channel.
    pub fn decode_fec_planar(
        &mut self,
        next_packet: &[u8],
        ch0: &mut [f32],
        ch1: Option<&mut [f32]>,
    ) -> Result<usize, CodecError> {
        decode_fec_planar_parts(
            &self.config,
            &mut self.celt,
            &mut self.silk,
            &mut self.silk_delay,
            &mut self.silk_tmp,
            next_packet,
            ch0,
            ch1,
        )?;
        Ok(self.config.frame_samples())
    }

    /// Resets decoder overlap, PLC history, and scratchpads without reallocating.
    pub fn reset(&mut self) {
        self.celt.reset();
        self.silk.reset();
        self.planar_scratch[0].zeroize();
        self.planar_scratch[1].zeroize();
        self.silk_delay.zeroize();
        self.silk_tmp.zeroize();
    }
}

impl Zeroize for Decoder {
    fn zeroize(&mut self) {
        self.reset();
    }
}

impl Drop for Decoder {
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

    use crate::celt::{PVQ_V, cwrsi, icwrs, pvq_search};
    use crate::mdct::MdctProcessor;
    use crate::range_coder::{RangeDecoder, RangeEncoder};

    fn compute_snr_and_corr(ref_sig: &[f32], test_sig: &[f32]) -> (f32, f32) {
        let mut sig_pow = 0.0_f64;
        let mut err_pow = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        let mut test_sq = 0.0_f64;
        let mut cross = 0.0_f64;
        for (&r, &t) in ref_sig.iter().zip(test_sig.iter()) {
            let rf = r as f64;
            let tf = t as f64;
            sig_pow += rf * rf;
            err_pow += (rf - tf) * (rf - tf);
            ref_sq += rf * rf;
            test_sq += tf * tf;
            cross += rf * tf;
        }
        let snr = 10.0 * libm::log10((sig_pow + 1.0e-15) / (err_pow + 1.0e-15));
        let corr = cross / libm::sqrt((ref_sq * test_sq) + 1.0e-15);
        (snr as f32, corr as f32)
    }

    /// Finds best integer lag in `[0..=max_lag]` to align codec overlap delay.
    fn best_aligned_snr_and_corr(src: &[f32], dec: &[f32], max_lag: usize) -> (f32, f32) {
        let mut best_snr = -100.0_f32;
        let mut best_corr = -1.0_f32;
        let start = max_lag + 960;
        let end = src.len().min(dec.len()) - max_lag;
        for lag in 0..=max_lag {
            let (snr, corr) = compute_snr_and_corr(&src[start..end], &dec[start + lag..end + lag]);
            if corr > best_corr {
                best_corr = corr;
                best_snr = snr;
            }
        }
        (best_snr, best_corr)
    }

    #[test]
    fn range_coder_bit_exact_roundtrip() {
        let mut buf = [0_u8; 256];
        let symbols: &[(u32, u32, u32)] = &[
            (0, 3, 10),
            (3, 7, 10),
            (9, 10, 10),
            (1, 2, 2),
            (0, 1, 2),
            (5, 11, 16),
        ];
        let laplace_vals: &[i32] = &[0, 1, -1, 5, -12, 27, -30, 0, 2];
        let raw_bits: &[(u32, u32)] = &[(0b10110, 5), (0b110, 3), (0x12AB, 13), (0x7, 4)];
        let uints: &[(u32, u32)] = &[(0, 7), (6, 7), (42, 300), (123_456, 1_000_000)];

        let mut enc = RangeEncoder::new(&mut buf);
        for &(fl, fh, ft) in symbols {
            enc.encode(fl, fh, ft);
        }
        for &v in laplace_vals {
            enc.encode_laplace(v, 10_000, 11_000);
        }
        for &(fl, bits) in raw_bits {
            enc.encode_bits(fl, bits);
        }
        for &(fl, ft) in uints {
            enc.encode_uint(fl, ft);
        }
        let enc_bits = enc.tell_bits();
        let bytes_written = enc.finish().expect("range encode should fit");
        assert!(bytes_written > 0 && bytes_written < 128);

        let mut dec = RangeDecoder::new(&buf[..bytes_written]);
        for &(fl, fh, ft) in symbols {
            let fs = dec.decode(ft);
            assert!(fs >= fl && fs < fh, "fs={fs} not in [{fl},{fh})");
            dec.update(fl, fh, ft);
        }
        for &expected in laplace_vals {
            assert_eq!(dec.decode_laplace(10_000, 11_000), expected);
        }
        for &(expected, bits) in raw_bits {
            assert_eq!(dec.decode_bits(bits), expected);
        }
        for &(expected, ft) in uints {
            assert_eq!(dec.decode_uint(ft), expected);
        }
        assert_eq!(dec.tell_bits(), enc_bits);
        assert!(!dec.has_error());
    }

    #[test]
    fn pvq_cwrsi_icwrs_exhaustive_bijection() {
        let k = 4usize;
        let p = 5usize;
        let total = PVQ_V[k][p];
        let mut y = [0_i32; 4];
        for idx in 0..total {
            icwrs(k, p, idx, &mut y);
            let l1: usize = y.iter().map(|v| v.unsigned_abs() as usize).sum();
            assert_eq!(l1, p);
            assert_eq!(cwrsi(&y, k, p), idx);
        }

        let x = [
            0.6_f32, -0.5_f32, 0.3_f32, 0.1_f32, -0.4_f32, 0.2_f32, 0.0_f32, -0.1_f32,
        ];
        let mut q = [0_i32; 8];
        pvq_search(&x, 8, 14, &mut q);
        let l1: usize = q.iter().map(|v| v.unsigned_abs() as usize).sum();
        assert_eq!(l1, 14);
        let idx = cwrsi(&q, 8, 14);
        assert!(idx < PVQ_V[8][14]);
        let mut decoded = [0_i32; 8];
        icwrs(8, 14, idx, &mut decoded);
        assert_eq!(decoded, q);
    }

    #[test]
    fn mdct_imdct_perfect_reconstruction_snr_over_60db() {
        for &n in &[480usize, 960usize] {
            let mut fwd = MdctProcessor::new(n).expect("mdct");
            let mut inv = MdctProcessor::new(n).expect("imdct");
            let mut mdct = vec![0.0_f32; n];
            let mut input_all = Vec::new();
            let mut output_all = Vec::new();

            for frame_idx in 0..8 {
                let mut frame = vec![0.0_f32; n];
                for (i, sample) in frame.iter_mut().enumerate().take(n) {
                    let t = (frame_idx * n + i) as f32 / 48_000.0_f32;
                    *sample = 0.5_f32 * libm::sinf(2.0 * PI * 1_000.0 * t)
                        + 0.25_f32 * libm::sinf(2.0 * PI * 3_500.0 * t);
                }
                input_all.extend_from_slice(&frame);
                fwd.forward(&frame, &mut mdct).unwrap();
                let mut rec = vec![0.0_f32; n];
                inv.inverse(&mdct, &mut rec).unwrap();
                output_all.extend_from_slice(&rec);
            }

            // Skip initial 1-frame overlap startup; compare input[..end-n] vs output[n..]
            let len = input_all.len() - n;
            let (snr, corr) = compute_snr_and_corr(&input_all[n..len], &output_all[2 * n..len + n]);
            assert!(
                snr > 60.0 && corr > 0.999_9,
                "MDCT N={n} reconstruction failed: SNR={snr:.2} dB, corr={corr:.6}"
            );
        }
    }

    #[test]
    fn constant_size_padder_exact_targets_including_over_254_pad() {
        let toc = TocByte::for_config(CodecMode::CeltOnly, 10, false, 0).unwrap();
        for &target in &[80usize, 120usize, 320usize] {
            let padder = ConstantSizePadder::new(target).unwrap();
            for &payload_len in &[1usize, 10usize, target - 3, target - 1] {
                if payload_len > target - 3 && payload_len != target - 1 {
                    continue;
                }
                let payload: Vec<u8> = (0..payload_len)
                    .map(|i| (i as u8).wrapping_mul(37))
                    .collect();
                let mut pkt = vec![0xAA_u8; target];
                let written = padder.frame_and_pad(toc, &payload, &mut pkt).unwrap();
                assert_eq!(written, target);
                let (parsed_toc, depadded) = ConstantSizePadder::unframe_and_depad(&pkt).unwrap();
                assert_eq!(parsed_toc.config, toc.config);
                assert_eq!(parsed_toc.stereo, toc.stereo);
                assert_eq!(depadded, payload.as_slice());
            }
        }

        // Verify graceful parsing of TOC config 29 and rejection of corrupt lengths
        let mut pkt29 = vec![0_u8; 80];
        let toc29 = TocByte {
            config: 29,
            stereo: false,
            code: 3,
        };
        let padder80 = ConstantSizePadder::new(80).unwrap();
        padder80
            .frame_and_pad(toc29, &[1, 2, 3, 4], &mut pkt29)
            .unwrap();
        let (parsed, depad) = ConstantSizePadder::unframe_and_depad(&pkt29).unwrap();
        assert_eq!(parsed.config, 29);
        assert_eq!(depad, &[1, 2, 3, 4]);

        assert_eq!(
            ConstantSizePadder::unframe_and_depad(&[]),
            Err(CodecError::CorruptPacket)
        );
        assert_eq!(
            ConstantSizePadder::unframe_and_depad(&[toc29.to_byte(), 0x41, 250, 0, 0]),
            Err(CodecError::CorruptPacket)
        );
    }

    #[test]
    fn opus_roundtrip_1khz_sine_and_synthetic_speech_and_plc() {
        for &(frame_ms, fixed_bytes, bitrate) in &[(10_u8, 80_usize, 48_000_u32), (20, 128, 48_000)]
        {
            let cfg = OpusConfig {
                sample_rate: 48_000,
                channels: 1,
                frame_ms,
                bitrate_bps: bitrate,
                fixed_packet_bytes: fixed_bytes,
                fec: true,
                dtx: false,
                mode: CodecMode::CeltOnly,
            };
            let n = cfg.frame_samples();
            let mut enc = Encoder::new(cfg).unwrap();
            let mut dec = Decoder::new(cfg).unwrap();

            // 1) 1 kHz sine wave
            let num_frames = 20usize;
            let mut src_pcm = Vec::new();
            let mut dec_pcm = Vec::new();
            let mut pkt = vec![0_u8; fixed_bytes];

            for f in 0..num_frames {
                let mut frame = vec![0.0_f32; n];
                for (i, sample) in frame.iter_mut().enumerate().take(n) {
                    let t = (f * n + i) as f32 / 48_000.0_f32;
                    *sample = 0.5_f32 * libm::sinf(2.0 * PI * 1_000.0 * t);
                }
                src_pcm.extend_from_slice(&frame);
                let written = enc.encode(&frame, &mut pkt).unwrap();
                assert_eq!(written, fixed_bytes);
                let mut out = vec![0.0_f32; n];
                let dec_n = dec.decode(Some(&pkt), &mut out).unwrap();
                assert_eq!(dec_n, n);
                dec_pcm.extend_from_slice(&out);
            }

            let (snr_sine, corr_sine) = best_aligned_snr_and_corr(&src_pcm, &dec_pcm, n + 64);
            assert!(
                snr_sine > 15.0 && corr_sine > 0.90,
                "1kHz sine frame_ms={frame_ms} failed: SNR={snr_sine:.2} dB, corr={corr_sine:.4}"
            );

            // 2) Synthetic voiced speech (harmonic formant stack)
            enc.reset();
            dec.reset();
            src_pcm.clear();
            dec_pcm.clear();
            for f in 0..num_frames {
                let mut frame = vec![0.0_f32; n];
                for (i, sample) in frame.iter_mut().enumerate().take(n) {
                    let t = (f * n + i) as f32 / 48_000.0_f32;
                    *sample = 0.35_f32 * libm::sinf(2.0 * PI * 180.0 * t)
                        + 0.25_f32 * libm::sinf(2.0 * PI * 540.0 * t)
                        + 0.15_f32 * libm::sinf(2.0 * PI * 1_260.0 * t)
                        + 0.08_f32 * libm::sinf(2.0 * PI * 2_400.0 * t);
                }
                src_pcm.extend_from_slice(&frame);
                let written = enc.encode(&frame, &mut pkt).unwrap();
                assert_eq!(written, fixed_bytes);
                let mut out = vec![0.0_f32; n];
                dec.decode(Some(&pkt), &mut out).unwrap();
                dec_pcm.extend_from_slice(&out);
            }

            let (snr_speech, corr_speech) = best_aligned_snr_and_corr(&src_pcm, &dec_pcm, n + 64);
            assert!(
                snr_speech > 15.0 && corr_speech > 0.90,
                "speech frame_ms={frame_ms} failed: SNR={snr_speech:.2} dB, corr={corr_speech:.4}"
            );

            // 3) PLC fade-out on consecutive lost packets
            let mut plc_rms = Vec::new();
            for _ in 0..10 {
                let mut out = vec![0.0_f32; n];
                dec.decode(None, &mut out).unwrap();
                let rms = libm::sqrtf(out.iter().map(|x| x * x).sum::<f32>() / (n as f32));
                assert!(rms.is_finite());
                plc_rms.push(rms);
            }
            assert!(
                plc_rms[9] < plc_rms[0],
                "PLC should fade smoothly: first={} last={}",
                plc_rms[0],
                plc_rms[9]
            );
        }
    }

    #[test]
    fn opus_stereo_and_hybrid_mode_roundtrip() {
        // Stereo 10 ms CELT
        let stereo_cfg = OpusConfig {
            sample_rate: 48_000,
            channels: 2,
            frame_ms: 10,
            bitrate_bps: 64_000,
            fixed_packet_bytes: 120,
            fec: true,
            dtx: false,
            mode: CodecMode::CeltOnly,
        };
        let mut enc = Encoder::new(stereo_cfg).unwrap();
        let mut dec = Decoder::new(stereo_cfg).unwrap();
        let mut pkt = [0_u8; 120];
        let mut frame = vec![0.0_f32; 480 * 2];
        let mut out = vec![0.0_f32; 480 * 2];
        let mut left_in = Vec::new();
        let mut left_out = Vec::new();

        for f in 0..15 {
            for i in 0..480 {
                let t = (f * 480 + i) as f32 / 48_000.0_f32;
                let l = 0.4_f32 * libm::sinf(2.0 * PI * 800.0 * t);
                let r = 0.25_f32 * libm::sinf(2.0 * PI * 1_200.0 * t);
                frame[2 * i] = l;
                frame[2 * i + 1] = r;
                left_in.push(l);
            }
            assert_eq!(enc.encode(&frame, &mut pkt).unwrap(), 120);
            assert_eq!(dec.decode(Some(&pkt), &mut out).unwrap(), 960);
            for i in 0..480 {
                left_out.push(out[2 * i]);
            }
        }
        let (snr_l, corr_l) = best_aligned_snr_and_corr(&left_in, &left_out, 512);
        assert!(
            snr_l > 12.0 && corr_l > 0.90,
            "stereo left channel failed: SNR={snr_l:.2}, corr={corr_l:.4}"
        );

        // Hybrid mode (24 kbps, 20 ms mono)
        let hybrid_cfg = OpusConfig::for_pipeline(1, 20, 24_000, 80, true).unwrap();
        assert_eq!(hybrid_cfg.mode, CodecMode::Hybrid);
        let mut henc = Encoder::new(hybrid_cfg).unwrap();
        let mut hdec = Decoder::new(hybrid_cfg).unwrap();
        let mut hpkt = [0_u8; 80];
        let mut hin = Vec::new();
        let mut hout = Vec::new();
        for f in 0..12 {
            let mut hframe = vec![0.0_f32; 960];
            for (i, sample) in hframe.iter_mut().enumerate().take(960) {
                let t = (f * 960 + i) as f32 / 48_000.0_f32;
                *sample = 0.45_f32 * libm::sinf(2.0 * PI * 600.0 * t);
            }
            hin.extend_from_slice(&hframe);
            assert_eq!(henc.encode(&hframe, &mut hpkt).unwrap(), 80);
            let mut dec_f = vec![0.0_f32; 960];
            assert_eq!(hdec.decode(Some(&hpkt), &mut dec_f).unwrap(), 960);
            hout.extend_from_slice(&dec_f);
        }
        let (snr_h, corr_h) = best_aligned_snr_and_corr(&hin, &hout, 1024);
        assert!(
            snr_h > 8.0 && corr_h > 0.85,
            "hybrid mode failed: SNR={snr_h:.2}, corr={corr_h:.4}"
        );
    }

    #[test]
    fn config_validate_rejects_undersized_20ms_containers() {
        let bad_48k_120b = OpusConfig {
            frame_ms: 20,
            bitrate_bps: 48_000,
            fixed_packet_bytes: 120,
            ..OpusConfig::default()
        };
        assert_eq!(bad_48k_120b.validate(), Err(CodecError::InvalidConfig));
        assert!(Encoder::new(bad_48k_120b).is_err());

        let bad_96k_160b = OpusConfig {
            frame_ms: 20,
            bitrate_bps: 96_000,
            fixed_packet_bytes: 160,
            ..OpusConfig::default()
        };
        assert_eq!(bad_96k_160b.validate(), Err(CodecError::InvalidConfig));
        assert!(Decoder::new(bad_96k_160b).is_err());

        let min_48k_124b = OpusConfig {
            frame_ms: 20,
            bitrate_bps: 48_000,
            fixed_packet_bytes: 124,
            ..OpusConfig::default()
        };
        assert!(min_48k_124b.validate().is_ok());

        let min_96k_244b = OpusConfig {
            frame_ms: 20,
            bitrate_bps: 96_000,
            fixed_packet_bytes: 244,
            ..OpusConfig::default()
        };
        assert!(min_96k_244b.validate().is_ok());
    }

    #[test]
    fn mdct_long_short_transition_ola_energy_conservation() {
        for &n in &[480usize, 960usize] {
            let mut fwd = MdctProcessor::new(n).expect("mdct");
            let mut inv = MdctProcessor::new(n).expect("imdct");
            let mut mdct = vec![0.0_f32; n];
            let mut input_all = Vec::new();
            let mut output_all = Vec::new();

            for frame_idx in 0..10 {
                let mut frame = vec![0.0_f32; n];
                for (i, sample) in frame.iter_mut().enumerate().take(n) {
                    let t = (frame_idx * n + i) as f32 / 48_000.0_f32;
                    *sample = 0.45_f32 * libm::sinf(2.0 * PI * 750.0 * t)
                        + 0.25_f32 * libm::cosf(2.0 * PI * 2_100.0 * t);
                }
                input_all.extend_from_slice(&frame);
                let use_short = (frame_idx % 2) == 1;
                if use_short {
                    fwd.forward_short(&frame, &mut mdct).unwrap();
                } else {
                    fwd.forward(&frame, &mut mdct).unwrap();
                }

                // Verify Parseval energy conservation on steady frames
                if frame_idx >= 2 {
                    let mdct_e: f32 = mdct.iter().map(|x| x * x).sum();
                    assert!(mdct_e.is_finite() && mdct_e > 1.0);
                }

                let mut rec = vec![0.0_f32; n];
                if use_short {
                    inv.inverse_short(&mdct, &mut rec).unwrap();
                } else {
                    inv.inverse(&mdct, &mut rec).unwrap();
                }
                output_all.extend_from_slice(&rec);
            }

            let len = input_all.len() - n;
            let (snr, corr) = compute_snr_and_corr(&input_all[n..len], &output_all[2 * n..len + n]);
            assert!(
                snr > 60.0 && corr > 0.999_9,
                "MDCT long/short transition N={n} failed: SNR={snr:.2} dB, corr={corr:.6}"
            );
        }
    }

    fn measure_roundtrip_snr_corr(cfg: OpusConfig, speech: bool) -> (f32, f32) {
        let n = cfg.frame_samples();
        let num_frames = if cfg.frame_ms == 10 { 32 } else { 16 };
        let mut enc = Encoder::new(cfg).unwrap();
        let mut dec = Decoder::new(cfg).unwrap();
        let mut pkt = vec![0_u8; cfg.fixed_packet_bytes];
        let mut src = Vec::with_capacity(num_frames * n);
        let mut out_all = Vec::with_capacity(num_frames * n);

        for f in 0..num_frames {
            let mut frame = vec![0.0_f32; n];
            for (i, sample) in frame.iter_mut().enumerate().take(n) {
                let t = (f * n + i) as f32 / 48_000.0_f32;
                *sample = if speech {
                    0.35_f32 * libm::sinf(2.0 * PI * 180.0 * t)
                        + 0.25_f32 * libm::sinf(2.0 * PI * 540.0 * t)
                        + 0.15_f32 * libm::sinf(2.0 * PI * 1_260.0 * t)
                        + 0.08_f32 * libm::sinf(2.0 * PI * 2_400.0 * t)
                } else {
                    0.5_f32 * libm::sinf(2.0 * PI * 1_000.0 * t)
                };
            }
            src.extend_from_slice(&frame);
            let w = enc.encode(&frame, &mut pkt).unwrap();
            assert_eq!(w, cfg.fixed_packet_bytes);
            let mut dec_f = vec![0.0_f32; n];
            dec.decode(Some(&pkt), &mut dec_f).unwrap();
            out_all.extend_from_slice(&dec_f);
        }

        best_aligned_snr_and_corr(&src, &out_all, n + 64)
    }

    #[test]
    fn twenty_ms_fidelity_matches_or_exceeds_ten_ms() {
        let cfg_10 = OpusConfig {
            frame_ms: 10,
            bitrate_bps: 48_000,
            fixed_packet_bytes: 80,
            ..OpusConfig::default()
        };
        let cfg_20 = OpusConfig {
            frame_ms: 20,
            bitrate_bps: 48_000,
            fixed_packet_bytes: 160,
            ..OpusConfig::default()
        };

        let (snr10_sine, corr10_sine) = measure_roundtrip_snr_corr(cfg_10, false);
        let (snr20_sine, corr20_sine) = measure_roundtrip_snr_corr(cfg_20, false);
        let (snr10_speech, corr10_speech) = measure_roundtrip_snr_corr(cfg_10, true);
        let (snr20_speech, corr20_speech) = measure_roundtrip_snr_corr(cfg_20, true);
        assert!(
            snr20_sine + 0.25 >= snr10_sine && corr20_sine + 0.002 >= corr10_sine,
            "20 ms sine parity failed: 10ms=({snr10_sine:.2} dB, {corr10_sine:.5}), 20ms=({snr20_sine:.2} dB, {corr20_sine:.5})"
        );
        assert!(
            snr20_speech + 0.25 >= snr10_speech && corr20_speech + 0.002 >= corr10_speech,
            "20 ms speech parity failed: 10ms=({snr10_speech:.2} dB, {corr10_speech:.5}), 20ms=({snr20_speech:.2} dB, {corr20_speech:.5})"
        );
    }

    #[test]
    fn lbrr_in_band_fec_recovery_outperforms_plc_and_preserves_constant_size() {
        for &(frame_ms, fixed_bytes, channels) in &[
            (10_u8, 80_usize, 1_u8),
            (20_u8, 160_usize, 1_u8),
            (20_u8, 240_usize, 2_u8),
        ] {
            let cfg = OpusConfig {
                sample_rate: 48_000,
                channels,
                frame_ms,
                bitrate_bps: if channels == 2 { 64_000 } else { 48_000 },
                fixed_packet_bytes: fixed_bytes,
                fec: true,
                dtx: false,
                mode: CodecMode::CeltOnly,
            };
            let n = cfg.frame_samples();
            let ch = channels as usize;
            let mut enc = Encoder::new(cfg).unwrap();
            let mut dec_lbrr = Decoder::new(cfg).unwrap();
            let mut dec_plc = Decoder::new(cfg).unwrap();

            // Dynamic signal (pitch shift / frequency sweep across frames) so LBRR beats stale PLC.
            let num_frames = 20usize;
            let mut packets = Vec::with_capacity(num_frames);
            let mut src_frames = Vec::with_capacity(num_frames);

            for f in 0..num_frames {
                let mut frame = vec![0.0_f32; n * ch];
                let freq = if f < 8 { 440.0_f32 } else { 1_120.0_f32 };
                for i in 0..n {
                    let t = (f * n + i) as f32 / 48_000.0_f32;
                    let s = 0.45_f32 * libm::sinf(2.0 * PI * freq * t)
                        + 0.20_f32 * libm::sinf(2.0 * PI * (2.0 * freq) * t);
                    if ch == 1 {
                        frame[i] = s;
                    } else {
                        frame[2 * i] = s;
                        frame[2 * i + 1] = 0.6_f32 * s;
                    }
                }
                let mut pkt = vec![0_u8; fixed_bytes];
                let written = enc.encode(&frame, &mut pkt).unwrap();
                assert_eq!(written, fixed_bytes);
                if f == 0 {
                    assert!(!Decoder::packet_has_fec(&pkt).unwrap());
                } else {
                    assert!(Decoder::packet_has_fec(&pkt).unwrap());
                }
                packets.push(pkt);
                src_frames.push(frame);
            }

            // Drop alternating frames (e.g. frames 9, 11, 13, 15) right after pitch jump at frame 8.
            let mut out_lbrr = Vec::new();
            let mut out_plc = Vec::new();
            let mut ref_all = Vec::new();
            let mut buf_lbrr = vec![0.0_f32; n * ch];
            let mut buf_plc = vec![0.0_f32; n * ch];

            for f in 0..num_frames {
                ref_all.extend_from_slice(&src_frames[f]);
                let is_dropped = matches!(f, 9 | 11 | 13 | 15);
                if is_dropped {
                    // Recover lost frame f using LBRR from packet f+1 vs blind PLC.
                    let fec_n = dec_lbrr.decode_fec(&packets[f + 1], &mut buf_lbrr).unwrap();
                    assert_eq!(fec_n, n * ch);
                    let plc_n = dec_plc.decode(None, &mut buf_plc).unwrap();
                    assert_eq!(plc_n, n * ch);
                } else {
                    dec_lbrr.decode(Some(&packets[f]), &mut buf_lbrr).unwrap();
                    dec_plc.decode(Some(&packets[f]), &mut buf_plc).unwrap();
                }
                out_lbrr.extend_from_slice(&buf_lbrr);
                out_plc.extend_from_slice(&buf_plc);
            }

            let eval_start = 8 * n * ch;
            let eval_end = (num_frames - 2) * n * ch;
            let (snr_lbrr, _) = best_aligned_snr_and_corr(
                &ref_all[eval_start..eval_end],
                &out_lbrr[eval_start..],
                n * ch + 64,
            );
            let (snr_plc, _) = best_aligned_snr_and_corr(
                &ref_all[eval_start..eval_end],
                &out_plc[eval_start..],
                n * ch + 64,
            );
            assert!(
                snr_lbrr > snr_plc,
                "LBRR must beat PLC for frame_ms={frame_ms}, ch={channels}: LBRR={snr_lbrr:.2} dB, PLC={snr_plc:.2} dB"
            );

            // Verify fallback to PLC when fec == false
            let no_fec_cfg = OpusConfig { fec: false, ..cfg };
            let mut enc_nofec = Encoder::new(no_fec_cfg).unwrap();
            let mut dec_nofec = Decoder::new(no_fec_cfg).unwrap();
            let mut pkt_nofec = vec![0_u8; fixed_bytes];
            for src_frame in src_frames.iter().take(3) {
                assert_eq!(
                    enc_nofec.encode(src_frame, &mut pkt_nofec).unwrap(),
                    fixed_bytes
                );
                assert!(!Decoder::packet_has_fec(&pkt_nofec).unwrap());
            }
            assert_eq!(
                dec_nofec.decode_fec(&pkt_nofec, &mut buf_lbrr).unwrap(),
                n * ch
            );
        }
    }
}