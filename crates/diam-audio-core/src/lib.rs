#![no_std]
#![deny(unsafe_code)]

extern crate alloc;

pub mod arena;
pub mod dsp;
pub mod jitter;
pub mod simd;
pub mod spsc;

use alloc::boxed::Box;
use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering};

use diam_audio_codec::{CodecError, Decoder, Encoder, OpusConfig};
use zeroize::Zeroize;

use crate::arena::ArenaPool;
use crate::dsp::aec::AcousticEchoCanceller;
use crate::dsp::agc::AgcLimiter;
use crate::dsp::biquad::AntiFingerprintFilterChain;
use crate::dsp::dither::TpdfDither;
use crate::dsp::ftz::FtzGuard;
use crate::dsp::ns::NoiseSuppressor;
use crate::dsp::resampler::PolyphaseResampler;
pub use crate::jitter::{
    JITTER_SLOTS, JitterBuffer, MAX_TARGET_DELAY_MS, MIN_TARGET_DELAY_MS, PopOutcome,
};

/// C11 ABI version matching `DIAM_AUDIO_ABI_VERSION` in `include/diamaudio.h`.
pub const ABI_VERSION: u32 = 0x0001_0000;

/// Diagnostic status flags matching `DiamDiagFlags` in `include/diamaudio.h`.
pub const STATUS_MLOCK_ACTIVE: u32 = 1 << 0;
pub const STATUS_MLOCK_DEGRADED: u32 = 1 << 1;
pub const STATUS_SIMD_AVX2: u32 = 1 << 2;
pub const STATUS_SIMD_NEON: u32 = 1 << 3;
pub const STATUS_PRIVACY_STRICT: u32 = 1 << 4;

/// Supported input sample rates (Hz).
pub const SUPPORTED_SAMPLE_RATES: [u32; 6] = [8_000, 16_000, 24_000, 32_000, 44_100, 48_000];

/// Internal processing native sample rate (Hz).
pub const INTERNAL_SAMPLE_RATE: u32 = 48_000;

/// Internal 10 ms frame size in samples per channel at 48 kHz.
pub const FRAME_SAMPLES_10MS: usize = 480;

/// Maximum 48 kHz samples per channel in one pipeline frame (`20 ms` = `960`).
const MAX_FRAME_48K: usize = 960;

/// Pre-allocated per-channel FIFO capacity for fractional/clock-drift resampling.
const RESAMP_FIFO_CAP: usize = 2048;

static DITHER_INSTANCE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Core error enum mapped 1:1 to `DiamStatus` in `include/diamaudio.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Error {
    InvalidArg = -1,
    AllocFailed = -2,
    BufferTooSmall = -3,
    UnsupportedRate = -4,
    CorruptPacket = -5,
    AbiMismatch = -6,
    InternalPanic = -99,
}

impl Error {
    /// Returns the C11 `DiamStatus` integer code.
    #[inline]
    pub const fn as_status_code(self) -> i32 {
        self as i32
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArg => f.write_str("invalid argument"),
            Self::AllocFailed => f.write_str("memory allocation failed"),
            Self::BufferTooSmall => f.write_str("output buffer too small"),
            Self::UnsupportedRate => f.write_str("unsupported sample rate"),
            Self::CorruptPacket => f.write_str("corrupt Opus packet"),
            Self::AbiMismatch => f.write_str("ABI version mismatch"),
            Self::InternalPanic => f.write_str("internal panic across FFI boundary"),
        }
    }
}

#[inline]
const fn map_codec_error(err: CodecError) -> Error {
    match err {
        CodecError::InvalidConfig | CodecError::UnsupportedFeature => Error::InvalidArg,
        CodecError::BufferTooSmall => Error::BufferTooSmall,
        CodecError::CorruptPacket => Error::CorruptPacket,
    }
}

/// Configuration parameters for a `diam-audio-core` pipeline instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PipelineConfig {
    pub input_sample_rate: u32,
    pub channels: u32,
    pub frame_ms: u32,
    pub bitrate_bps: u32,
    pub fixed_packet_bytes: u32,
    pub privacy_strict: bool,
    /// Bypasses broadcast vocal conditioning (5-band voice EQ + de-esser + vocal compressor)
    /// while preserving sub-audible/ultrasonic protection and limiter. Defaults to `false`.
    pub bypass_vocal_eq: bool,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            input_sample_rate: INTERNAL_SAMPLE_RATE,
            channels: 1,
            frame_ms: 10,
            bitrate_bps: 48_000,
            fixed_packet_bytes: Self::default_fixed_packet_bytes(48_000, 10, true),
            privacy_strict: true,
            bypass_vocal_eq: false,
        }
    }
}

impl PipelineConfig {
    /// Computes the recommended fixed CBR packet size in bytes, ensuring >= 64 kbps
    /// primary audio capacity (>= 120 B at 48 kHz / 10 ms) when `fec` is enabled.
    #[inline]
    pub const fn default_fixed_packet_bytes(bitrate_bps: u32, frame_ms: u32, fec: bool) -> u32 {
        let min_bytes = (bitrate_bps * frame_ms / 8_000) + 4;
        if fec && frame_ms == 10 && min_bytes < 120 {
            120
        } else if fec && frame_ms == 20 && min_bytes < 240 {
            240
        } else {
            min_bytes
        }
    }

    /// Returns a copy with `bypass_vocal_eq` configured.
    #[inline]
    pub const fn with_bypass_vocal_eq(mut self, bypass: bool) -> Self {
        self.bypass_vocal_eq = bypass;
        self
    }

    /// Validates configuration parameters without allocating memory.
    pub fn validate(&self) -> Result<(), Error> {
        if !SUPPORTED_SAMPLE_RATES.contains(&self.input_sample_rate) {
            return Err(Error::UnsupportedRate);
        }
        if self.channels != 1 && self.channels != 2 {
            return Err(Error::InvalidArg);
        }
        if self.frame_ms != 10 && self.frame_ms != 20 {
            return Err(Error::InvalidArg);
        }
        if self.bitrate_bps < 6_000 || self.bitrate_bps > 510_000 {
            return Err(Error::InvalidArg);
        }
        if self.privacy_strict && self.fixed_packet_bytes == 0 {
            return Err(Error::InvalidArg);
        }
        if self.fixed_packet_bytes != 0 {
            if self.fixed_packet_bytes < 8
                || self.fixed_packet_bytes as usize > diam_audio_codec::MAX_PACKET_BYTES
            {
                return Err(Error::InvalidArg);
            }
            let min_bytes = (self.bitrate_bps * self.frame_ms / 8_000) + 4;
            if self.fixed_packet_bytes < min_bytes {
                return Err(Error::InvalidArg);
            }
        }
        Ok(())
    }

    /// Number of input/output samples per channel for one frame at `input_sample_rate`.
    #[inline]
    pub const fn io_samples_per_channel(&self) -> usize {
        (self.input_sample_rate as usize * self.frame_ms as usize) / 1000
    }

    /// Number of internal 48 kHz samples per channel for one frame (`480` or `960`).
    #[inline]
    pub const fn internal_samples_per_channel(&self) -> usize {
        (INTERNAL_SAMPLE_RATE as usize * self.frame_ms as usize) / 1000
    }
}

/// Runtime diagnostic and telemetry state for a pipeline instance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PipelineState {
    pub config: PipelineConfig,
    pub status_flags: u32,
    pub frames_encoded: u64,
    pub frames_decoded: u64,
    pub drift_fill_ema: f32,
}

impl PipelineState {
    /// Constructs a new `PipelineState` from validated config, arena lock state, and SIMD flags.
    pub fn new(config: PipelineConfig, mlock_degraded: bool, simd_flags: u32) -> Self {
        let mut status_flags = simd_flags;
        if mlock_degraded {
            status_flags |= STATUS_MLOCK_DEGRADED;
        } else {
            status_flags |= STATUS_MLOCK_ACTIVE;
        }
        if config.privacy_strict {
            status_flags |= STATUS_PRIVACY_STRICT;
        }

        Self {
            config,
            status_flags,
            frames_encoded: 0,
            frames_decoded: 0,
            drift_fill_ema: spsc::TARGET_FILL_SAMPLES,
        }
    }

    #[inline]
    pub const fn status_flags(&self) -> u32 {
        self.status_flags
    }

    #[inline]
    pub const fn is_mlock_active(&self) -> bool {
        (self.status_flags & STATUS_MLOCK_ACTIVE) != 0
    }

    #[inline]
    pub const fn is_mlock_degraded(&self) -> bool {
        (self.status_flags & STATUS_MLOCK_DEGRADED) != 0
    }

    #[inline]
    pub const fn is_privacy_strict(&self) -> bool {
        (self.status_flags & STATUS_PRIVACY_STRICT) != 0
    }
}

struct ChannelDsp {
    in_resampler: PolyphaseResampler,
    far_resampler: PolyphaseResampler,
    out_resampler: PolyphaseResampler,
    filter: AntiFingerprintFilterChain,
    dither: TpdfDither,
    aec: AcousticEchoCanceller,
    ns: NoiseSuppressor,
    agc: AgcLimiter,
    in_fifo: [f32; RESAMP_FIFO_CAP],
    in_fifo_len: usize,
    far_fifo: [f32; RESAMP_FIFO_CAP],
    far_fifo_len: usize,
    out_fifo: [f32; RESAMP_FIFO_CAP],
    out_fifo_len: usize,
    resamp_tmp: [f32; RESAMP_FIFO_CAP],
}

impl ChannelDsp {
    fn new(
        arena: &mut ArenaPool,
        input_rate: u32,
        privacy_strict: bool,
        bypass_vocal_eq: bool,
        channel_idx: u64,
    ) -> Result<Box<Self>, Error> {
        let in_resampler = PolyphaseResampler::new(input_rate, INTERNAL_SAMPLE_RATE)?;
        let far_resampler = PolyphaseResampler::new(input_rate, INTERNAL_SAMPLE_RATE)?;
        let out_resampler = PolyphaseResampler::new(INTERNAL_SAMPLE_RATE, input_rate)?;

        // In `privacy_strict = true` mode, select the linear-phase symmetric brickwall FIR
        // backed by `ArenaPool` so ultrasonic beacons >= 21.5 kHz are attenuated by > 65 dB
        // while keeping < 0.05 dB passband ripple and flat FIR group delay up to 19.5 kHz.
        let filter = if privacy_strict {
            AntiFingerprintFilterChain::new_brickwall_fir_in_arena(arena)?
                .with_bypass_vocal_eq(bypass_vocal_eq)
        } else {
            AntiFingerprintFilterChain::new().with_bypass_vocal_eq(bypass_vocal_eq)
        };

        let seq = DITHER_INSTANCE_SEQ.fetch_add(1, Ordering::Relaxed);
        let seed = seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (channel_idx
                .wrapping_add(1)
                .wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ (input_rate as u64);

        Ok(Box::new(Self {
            in_resampler,
            far_resampler,
            out_resampler,
            filter,
            dither: TpdfDither::from_u64_seed(seed),
            aec: AcousticEchoCanceller::new(),
            ns: NoiseSuppressor::new(),
            agc: AgcLimiter::new(),
            in_fifo: [0.0_f32; RESAMP_FIFO_CAP],
            in_fifo_len: 0,
            far_fifo: [0.0_f32; RESAMP_FIFO_CAP],
            far_fifo_len: 0,
            out_fifo: [0.0_f32; RESAMP_FIFO_CAP],
            out_fifo_len: 0,
            resamp_tmp: [0.0_f32; RESAMP_FIFO_CAP],
        }))
    }

    fn resample_into_48k(
        resampler: &mut PolyphaseResampler,
        fifo: &mut [f32; RESAMP_FIFO_CAP],
        fifo_len: &mut usize,
        resamp_tmp: &mut [f32; RESAMP_FIFO_CAP],
        src: &[f32],
        dst_48k: &mut [f32],
    ) {
        let produced = resampler.process(src, resamp_tmp);
        let copy_len = produced.min(RESAMP_FIFO_CAP.saturating_sub(*fifo_len));
        fifo[*fifo_len..*fifo_len + copy_len].copy_from_slice(&resamp_tmp[..copy_len]);
        *fifo_len += copy_len;
        resamp_tmp[..produced].zeroize();

        let need = dst_48k.len();
        if *fifo_len >= need {
            dst_48k.copy_from_slice(&fifo[..need]);
            let rem = *fifo_len - need;
            if rem > 0 {
                fifo.copy_within(need..*fifo_len, 0);
            }
            fifo[rem..*fifo_len].zeroize();
            *fifo_len = rem;
        } else {
            let avail = *fifo_len;
            dst_48k[..avail].copy_from_slice(&fifo[..avail]);
            let fill = if avail > 0 { fifo[avail - 1] } else { 0.0_f32 };
            dst_48k[avail..].fill(fill);
            fifo[..avail].zeroize();
            *fifo_len = 0;
        }
    }

    fn process_48k_subframes(
        &mut self,
        work_48k: &mut [f32],
        far_48k: Option<&[f32]>,
        privacy_strict: bool,
        bypass_vocal_eq: bool,
    ) {
        let num_subframes = work_48k.len() / FRAME_SAMPLES_10MS;
        for sf in 0..num_subframes {
            let start = sf * FRAME_SAMPLES_10MS;
            let end = start + FRAME_SAMPLES_10MS;
            let frame = &mut work_48k[start..end];

            // Stage 1: Anti-fingerprinting HPF/LPF (+ optional broadcast vocal EQ) + -126 dBFS TPDF dither
            self.filter.process_in_place(frame);
            if privacy_strict {
                self.dither.process_in_place(frame);
            }

            // Stage 2: PBFDAF Acoustic Echo Canceller (active when far-end reference is supplied)
            if let Some(far_slice) = far_48k {
                self.aec.process_frame(frame, &far_slice[start..end]);
            }

            // Stage 3: Hybrid Bark + INT8 GRU Neural Noise Suppression
            self.ns.process_frame(frame);

            // Stage 4: Broadcast vocal conditioning + VAD-gated RMS AGC + 2 ms lookahead limiter
            self.agc
                .process_frame_with_bypass(frame, self.ns.last_band_gains(), bypass_vocal_eq);
        }
    }

    fn reset(&mut self) {
        self.in_resampler.reset();
        self.far_resampler.reset();
        self.out_resampler.reset();
        self.filter.reset();
        self.dither.reset();
        self.aec.reset();
        self.ns.reset();
        self.agc.reset();
        self.in_fifo.zeroize();
        self.in_fifo_len = 0;
        self.far_fifo.zeroize();
        self.far_fifo_len = 0;
        self.out_fifo.zeroize();
        self.out_fifo_len = 0;
        self.resamp_tmp.zeroize();
    }
}

impl Zeroize for ChannelDsp {
    fn zeroize(&mut self) {
        self.reset();
    }
}

impl Drop for ChannelDsp {
    fn drop(&mut self) {
        self.zeroize();
    }
}

/// Complete real-time privacy DSP + pure-Rust Opus codec pipeline.
///
/// Pre-allocates the 256 KiB page-locked [`ArenaPool`], FFT planners, resamplers,
/// neural noise suppressor, AEC, AGC/limiter, Opus encoder/decoder, and planar
/// working buffers in [`DiamPipeline::new`]. All hot-path methods execute with
/// **zero heap allocations**, **zero mutexes**, **zero syscalls**, and **zero panics**.
pub struct DiamPipeline {
    state: PipelineState,
    ch0: Box<ChannelDsp>,
    ch1: Option<Box<ChannelDsp>>,
    encoder: Box<Encoder>,
    decoder: Box<Decoder>,
    jitter: Box<JitterBuffer>,
    audio_route_device_ids: (i32, i32),
    io_planar: Box<[[f32; MAX_FRAME_48K]; 2]>,
    far_io_planar: Box<[[f32; MAX_FRAME_48K]; 2]>,
    work_48k: Box<[[f32; MAX_FRAME_48K]; 2]>,
    far_48k: Box<[[f32; MAX_FRAME_48K]; 2]>,
    // Keep `arena` last so all arena-backed fields (`ch0`, `ch1`, `jitter`) drop before
    // `ArenaPool::drop` volatile-zeroizes and deallocates the backing memory.
    arena: ArenaPool,
}

impl DiamPipeline {
    /// Creates a new page-locked, zeroized real-time DSP + Opus pipeline instance.
    pub fn new(config: PipelineConfig) -> Result<Self, Error> {
        config.validate()?;

        let mut arena = ArenaPool::new()?;
        let state = PipelineState::new(config, arena.mlock_degraded(), crate::simd::diag_flag());

        let opus_cfg = OpusConfig::for_pipeline(
            config.channels,
            config.frame_ms,
            config.bitrate_bps,
            config.fixed_packet_bytes,
            config.privacy_strict,
        )
        .map_err(map_codec_error)?;

        let encoder = Box::new(Encoder::new(opus_cfg).map_err(map_codec_error)?);
        let decoder = Box::new(Decoder::new(opus_cfg).map_err(map_codec_error)?);
        let jitter = Box::new(JitterBuffer::new(&mut arena, config.frame_ms)?);

        let ch0 = ChannelDsp::new(
            &mut arena,
            config.input_sample_rate,
            config.privacy_strict,
            config.bypass_vocal_eq,
            0,
        )?;
        let ch1 = if config.channels == 2 {
            Some(ChannelDsp::new(
                &mut arena,
                config.input_sample_rate,
                config.privacy_strict,
                config.bypass_vocal_eq,
                1,
            )?)
        } else {
            None
        };

        Ok(Self {
            state,
            ch0,
            ch1,
            encoder,
            decoder,
            jitter,
            audio_route_device_ids: (0, 0),
            io_planar: Box::new([[0.0_f32; MAX_FRAME_48K]; 2]),
            far_io_planar: Box::new([[0.0_f32; MAX_FRAME_48K]; 2]),
            work_48k: Box::new([[0.0_f32; MAX_FRAME_48K]; 2]),
            far_48k: Box::new([[0.0_f32; MAX_FRAME_48K]; 2]),
            arena,
        })
    }

    /// Returns the diagnostic bitmask (`STATUS_MLOCK_*`, `STATUS_SIMD_*`, `STATUS_PRIVACY_STRICT`).
    #[inline]
    pub const fn diag_flags(&self) -> u32 {
        self.state.status_flags()
    }

    /// Returns a snapshot of the pipeline configuration and telemetry state.
    #[inline]
    pub const fn state(&self) -> &PipelineState {
        &self.state
    }

    /// Returns a reference to the backing 256 KiB page-locked [`ArenaPool`].
    #[inline]
    pub const fn arena(&self) -> &ArenaPool {
        &self.arena
    }

    /// Real-time safe encode path:
    /// - Zero allocations, zero mutexes, zero syscalls.
    /// - Mutates & volatile-zeroizes `near_end_pcm` in-place when `privacy_strict == true`.
    /// - `far_end_ref` may be `None` when AEC is disabled for this frame.
    pub fn process_encode(
        &mut self,
        near_end_pcm: &mut [f32],
        far_end_ref: Option<&[f32]>,
        out_packet: &mut [u8],
    ) -> Result<usize, Error> {
        let _ftz = FtzGuard::enter();

        let cfg = self.state.config;
        let channels = cfg.channels as usize;
        let io_samples = cfg.io_samples_per_channel();
        let n48 = cfg.internal_samples_per_channel();
        let expected_len = io_samples * channels;

        if near_end_pcm.len() != expected_len {
            if cfg.privacy_strict {
                near_end_pcm.zeroize();
            }
            return Err(Error::InvalidArg);
        }
        if let Some(far) = far_end_ref
            && far.len() != expected_len
        {
            if cfg.privacy_strict {
                near_end_pcm.zeroize();
            }
            return Err(Error::InvalidArg);
        }
        if cfg.fixed_packet_bytes > 0 && out_packet.len() < cfg.fixed_packet_bytes as usize {
            if cfg.privacy_strict {
                near_end_pcm.zeroize();
            }
            return Err(Error::BufferTooSmall);
        }

        // De-interleave near-end (and optional far-end) into pre-allocated planar buffers.
        if channels == 1 {
            self.io_planar[0][..io_samples].copy_from_slice(near_end_pcm);
            if let Some(far) = far_end_ref {
                self.far_io_planar[0][..io_samples].copy_from_slice(far);
            }
        } else {
            for i in 0..io_samples {
                self.io_planar[0][i] = near_end_pcm[2 * i];
                self.io_planar[1][i] = near_end_pcm[2 * i + 1];
            }
            if let Some(far) = far_end_ref {
                for i in 0..io_samples {
                    self.far_io_planar[0][i] = far[2 * i];
                    self.far_io_planar[1][i] = far[2 * i + 1];
                }
            }
        }

        let need_resample = cfg.input_sample_rate != INTERNAL_SAMPLE_RATE
            || self.ch0.in_resampler.current_drift_trim() != 0.0;

        // Resample to 48 kHz (or direct 1:1 copy at 48 kHz with 0 drift trim) and run DSP Stages 1-4.
        if need_resample {
            ChannelDsp::resample_into_48k(
                &mut self.ch0.in_resampler,
                &mut self.ch0.in_fifo,
                &mut self.ch0.in_fifo_len,
                &mut self.ch0.resamp_tmp,
                &self.io_planar[0][..io_samples],
                &mut self.work_48k[0][..n48],
            );
            if far_end_ref.is_some() {
                ChannelDsp::resample_into_48k(
                    &mut self.ch0.far_resampler,
                    &mut self.ch0.far_fifo,
                    &mut self.ch0.far_fifo_len,
                    &mut self.ch0.resamp_tmp,
                    &self.far_io_planar[0][..io_samples],
                    &mut self.far_48k[0][..n48],
                );
            }
        } else {
            self.work_48k[0][..n48].copy_from_slice(&self.io_planar[0][..n48]);
            if far_end_ref.is_some() {
                self.far_48k[0][..n48].copy_from_slice(&self.far_io_planar[0][..n48]);
            }
        }

        let far0 = if far_end_ref.is_some() {
            Some(&self.far_48k[0][..n48])
        } else {
            None
        };
        self.ch0.process_48k_subframes(
            &mut self.work_48k[0][..n48],
            far0,
            cfg.privacy_strict,
            cfg.bypass_vocal_eq,
        );

        if let Some(ch1_dsp) = self.ch1.as_mut() {
            let need_resamp_1 = cfg.input_sample_rate != INTERNAL_SAMPLE_RATE
                || ch1_dsp.in_resampler.current_drift_trim() != 0.0;
            if need_resamp_1 {
                ChannelDsp::resample_into_48k(
                    &mut ch1_dsp.in_resampler,
                    &mut ch1_dsp.in_fifo,
                    &mut ch1_dsp.in_fifo_len,
                    &mut ch1_dsp.resamp_tmp,
                    &self.io_planar[1][..io_samples],
                    &mut self.work_48k[1][..n48],
                );
                if far_end_ref.is_some() {
                    ChannelDsp::resample_into_48k(
                        &mut ch1_dsp.far_resampler,
                        &mut ch1_dsp.far_fifo,
                        &mut ch1_dsp.far_fifo_len,
                        &mut ch1_dsp.resamp_tmp,
                        &self.far_io_planar[1][..io_samples],
                        &mut self.far_48k[1][..n48],
                    );
                }
            } else {
                self.work_48k[1][..n48].copy_from_slice(&self.io_planar[1][..n48]);
                if far_end_ref.is_some() {
                    self.far_48k[1][..n48].copy_from_slice(&self.far_io_planar[1][..n48]);
                }
            }

            let far1 = if far_end_ref.is_some() {
                Some(&self.far_48k[1][..n48])
            } else {
                None
            };
            ch1_dsp.process_48k_subframes(
                &mut self.work_48k[1][..n48],
                far1,
                cfg.privacy_strict,
                cfg.bypass_vocal_eq,
            );
        }

        // Stage 6: Pure-Rust Opus Fullband Encode + Constant-Size Padding
        let encode_res = if channels == 2 {
            self.encoder.encode_planar(
                &self.work_48k[0][..n48],
                Some(&self.work_48k[1][..n48]),
                out_packet,
            )
        } else {
            self.encoder
                .encode_planar(&self.work_48k[0][..n48], None, out_packet)
        }
        .map_err(map_codec_error);

        // Mandatory privacy scrubbing of scratchpads and caller input PCM
        self.scrub_work_buffers();
        if cfg.privacy_strict {
            near_end_pcm.zeroize();
        }

        if encode_res.is_ok() {
            self.state.frames_encoded = self.state.frames_encoded.saturating_add(1);
        }
        encode_res
    }

    /// Real-time safe decode path:
    /// - Decodes fixed-size padded Opus packet into interleaved `out_pcm` (or invokes PLC on `None`).
    /// - Scrubs `in_packet` in-place when `scrub_input_packet == true`.
    /// - Returns total `f32` samples written to `out_pcm` (`samples_per_channel * channels`).
    pub fn process_decode(
        &mut self,
        mut in_packet: Option<&mut [u8]>,
        scrub_input_packet: bool,
        out_pcm: &mut [f32],
    ) -> Result<usize, Error> {
        let _ftz = FtzGuard::enter();

        let cfg = self.state.config;
        let channels = cfg.channels as usize;
        let io_samples = cfg.io_samples_per_channel();
        let n48 = cfg.internal_samples_per_channel();
        let total_out_samples = io_samples * channels;

        if out_pcm.len() < total_out_samples {
            if scrub_input_packet && let Some(pkt) = in_packet.as_deref_mut() {
                pkt.zeroize();
            }
            return Err(Error::BufferTooSmall);
        }

        let decode_res = {
            let pkt_slice = in_packet.as_deref();
            if channels == 2 {
                let (w0, w1) = self.work_48k.split_at_mut(1);
                self.decoder
                    .decode_planar(pkt_slice, &mut w0[0][..n48], Some(&mut w1[0][..n48]))
            } else {
                self.decoder
                    .decode_planar(pkt_slice, &mut self.work_48k[0][..n48], None)
            }
        }
        .map_err(map_codec_error);

        if scrub_input_packet && let Some(pkt) = in_packet {
            pkt.zeroize();
        }

        if let Err(err) = decode_res {
            self.scrub_work_buffers();
            return Err(err);
        }

        let total_out = self.finish_decoded_48k_to_pcm(out_pcm);
        self.state.frames_decoded = self.state.frames_decoded.saturating_add(1);
        Ok(total_out)
    }

    #[inline]
    fn finish_decoded_48k_to_pcm(&mut self, out_pcm: &mut [f32]) -> usize {
        let cfg = self.state.config;
        let channels = cfg.channels as usize;
        let io_samples = cfg.io_samples_per_channel();
        let n48 = cfg.internal_samples_per_channel();
        let total_out_samples = io_samples * channels;

        let need_resample = cfg.input_sample_rate != INTERNAL_SAMPLE_RATE
            || self.ch0.out_resampler.current_drift_trim() != 0.0;

        if need_resample {
            ChannelDsp::resample_into_48k(
                &mut self.ch0.out_resampler,
                &mut self.ch0.out_fifo,
                &mut self.ch0.out_fifo_len,
                &mut self.ch0.resamp_tmp,
                &self.work_48k[0][..n48],
                &mut self.io_planar[0][..io_samples],
            );
        } else {
            self.io_planar[0][..io_samples].copy_from_slice(&self.work_48k[0][..io_samples]);
        }

        if let Some(ch1_dsp) = self.ch1.as_mut() {
            let need_resamp_1 = cfg.input_sample_rate != INTERNAL_SAMPLE_RATE
                || ch1_dsp.out_resampler.current_drift_trim() != 0.0;
            if need_resamp_1 {
                ChannelDsp::resample_into_48k(
                    &mut ch1_dsp.out_resampler,
                    &mut ch1_dsp.out_fifo,
                    &mut ch1_dsp.out_fifo_len,
                    &mut ch1_dsp.resamp_tmp,
                    &self.work_48k[1][..n48],
                    &mut self.io_planar[1][..io_samples],
                );
            } else {
                self.io_planar[1][..io_samples].copy_from_slice(&self.work_48k[1][..io_samples]);
            }
        }

        if channels == 1 {
            out_pcm[..io_samples].copy_from_slice(&self.io_planar[0][..io_samples]);
        } else {
            for i in 0..io_samples {
                out_pcm[2 * i] = self.io_planar[0][i];
                out_pcm[2 * i + 1] = self.io_planar[1][i];
            }
        }

        self.scrub_work_buffers();
        total_out_samples
    }

    /// Inserts a QUIC datagram packet into the arena-backed [`JitterBuffer`] with zero heap
    /// allocations. Updates adaptive jitter estimates on arrival.
    pub fn push_jitter_packet(
        &mut self,
        seq: u32,
        timestamp_48k: u32,
        arrival_us: u64,
        packet: &[u8],
    ) -> Result<bool, Error> {
        let accepted = self
            .jitter
            .push_packet(seq, timestamp_48k, arrival_us, packet)?;
        let _ = self.report_buffer_fill(
            self.jitter.current_fill_samples_48k(),
            self.jitter.target_fill_samples_48k(),
        );
        Ok(accepted)
    }

    /// Pops and decodes the next playout frame from [`JitterBuffer`], invoking LBRR FEC when
    /// packet `N` is missing and `N + 1` is available, or PLC when both are missing.
    ///
    /// During initial pre-roll (`PopOutcome::Buffering`), zero-fills `out_pcm[..io_samples * ch]`.
    /// Consumed packet slots are volatile-zeroized immediately and current queue fill depth is
    /// fed into Stage 5's PI clock-drift controller.
    pub fn pop_jitter_frame(&mut self, out_pcm: &mut [f32]) -> Result<PopOutcome, Error> {
        let _ftz = FtzGuard::enter();

        let cfg = self.state.config;
        let channels = cfg.channels as usize;
        let io_samples = cfg.io_samples_per_channel();
        let n48 = cfg.internal_samples_per_channel();
        let total_out_samples = io_samples * channels;

        if out_pcm.len() < total_out_samples {
            return Err(Error::BufferTooSmall);
        }

        let decoder = &mut self.decoder;
        let work_48k = &mut self.work_48k;
        let outcome = self.jitter.pop_frame_with(|pkt_opt, is_fec| {
            let res = match (pkt_opt, is_fec) {
                (Some(pkt), true) => {
                    if channels == 2 {
                        let (w0, w1) = work_48k.split_at_mut(1);
                        decoder.decode_fec_planar(pkt, &mut w0[0][..n48], Some(&mut w1[0][..n48]))
                    } else {
                        decoder.decode_fec_planar(pkt, &mut work_48k[0][..n48], None)
                    }
                }
                (pkt, false) => {
                    let pkt_ref = pkt.as_deref();
                    if channels == 2 {
                        let (w0, w1) = work_48k.split_at_mut(1);
                        decoder.decode_planar(pkt_ref, &mut w0[0][..n48], Some(&mut w1[0][..n48]))
                    } else {
                        decoder.decode_planar(pkt_ref, &mut work_48k[0][..n48], None)
                    }
                }
                (None, true) => unreachable!(),
            };
            res.map_err(map_codec_error)
        });

        let outcome = match outcome {
            Ok(out) => out,
            Err(err) => {
                self.scrub_work_buffers();
                return Err(err);
            }
        };

        let _ = self.report_buffer_fill(
            self.jitter.current_fill_samples_48k(),
            self.jitter.target_fill_samples_48k(),
        );

        match outcome {
            PopOutcome::Buffering => {
                out_pcm[..total_out_samples].zeroize();
                self.scrub_work_buffers();
                Ok(PopOutcome::Buffering)
            }
            PopOutcome::Decoded(_) => {
                let written = self.finish_decoded_48k_to_pcm(out_pcm);
                self.state.frames_decoded = self.state.frames_decoded.saturating_add(1);
                Ok(PopOutcome::Decoded(written))
            }
            PopOutcome::Fec(_) => {
                let written = self.finish_decoded_48k_to_pcm(out_pcm);
                self.state.frames_decoded = self.state.frames_decoded.saturating_add(1);
                Ok(PopOutcome::Fec(written))
            }
            PopOutcome::Plc(_) => {
                let written = self.finish_decoded_48k_to_pcm(out_pcm);
                self.state.frames_decoded = self.state.frames_decoded.saturating_add(1);
                Ok(PopOutcome::Plc(written))
            }
        }
    }

    /// Stores the active capture and render hardware device IDs (`0 = unspecified`)
    /// without resetting cryptographic, DSP filter, or codec state.
    #[inline]
    pub fn set_audio_route_device_ids(&mut self, capture_device_id: i32, render_device_id: i32) {
        self.audio_route_device_ids = (capture_device_id, render_device_id);
    }

    /// Returns the currently stored `(capture_device_id, render_device_id)`.
    #[inline]
    pub const fn audio_route_device_ids(&self) -> (i32, i32) {
        self.audio_route_device_ids
    }

    /// Returns a read-only reference to the internal arena-backed [`JitterBuffer`].
    #[inline]
    pub const fn jitter(&self) -> &JitterBuffer {
        &self.jitter
    }

    /// Registers an atomic drop-audit counter that records remaining non-zero bytes in
    /// the 256 KiB backing arena during [`Drop`].
    #[doc(hidden)]
    pub fn set_arena_drop_audit_counter(
        &mut self,
        counter: alloc::sync::Arc<core::sync::atomic::AtomicUsize>,
    ) {
        self.arena.set_drop_audit_counter(counter);
    }

    /// Updates SPSC ring-buffer fill level telemetry for fractional clock-drift compensation
    /// without allocating heap memory.
    pub fn report_buffer_fill(
        &mut self,
        current_fill_samples: usize,
        target_fill_samples: usize,
    ) -> Result<(), Error> {
        let fill_f32 = current_fill_samples as f32;
        self.state.drift_fill_ema += spsc::DRIFT_EMA_ALPHA * (fill_f32 - self.state.drift_fill_ema);
        let err = fill_f32 - (target_fill_samples as f32);

        self.ch0.in_resampler.update_drift(err);
        self.ch0.far_resampler.update_drift(err);
        self.ch0.out_resampler.update_drift(err);
        if let Some(ch1_dsp) = self.ch1.as_mut() {
            ch1_dsp.in_resampler.update_drift(err);
            ch1_dsp.far_resampler.update_drift(err);
            ch1_dsp.out_resampler.update_drift(err);
        }
        Ok(())
    }

    /// Resets all filter states, codec overlap, and scrubs intermediate scratchpads
    /// without reallocating memory.
    pub fn reset(&mut self) -> Result<(), Error> {
        self.ch0.reset();
        if let Some(ch1_dsp) = self.ch1.as_mut() {
            ch1_dsp.reset();
        }
        self.encoder.reset();
        self.decoder.reset();
        self.jitter.reset();
        self.scrub_work_buffers();
        self.state.frames_encoded = 0;
        self.state.frames_decoded = 0;
        self.state.drift_fill_ema = spsc::TARGET_FILL_SAMPLES;
        Ok(())
    }

    #[inline]
    fn scrub_work_buffers(&mut self) {
        self.io_planar[0].zeroize();
        self.io_planar[1].zeroize();
        self.far_io_planar[0].zeroize();
        self.far_io_planar[1].zeroize();
        self.work_48k[0].zeroize();
        self.work_48k[1].zeroize();
        self.far_48k[0].zeroize();
        self.far_48k[1].zeroize();
    }
}

impl Zeroize for DiamPipeline {
    fn zeroize(&mut self) {
        let _ = self.reset();
    }
}

impl Drop for DiamPipeline {
    fn drop(&mut self) {
        self.zeroize();
    }
}
