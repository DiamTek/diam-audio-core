#![deny(unsafe_code)]

use core::f64::consts::PI;
use std::fs::File;
use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};
use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use diam_audio_core::{
    ABI_VERSION, DiamPipeline, Error as CoreError, INTERNAL_SAMPLE_RATE, PipelineConfig,
    STATUS_MLOCK_ACTIVE, STATUS_MLOCK_DEGRADED, STATUS_PRIVACY_STRICT,
    arena::ArenaPool,
    simd::{self, SimdIsa},
    spsc::{SpscRingBuffer, TARGET_FILL_SAMPLES},
};
use diam_audio_io::{AudioDevice, AudioStreamConfig, IoError, SpscBridge};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use thiserror::Error;
use zeroize::Zeroize;

const DOPUS_MAGIC: &[u8; 8] = b"DIAMOPUS";
const DOPUS_VERSION: u16 = 1;
const DOPUS_HEADER_LEN: usize = 18;
const FFT_SIZE: usize = 2048;
const FFT_HOP: usize = 1024;
const ULTRASONIC_CUTOFF_HZ: f64 = 20_500.0;
const PASSBAND_MIN_HZ: f64 = 20.0;
const PASSBAND_MAX_HZ: f64 = 20_000.0;
const ULTRASONIC_MAX_DB: f64 = -65.0;
const RT_P9999_BUDGET_MS: f64 = 2.0;

#[derive(Debug, Error)]
enum CliError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("WAV error: {0}")]
    Wav(#[from] hound::Error),
    #[error("DSP pipeline error: {0}")]
    Core(CoreError),
    #[error("audio I/O error: {0}")]
    AudioIo(#[from] IoError),
    #[error("invalid argument: {0}")]
    InvalidArg(String),
    #[error("invalid .dopus container: {0}")]
    InvalidContainer(String),
    #[error("privacy invariant failed: {0}")]
    PrivacyViolation(String),
    #[error("real-time deadline budget exceeded: {0}")]
    BudgetExceeded(String),
}

impl From<CoreError> for CliError {
    fn from(value: CoreError) -> Self {
        Self::Core(value)
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "diam-audio",
    version,
    about = "DiamTek real-time privacy DSP & constant-size Opus CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Process WAV through full privacy DSP graph + constant-size Opus container (.dopus)
    Process {
        #[arg(long)]
        input: PathBuf,
        #[arg(long = "ref")]
        far_ref: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 10)]
        frame_ms: u32,
        #[arg(long, default_value_t = 64_000)]
        bitrate: u32,
        #[arg(long, default_value_t = 120)]
        pad_bytes: u32,
        #[arg(long)]
        privacy_strict: bool,
    },
    /// Decode .dopus container back to 32-bit float WAV (with simulated packet-loss PLC)
    Decode {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 0.0)]
        simulate_loss_pct: f32,
    },
    /// Verify packet-length constancy and ultrasonic suppression (< -65 dB above 20.5 kHz)
    VerifyPrivacy {
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value_t = 80)]
        expected_packet_bytes: u16,
    },
    /// Run real-time single-frame latency & jitter benchmark
    Bench {
        #[arg(long, default_value_t = 48_000)]
        sample_rate: u32,
        #[arg(long, default_value_t = 10)]
        frame_ms: u32,
        #[arg(long, default_value_t = 50_000)]
        iterations: usize,
        #[arg(long, default_value_t = RT_P9999_BUDGET_MS)]
        budget_ms: f64,
    },
    /// Inspect ABI version, active SIMD ISA, arena page-lock status, and privacy_strict support
    Inspect,
    /// Run live full-duplex hardware audio loopback or UDP peer streaming over diam-audio-io
    Live {
        #[arg(long)]
        loopback: bool,
        #[arg(long)]
        udp_peer: Option<String>,
        #[arg(long)]
        bind: Option<String>,
        #[arg(long, default_value_t = 48_000)]
        sample_rate: u32,
        #[arg(long, default_value_t = 1)]
        channels: u32,
        #[arg(long, default_value_t = 10)]
        frame_ms: u32,
        #[arg(long, default_value_t = 64_000)]
        bitrate: u32,
        #[arg(long, default_value_t = 120)]
        pad_bytes: u32,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        privacy_strict: bool,
        #[arg(long, default_value_t = 0.0)]
        duration_secs: f32,
        /// Write decoded speaker output to a 32-bit float WAV file for offline listening
        #[arg(long)]
        record_out: Option<PathBuf>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DopusHeader {
    version: u16,
    sample_rate: u32,
    channels: u8,
    frame_ms: u8,
    fixed_packet_bytes: u16,
}

impl DopusHeader {
    fn encode(self) -> [u8; DOPUS_HEADER_LEN] {
        let mut hdr = [0_u8; DOPUS_HEADER_LEN];
        hdr[0..8].copy_from_slice(DOPUS_MAGIC);
        hdr[8..10].copy_from_slice(&self.version.to_le_bytes());
        hdr[10..14].copy_from_slice(&self.sample_rate.to_le_bytes());
        hdr[14] = self.channels;
        hdr[15] = self.frame_ms;
        hdr[16..18].copy_from_slice(&self.fixed_packet_bytes.to_le_bytes());
        hdr
    }

    fn decode(bytes: &[u8; DOPUS_HEADER_LEN]) -> Result<Self, CliError> {
        if &bytes[0..8] != DOPUS_MAGIC {
            return Err(CliError::InvalidContainer(
                "missing DIAMOPUS magic header".to_string(),
            ));
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != DOPUS_VERSION {
            return Err(CliError::InvalidContainer(format!(
                "unsupported .dopus version {version} (expected {DOPUS_VERSION})"
            )));
        }
        let sample_rate = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]);
        let channels = bytes[14];
        let frame_ms = bytes[15];
        let fixed_packet_bytes = u16::from_le_bytes([bytes[16], bytes[17]]);

        Ok(Self {
            version,
            sample_rate,
            channels,
            frame_ms,
            fixed_packet_bytes,
        })
    }
}

fn read_wav_f32(path: &Path) -> Result<(WavSpec, Vec<f32>), CliError> {
    let mut reader = WavReader::open(path)?;
    let spec = reader.spec();
    let total_samples = reader.len() as usize;
    let mut samples = Vec::with_capacity(total_samples);

    match spec.sample_format {
        SampleFormat::Float => {
            for sample in reader.samples::<f32>() {
                samples.push(sample?);
            }
        }
        SampleFormat::Int => {
            let shift = spec.bits_per_sample.saturating_sub(1).min(31);
            let scale = (1_i64 << shift) as f32;
            for sample in reader.samples::<i32>() {
                samples.push((sample? as f32) / scale);
            }
        }
    }

    Ok((spec, samples))
}

fn read_dopus_container(path: &Path) -> Result<(DopusHeader, Vec<Vec<u8>>), CliError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);

    let mut hdr_bytes = [0_u8; DOPUS_HEADER_LEN];
    reader.read_exact(&mut hdr_bytes).map_err(|e| {
        if e.kind() == ErrorKind::UnexpectedEof {
            CliError::InvalidContainer("truncated .dopus header".to_string())
        } else {
            CliError::Io(e)
        }
    })?;
    let header = DopusHeader::decode(&hdr_bytes)?;

    let mut packets = Vec::new();
    let mut len_buf = [0_u8; 2];
    loop {
        match reader.read(&mut len_buf[..1])? {
            0 => break,
            1 => {
                reader.read_exact(&mut len_buf[1..2]).map_err(|e| {
                    if e.kind() == ErrorKind::UnexpectedEof {
                        CliError::InvalidContainer("truncated packet length field".to_string())
                    } else {
                        CliError::Io(e)
                    }
                })?;
            }
            _ => unreachable!(),
        }

        let pkt_len = u16::from_le_bytes(len_buf) as usize;
        let mut pkt = vec![0_u8; pkt_len];
        reader.read_exact(&mut pkt).map_err(|e| {
            if e.kind() == ErrorKind::UnexpectedEof {
                CliError::InvalidContainer("truncated packet payload".to_string())
            } else {
                CliError::Io(e)
            }
        })?;
        packets.push(pkt);
    }

    Ok((header, packets))
}

fn run_process(
    input: &Path,
    far_ref: Option<&Path>,
    out: &Path,
    frame_ms: u32,
    bitrate: u32,
    pad_bytes: u32,
    privacy_strict: bool,
) -> Result<(), CliError> {
    if frame_ms != 10 && frame_ms != 20 {
        return Err(CliError::InvalidArg(format!(
            "--frame-ms must be 10 or 20, got {frame_ms}"
        )));
    }
    if pad_bytes > u16::MAX as u32 {
        return Err(CliError::InvalidArg(format!(
            "--pad-bytes exceeds u16 container limit: {pad_bytes}"
        )));
    }

    let (spec, mut near_samples) = read_wav_f32(input)?;
    let mut far_samples = if let Some(ref_path) = far_ref {
        let (ref_spec, samples) = read_wav_f32(ref_path)?;
        if ref_spec.sample_rate != spec.sample_rate || ref_spec.channels != spec.channels {
            return Err(CliError::InvalidArg(format!(
                "reference WAV format ({} Hz, {} ch) does not match input WAV ({} Hz, {} ch)",
                ref_spec.sample_rate, ref_spec.channels, spec.sample_rate, spec.channels
            )));
        }
        Some(samples)
    } else {
        None
    };

    let config = PipelineConfig {
        input_sample_rate: spec.sample_rate,
        channels: spec.channels as u32,
        frame_ms,
        bitrate_bps: bitrate,
        fixed_packet_bytes: pad_bytes,
        privacy_strict,
        bypass_vocal_eq: false,
    };
    let mut pipeline = DiamPipeline::new(config)?;

    let frame_samples = config.io_samples_per_channel() * (config.channels as usize);
    let max_pkt_cap = if pad_bytes > 0 {
        pad_bytes as usize
    } else {
        diam_audio_codec::MAX_PACKET_BYTES
    };

    let out_file = File::create(out)?;
    let mut writer = BufWriter::new(out_file);

    let header = DopusHeader {
        version: DOPUS_VERSION,
        sample_rate: spec.sample_rate,
        channels: spec.channels as u8,
        frame_ms: frame_ms as u8,
        fixed_packet_bytes: pad_bytes as u16,
    };
    writer.write_all(&header.encode())?;

    let mut near_frame = vec![0.0_f32; frame_samples];
    let mut far_frame = vec![0.0_f32; frame_samples];
    let mut pkt_buf = vec![0_u8; max_pkt_cap];

    let total_frames = if near_samples.is_empty() {
        0
    } else {
        near_samples.len().div_ceil(frame_samples)
    };

    for frame_idx in 0..total_frames {
        let start = frame_idx * frame_samples;
        let end = (start + frame_samples).min(near_samples.len());
        let copy_len = end - start;

        near_frame.fill(0.0_f32);
        near_frame[..copy_len].copy_from_slice(&near_samples[start..end]);
        near_samples[start..end].zeroize();

        let far_slice = if let Some(ref mut far_vec) = far_samples {
            far_frame.fill(0.0_f32);
            if start < far_vec.len() {
                let far_end = (start + frame_samples).min(far_vec.len());
                let far_copy = far_end - start;
                far_frame[..far_copy].copy_from_slice(&far_vec[start..far_end]);
                far_vec[start..far_end].zeroize();
            }
            Some(far_frame.as_slice())
        } else {
            None
        };

        let written = pipeline.process_encode(&mut near_frame, far_slice, &mut pkt_buf)?;
        near_frame.zeroize();
        far_frame.zeroize();

        let pkt_len_u16 = u16::try_from(written).map_err(|_| {
            CliError::InvalidContainer("encoded packet exceeded u16 length".to_string())
        })?;
        writer.write_all(&pkt_len_u16.to_le_bytes())?;
        writer.write_all(&pkt_buf[..written])?;
        pkt_buf.zeroize();
    }

    writer.flush()?;
    near_samples.zeroize();
    if let Some(ref mut far_vec) = far_samples {
        far_vec.zeroize();
    }

    println!(
        "Encoded {} frames ({} Hz, {} ch, {} ms, pad={} B, privacy_strict={}) -> {}",
        total_frames,
        spec.sample_rate,
        spec.channels,
        frame_ms,
        pad_bytes,
        privacy_strict,
        out.display()
    );
    Ok(())
}

fn should_drop_packet(accum: &mut f64, loss_prob: f64) -> bool {
    if loss_prob <= 0.0 {
        return false;
    }
    if loss_prob >= 1.0 {
        return true;
    }
    *accum += loss_prob;
    if *accum >= 1.0 {
        *accum -= 1.0;
        true
    } else {
        false
    }
}

fn run_decode(input: &Path, out: &Path, simulate_loss_pct: f32) -> Result<(), CliError> {
    if !(0.0..=100.0).contains(&simulate_loss_pct) || !simulate_loss_pct.is_finite() {
        return Err(CliError::InvalidArg(format!(
            "--simulate-loss-pct must be within [0.0, 100.0], got {simulate_loss_pct}"
        )));
    }

    let (header, mut packets) = read_dopus_container(input)?;
    let config = PipelineConfig {
        input_sample_rate: header.sample_rate,
        channels: header.channels as u32,
        frame_ms: header.frame_ms as u32,
        bitrate_bps: 48_000,
        fixed_packet_bytes: header.fixed_packet_bytes as u32,
        privacy_strict: header.fixed_packet_bytes != 0,
        bypass_vocal_eq: false,
    };
    let mut pipeline = DiamPipeline::new(config)?;

    let out_spec = WavSpec {
        channels: header.channels as u16,
        sample_rate: header.sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut wav_writer = WavWriter::create(out, out_spec)?;

    let frame_samples = config.io_samples_per_channel() * (config.channels as usize);
    let mut out_pcm = vec![0.0_f32; frame_samples];

    let loss_prob = (simulate_loss_pct as f64) / 100.0;
    let mut loss_accum = 0.0_f64;
    let mut dropped_frames = 0_usize;

    for pkt in packets.iter_mut() {
        let drop = should_drop_packet(&mut loss_accum, loss_prob);
        let decoded_samples = if drop {
            dropped_frames += 1;
            pkt.zeroize();
            pipeline.process_decode(None, false, &mut out_pcm)?
        } else {
            pipeline.process_decode(Some(pkt.as_mut_slice()), true, &mut out_pcm)?
        };

        for &sample in &out_pcm[..decoded_samples] {
            wav_writer.write_sample(sample)?;
        }
        out_pcm.zeroize();
    }

    wav_writer.finalize()?;
    packets.clear();

    println!(
        "Decoded {} frames ({} PLC frames at {:.2}% simulated loss, {} Hz, {} ch) -> {}",
        pipeline.state().frames_decoded,
        dropped_frames,
        simulate_loss_pct,
        header.sample_rate,
        header.channels,
        out.display()
    );
    Ok(())
}

/// In-place radix-2 Cooley-Tukey FFT on `re` and `im` (length must be a power of 2).
fn fft_radix2_in_place(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());

    // Bit-reversal permutation
    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2_usize;
    while len <= n {
        let half = len >> 1;
        let angle_step = -2.0 * PI / (len as f64);
        let wlen_re = angle_step.cos();
        let wlen_im = angle_step.sin();

        for start in (0..n).step_by(len) {
            let mut w_re = 1.0_f64;
            let mut w_im = 0.0_f64;
            for k in 0..half {
                let i0 = start + k;
                let i1 = i0 + half;
                let t_re = re[i1] * w_re - im[i1] * w_im;
                let t_im = re[i1] * w_im + im[i1] * w_re;
                re[i1] = re[i0] - t_re;
                im[i1] = im[i0] - t_im;
                re[i0] += t_re;
                im[i0] += t_im;

                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
        }
        len <<= 1;
    }
}

fn blackman_harris_window(len: usize) -> Vec<f64> {
    const A0: f64 = 0.35875;
    const A1: f64 = 0.48829;
    const A2: f64 = 0.14128;
    const A3: f64 = 0.01168;

    if len <= 1 {
        return vec![1.0; len];
    }
    let denom = (len - 1) as f64;
    (0..len)
        .map(|n| {
            let phase = 2.0 * PI * (n as f64) / denom;
            A0 - A1 * phase.cos() + A2 * (2.0 * phase).cos() - A3 * (3.0 * phase).cos()
        })
        .collect()
}

struct SpectralStats {
    passband_power: f64,
    ultrasonic_power: f64,
    max_block_ultrasonic_power: f64,
}

fn measure_channel_spectrum_48k(samples: &[f32]) -> SpectralStats {
    if samples.is_empty() {
        return SpectralStats {
            passband_power: 0.0,
            ultrasonic_power: 0.0,
            max_block_ultrasonic_power: 0.0,
        };
    }

    let win_full = blackman_harris_window(FFT_SIZE);
    let mut re = vec![0.0_f64; FFT_SIZE];
    let mut im = vec![0.0_f64; FFT_SIZE];

    let bin_hz = (INTERNAL_SAMPLE_RATE as f64) / (FFT_SIZE as f64);
    let pass_lo = (PASSBAND_MIN_HZ / bin_hz).ceil() as usize;
    let pass_hi = (PASSBAND_MAX_HZ / bin_hz).floor() as usize;
    let ultra_lo = (ULTRASONIC_CUTOFF_HZ / bin_hz).ceil() as usize;
    let nyquist_bin = FFT_SIZE / 2;

    let mut total_pass = 0.0_f64;
    let mut total_ultra = 0.0_f64;
    let mut max_ultra = 0.0_f64;
    let mut blocks = 0_usize;

    let mut analyze_block = |slice: &[f32], win: &[f64]| {
        re.fill(0.0);
        im.fill(0.0);
        let mut win_sq_sum = 0.0_f64;
        for (i, (&x, &w)) in slice.iter().zip(win.iter()).enumerate() {
            re[i] = (x as f64) * w;
            win_sq_sum += w * w;
        }
        if win_sq_sum <= 1.0e-18 {
            return;
        }
        fft_radix2_in_place(&mut re, &mut im);

        let norm = (FFT_SIZE as f64) * win_sq_sum;
        let mut block_pass = 0.0_f64;
        let mut block_ultra = 0.0_f64;

        for k in 1..=nyquist_bin {
            let weight = if k == nyquist_bin { 1.0 } else { 2.0 };
            let mag2 = re[k] * re[k] + im[k] * im[k];
            let p = weight * mag2 / norm;
            if k >= pass_lo && k <= pass_hi {
                block_pass += p;
            }
            if k >= ultra_lo {
                block_ultra += p;
            }
        }

        total_pass += block_pass;
        total_ultra += block_ultra;
        if block_ultra > max_ultra {
            max_ultra = block_ultra;
        }
        blocks += 1;
    };

    if samples.len() < FFT_SIZE {
        let short_win = blackman_harris_window(samples.len());
        analyze_block(samples, &short_win);
    } else {
        let mut offset = 0_usize;
        while offset + FFT_SIZE <= samples.len() {
            analyze_block(&samples[offset..offset + FFT_SIZE], &win_full);
            offset += FFT_HOP;
        }
        if offset < samples.len() && samples.len() > FFT_SIZE {
            let tail_start = samples.len() - FFT_SIZE;
            analyze_block(&samples[tail_start..], &win_full);
        }
    }

    if blocks == 0 {
        SpectralStats {
            passband_power: 0.0,
            ultrasonic_power: 0.0,
            max_block_ultrasonic_power: 0.0,
        }
    } else {
        SpectralStats {
            passband_power: total_pass / (blocks as f64),
            ultrasonic_power: total_ultra / (blocks as f64),
            max_block_ultrasonic_power: max_ultra,
        }
    }
}

fn run_verify_privacy(input: &Path, expected_packet_bytes: u16) -> Result<(), CliError> {
    let (header, mut packets) = read_dopus_container(input)?;
    if packets.is_empty() {
        return Err(CliError::PrivacyViolation(
            "container contains 0 packets".to_string(),
        ));
    }

    let lengths: Vec<usize> = packets.iter().map(Vec::len).collect();
    let min_len = *lengths.iter().min().unwrap_or(&0);
    let max_len = *lengths.iter().max().unwrap_or(&0);
    let mean_len = (lengths.iter().sum::<usize>() as f64) / (lengths.len() as f64);
    let var_len = lengths
        .iter()
        .map(|&l| {
            let d = (l as f64) - mean_len;
            d * d
        })
        .sum::<f64>()
        / (lengths.len() as f64);
    let stddev_len = var_len.sqrt();

    let expected = expected_packet_bytes as usize;
    if min_len != expected || max_len != expected || stddev_len != 0.0 {
        return Err(CliError::PrivacyViolation(format!(
            "packet length invariance violated: min={min_len}, max={max_len}, expected={expected}, stddev={stddev_len:.6}"
        )));
    }
    if header.fixed_packet_bytes != expected_packet_bytes {
        return Err(CliError::PrivacyViolation(format!(
            "header fixed_packet_bytes={} does not match expected={expected_packet_bytes}",
            header.fixed_packet_bytes
        )));
    }

    // Decode all frames at 48 kHz so the full 0..24 kHz spectrum can be inspected.
    let decode_cfg = PipelineConfig {
        input_sample_rate: INTERNAL_SAMPLE_RATE,
        channels: header.channels as u32,
        frame_ms: header.frame_ms as u32,
        bitrate_bps: 48_000,
        fixed_packet_bytes: header.fixed_packet_bytes as u32,
        privacy_strict: header.fixed_packet_bytes != 0,
        bypass_vocal_eq: false,
    };
    let mut pipeline = DiamPipeline::new(decode_cfg)?;
    let ch_count = decode_cfg.channels as usize;
    let frame_samples = decode_cfg.io_samples_per_channel() * ch_count;
    let mut out_pcm = vec![0.0_f32; frame_samples];

    let mut ch_buffers: Vec<Vec<f32>> = (0..ch_count)
        .map(|_| Vec::with_capacity(packets.len() * decode_cfg.io_samples_per_channel()))
        .collect();

    for pkt in packets.iter_mut() {
        let dec = pipeline.process_decode(Some(pkt.as_mut_slice()), true, &mut out_pcm)?;
        if ch_count == 1 {
            ch_buffers[0].extend_from_slice(&out_pcm[..dec]);
        } else {
            for frame in out_pcm[..dec].as_chunks::<2>().0 {
                ch_buffers[0].push(frame[0]);
                ch_buffers[1].push(frame[1]);
            }
        }
        out_pcm.zeroize();
    }
    packets.clear();

    // Trim initial 20 ms filter/MDCT startup transient when stream has >= 40 ms so steady-state
    // ultrasonic rejection is measured cleanly, while still analyzing short files in full.
    let trim_samples = if ch_buffers[0].len() >= 1920 { 960 } else { 0 };
    let mut sum_pass_power = 0.0_f64;
    let mut sum_ultra_power = 0.0_f64;
    let mut peak_ultra_power = 0.0_f64;

    for ch in &mut ch_buffers {
        let stats = measure_channel_spectrum_48k(&ch[trim_samples..]);
        sum_pass_power += stats.passband_power;
        sum_ultra_power += stats.ultrasonic_power;
        if stats.max_block_ultrasonic_power > peak_ultra_power {
            peak_ultra_power = stats.max_block_ultrasonic_power;
        }
        ch.zeroize();
    }

    let mean_pass_power = sum_pass_power / (ch_count as f64);
    let mean_ultra_power = sum_ultra_power / (ch_count as f64);

    // Fullscale sine reference power = 0.5 (amplitude 1.0).
    const FULLSCALE_SINE_POWER: f64 = 0.5;
    let ultra_dbfs = 10.0 * (mean_ultra_power.max(1.0e-18) / FULLSCALE_SINE_POWER).log10();
    let peak_ultra_dbfs = 10.0 * (peak_ultra_power.max(1.0e-18) / FULLSCALE_SINE_POWER).log10();
    let ultra_vs_pass_db = if mean_pass_power > 1.0e-12 {
        Some(10.0 * (mean_ultra_power.max(1.0e-18) / mean_pass_power).log10())
    } else {
        None
    };

    if ultra_dbfs >= ULTRASONIC_MAX_DB || peak_ultra_dbfs >= ULTRASONIC_MAX_DB {
        return Err(CliError::PrivacyViolation(format!(
            "ultrasonic energy > 20.5 kHz exceeded {ULTRASONIC_MAX_DB:.1} dB limit: mean={ultra_dbfs:.2} dBFS, peak_block={peak_ultra_dbfs:.2} dBFS"
        )));
    }
    if let Some(rel_db) = ultra_vs_pass_db {
        // When strong passband audio (>= -26 dBFS, power >= 2.5e-3) is present, also verify > 65 dB rejection relative to passband.
        if mean_pass_power >= 2.5e-3 && rel_db >= ULTRASONIC_MAX_DB {
            return Err(CliError::PrivacyViolation(format!(
                "ultrasonic energy > 20.5 kHz exceeded {ULTRASONIC_MAX_DB:.1} dB relative to passband: {rel_db:.2} dB"
            )));
        }
    }

    let rel_str = match ultra_vs_pass_db {
        Some(db) => format!("{db:.2} dB vs passband"),
        None => "N/A (silent passband)".to_string(),
    };

    println!(
        "PRIVACY VERIFIED: packets={}, min_len={}, max_len={}, stddev={:.6}, ultrasonic_gt_20_5kHz={:.2} dBFS (peak_block={:.2} dBFS, {})",
        lengths.len(),
        min_len,
        max_len,
        stddev_len,
        ultra_dbfs,
        peak_ultra_dbfs,
        rel_str
    );
    Ok(())
}

fn percentile_sorted(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * (pct / 100.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn run_bench(
    sample_rate: u32,
    frame_ms: u32,
    iterations: usize,
    budget_ms: f64,
) -> Result<(), CliError> {
    if iterations == 0 {
        return Err(CliError::InvalidArg(
            "--iterations must be >= 1".to_string(),
        ));
    }

    let config = PipelineConfig {
        input_sample_rate: sample_rate,
        channels: 1,
        frame_ms,
        bitrate_bps: 48_000,
        fixed_packet_bytes: 80,
        privacy_strict: true,
        bypass_vocal_eq: false,
    };
    let mut pipeline = DiamPipeline::new(config)?;
    let frame_samples = config.io_samples_per_channel();

    let mut template_pcm = vec![0.0_f32; frame_samples];
    for (i, sample) in template_pcm.iter_mut().enumerate() {
        let t = (i as f64) / (sample_rate as f64);
        *sample =
            (0.35 * (2.0 * PI * 1_000.0 * t).sin() + 0.15 * (2.0 * PI * 320.0 * t).sin()) as f32;
    }

    let mut work_pcm = vec![0.0_f32; frame_samples];
    let mut out_pkt = [0_u8; 80];

    // Short warmup to fault-in stack and instruction cache lines before timing.
    let warmup_iters = iterations.min(200);
    for _ in 0..warmup_iters {
        work_pcm.copy_from_slice(&template_pcm);
        let _ = pipeline.process_encode(&mut work_pcm, None, &mut out_pkt)?;
    }

    let mut latencies_us = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        work_pcm.copy_from_slice(&template_pcm);
        let t0 = Instant::now();
        let written = pipeline.process_encode(&mut work_pcm, None, &mut out_pkt)?;
        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        if written != 80 {
            return Err(CliError::PrivacyViolation(format!(
                "unexpected packet size {written} != 80"
            )));
        }
        latencies_us.push(elapsed_us);
    }

    work_pcm.zeroize();
    template_pcm.zeroize();
    out_pkt.zeroize();

    latencies_us.sort_by(|a, b| a.total_cmp(b));
    let min_us = latencies_us[0];
    let max_us = latencies_us[latencies_us.len() - 1];
    let mean_us = latencies_us.iter().sum::<f64>() / (latencies_us.len() as f64);
    let p50_us = percentile_sorted(&latencies_us, 50.0);
    let p99_us = percentile_sorted(&latencies_us, 99.0);
    let p999_us = percentile_sorted(&latencies_us, 99.9);
    let p9999_us = percentile_sorted(&latencies_us, 99.99);
    let p9999_ms = p9999_us / 1_000.0;

    println!(
        "diam-audio bench ({} Hz, {} ms, {} frames, isa={}):",
        sample_rate,
        frame_ms,
        iterations,
        isa_name(simd::active_isa())
    );
    println!(
        "  min={:.2} us ({:.4} ms)  mean={:.2} us ({:.4} ms)  p50={:.2} us ({:.4} ms)",
        min_us,
        min_us / 1_000.0,
        mean_us,
        mean_us / 1_000.0,
        p50_us,
        p50_us / 1_000.0
    );
    println!(
        "  p99={:.2} us ({:.4} ms)  p99.9={:.2} us ({:.4} ms)  p99.99={:.2} us ({:.4} ms)  max={:.2} us ({:.4} ms)",
        p99_us,
        p99_us / 1_000.0,
        p999_us,
        p999_us / 1_000.0,
        p9999_us,
        p9999_ms,
        max_us,
        max_us / 1_000.0
    );

    if budget_ms > 0.0 && p9999_ms >= budget_ms {
        return Err(CliError::BudgetExceeded(format!(
            "P99.99 latency {p9999_ms:.4} ms >= {budget_ms:.2} ms RT budget"
        )));
    }
    if budget_ms > 0.0 {
        println!(
            "RT BUDGET PASSED: P99.99 = {:.4} ms < {:.2} ms",
            p9999_ms, budget_ms
        );
    }
    Ok(())
}

const fn isa_name(isa: SimdIsa) -> &'static str {
    match isa {
        SimdIsa::Avx2 => "AVX2",
        SimdIsa::Neon => "NEON",
        SimdIsa::Scalar => "Scalar",
    }
}

fn run_inspect() -> Result<(), CliError> {
    let pipeline = DiamPipeline::new(PipelineConfig::default())?;
    let flags = pipeline.diag_flags();
    let isa = isa_name(simd::active_isa());
    let mlock_status = if (flags & STATUS_MLOCK_ACTIVE) != 0 {
        "MLOCK_ACTIVE"
    } else if (flags & STATUS_MLOCK_DEGRADED) != 0 {
        "MLOCK_DEGRADED"
    } else {
        "UNKNOWN"
    };
    let privacy_strict_supported = (flags & STATUS_PRIVACY_STRICT) != 0;

    println!("abi_version: 0x{ABI_VERSION:08X}");
    println!("simd_isa: {isa}");
    println!("arena_mlock: {mlock_status}");
    println!("privacy_strict: {privacy_strict_supported}");
    println!("diag_flags: 0x{flags:08X}");
    Ok(())
}

fn execute(cli: Cli) -> Result<(), CliError> {
    match cli.command {
        Commands::Process {
            input,
            far_ref,
            out,
            frame_ms,
            bitrate,
            pad_bytes,
            privacy_strict,
        } => run_process(
            &input,
            far_ref.as_deref(),
            &out,
            frame_ms,
            bitrate,
            pad_bytes,
            privacy_strict,
        ),
        Commands::Decode {
            input,
            out,
            simulate_loss_pct,
        } => run_decode(&input, &out, simulate_loss_pct),
        Commands::VerifyPrivacy {
            input,
            expected_packet_bytes,
        } => run_verify_privacy(&input, expected_packet_bytes),
        Commands::Bench {
            sample_rate,
            frame_ms,
            iterations,
            budget_ms,
        } => run_bench(sample_rate, frame_ms, iterations, budget_ms),
        Commands::Inspect => run_inspect(),
        Commands::Live {
            loopback,
            udp_peer,
            bind,
            sample_rate,
            channels,
            frame_ms,
            bitrate,
            pad_bytes,
            privacy_strict,
            duration_secs,
            record_out,
        } => run_live(LiveOptions {
            loopback,
            udp_peer,
            bind,
            sample_rate,
            channels,
            frame_ms,
            bitrate,
            pad_bytes,
            privacy_strict,
            duration_secs,
            record_out,
        }),
    }
}

#[derive(Debug, Clone)]
struct LiveOptions {
    loopback: bool,
    udp_peer: Option<String>,
    bind: Option<String>,
    sample_rate: u32,
    channels: u32,
    frame_ms: u32,
    bitrate: u32,
    pad_bytes: u32,
    privacy_strict: bool,
    duration_secs: f32,
    record_out: Option<PathBuf>,
}

fn open_platform_audio_device(
    config: AudioStreamConfig,
    bridge: SpscBridge,
) -> Result<Box<dyn AudioDevice>, IoError> {
    #[cfg(target_os = "windows")]
    {
        Ok(Box::new(diam_audio_io::wasapi::WasapiDevice::open(
            config, bridge,
        )?))
    }
    #[cfg(target_os = "android")]
    {
        Ok(Box::new(diam_audio_io::aaudio::AAudioDevice::open(
            config, bridge,
        )?))
    }
    #[cfg(target_os = "linux")]
    {
        Ok(Box::new(diam_audio_io::pipewire::PipeWireDevice::open(
            config, bridge,
        )?))
    }
    #[cfg(not(any(target_os = "windows", target_os = "android", target_os = "linux")))]
    {
        let _ = (config, bridge);
        Err(IoError::UnsupportedPlatform(
            "no native live audio backend on this OS",
        ))
    }
}

fn exchange_live_frame(
    pipeline: &mut DiamPipeline,
    near_pcm: &mut [f32],
    far_pcm: &mut [f32],
    out_pkt: &mut [u8],
    rx_pkt: &mut [u8],
    dec_pcm: &mut [f32],
    socket: Option<(&UdpSocket, &str)>,
) -> Result<(bool, bool), CliError> {
    // In loopback mode there is no remote speaker, so pass None as far_end_ref to avoid
    // AEC cancelling the user's own voice against itself.
    let far_ref: Option<&[f32]> = socket.as_ref().map(|_| far_pcm as &[f32]);
    let written = pipeline.process_encode(near_pcm, far_ref, out_pkt)?;
    let mut plc_invoked = false;
    let decoded_samples = match socket {
        None => {
            // Local full-duplex loopback: decode our own encoded constant-size frame.
            pipeline.process_decode(Some(&mut out_pkt[..written]), true, dec_pcm)?
        }
        Some((sock, peer_addr)) => {
            let _ = sock.send_to(&out_pkt[..written], peer_addr)?;
            out_pkt.zeroize();
            match sock.recv_from(rx_pkt) {
                Ok((n, _src)) if n > 0 => {
                    pipeline.process_decode(Some(&mut rx_pkt[..n]), true, dec_pcm)?
                }
                Ok(_) => {
                    plc_invoked = true;
                    pipeline.process_decode(None, false, dec_pcm)?
                }
                Err(err)
                    if err.kind() == ErrorKind::WouldBlock || err.kind() == ErrorKind::TimedOut =>
                {
                    plc_invoked = true;
                    pipeline.process_decode(None, false, dec_pcm)?
                }
                Err(err) => return Err(CliError::Io(err)),
            }
        }
    };
    let copy_n = decoded_samples.min(far_pcm.len());
    far_pcm[..copy_n].copy_from_slice(&dec_pcm[..copy_n]);
    Ok((true, plc_invoked))
}

fn run_live(opts: LiveOptions) -> Result<(), CliError> {
    if !opts.loopback && opts.udp_peer.is_none() {
        return Err(CliError::InvalidArg(
            "specify either --loopback or --udp-peer <ADDR>".to_string(),
        ));
    }
    if opts.loopback && opts.udp_peer.is_some() {
        return Err(CliError::InvalidArg(
            "--loopback and --udp-peer cannot be used simultaneously".to_string(),
        ));
    }
    if !opts.duration_secs.is_finite() || opts.duration_secs < 0.0 {
        return Err(CliError::InvalidArg(
            "--duration-secs must be >= 0.0".to_string(),
        ));
    }

    let config = PipelineConfig {
        input_sample_rate: opts.sample_rate,
        channels: opts.channels,
        frame_ms: opts.frame_ms,
        bitrate_bps: opts.bitrate,
        fixed_packet_bytes: opts.pad_bytes,
        privacy_strict: opts.privacy_strict,
        bypass_vocal_eq: false,
    };
    let mut pipeline = DiamPipeline::new(config)?;
    let frame_samples_per_ch = config.io_samples_per_channel();
    let frame_samples = frame_samples_per_ch * (config.channels as usize);
    let pkt_cap = if config.fixed_packet_bytes > 0 {
        config.fixed_packet_bytes as usize
    } else {
        diam_audio_codec::MAX_PACKET_BYTES
    };

    let io_cfg = AudioStreamConfig {
        sample_rate: config.input_sample_rate,
        channels: config.channels,
        frames_per_burst: frame_samples_per_ch as u32,
        ..Default::default()
    };

    let mut cap_arena = ArenaPool::new()?;
    let (cap_prod, mut cap_cons) = SpscRingBuffer::new_in_arena(&mut cap_arena)?.split();
    let mut ren_arena = ArenaPool::new()?;
    let (mut ren_prod, ren_cons) = SpscRingBuffer::new_in_arena(&mut ren_arena)?.split();

    let mut capture_dev = open_platform_audio_device(io_cfg, SpscBridge::capture(cap_prod))?;
    let mut render_dev = open_platform_audio_device(io_cfg, SpscBridge::render(ren_cons))?;

    let udp_sock = if let Some(ref peer) = opts.udp_peer {
        let bind_addr = opts.bind.as_deref().unwrap_or("0.0.0.0:0");
        let sock = UdpSocket::bind(bind_addr)?;
        sock.set_nonblocking(true)?;
        println!(
            "diam-audio live UDP duplex bound at {} -> peer {} ({} Hz, {} ch, {} ms, pad={} B)",
            sock.local_addr()?,
            peer,
            config.input_sample_rate,
            config.channels,
            config.frame_ms,
            config.fixed_packet_bytes
        );
        Some(sock)
    } else {
        println!(
            "diam-audio live loopback active ({} Hz, {} ch, {} ms, pad={} B)",
            config.input_sample_rate, config.channels, config.frame_ms, config.fixed_packet_bytes
        );
        None
    };

    // Pre-fill 20 ms render target latency with silence to prevent startup underruns.
    let mut near_pcm = vec![0.0_f32; frame_samples];
    let mut far_pcm = vec![0.0_f32; frame_samples];
    let mut dec_pcm = vec![0.0_f32; frame_samples];
    let mut out_pkt = vec![0_u8; pkt_cap];
    let mut rx_pkt = vec![0_u8; diam_audio_codec::MAX_PACKET_BYTES];

    // Optional WAV recorder for the decoded speaker output.
    let mut wav_recorder: Option<WavWriter<BufWriter<File>>> =
        if let Some(ref path) = opts.record_out {
            let spec = WavSpec {
                channels: config.channels as u16,
                sample_rate: config.input_sample_rate,
                bits_per_sample: 32,
                sample_format: SampleFormat::Float,
            };
            let writer = WavWriter::create(path, spec)?;
            println!(
                "diam-audio live recording decoded output to {}",
                path.display()
            );
            Some(writer)
        } else {
            None
        };

    let prefill = (TARGET_FILL_SAMPLES as usize).min(frame_samples * 2);
    for _ in 0..(prefill / frame_samples).max(1) {
        let _ = ren_prod.push_slice(&far_pcm);
    }

    capture_dev.start()?;
    render_dev.start()?;

    let start_time = Instant::now();
    let deadline = if opts.duration_secs > 0.0 {
        Some(Duration::from_secs_f32(opts.duration_secs))
    } else {
        None
    };

    let mut frames_processed: u64 = 0;
    let mut plc_frames: u64 = 0;

    loop {
        if let Some(limit) = deadline
            && start_time.elapsed() >= limit
        {
            break;
        }

        if capture_dev.needs_recovery() {
            let _ = capture_dev.recover();
        }
        if render_dev.needs_recovery() {
            let _ = render_dev.recover();
        }

        let cap_avail = cap_cons.available_read();
        let _ = pipeline.report_buffer_fill(cap_avail, TARGET_FILL_SAMPLES as usize);

        if cap_avail < frame_samples {
            std::thread::sleep(Duration::from_millis(2));
            continue;
        }

        let popped = cap_cons.pop_slice(&mut near_pcm);
        if popped < frame_samples {
            near_pcm[popped..].zeroize();
        }

        let sock_ref = udp_sock.as_ref().zip(opts.udp_peer.as_deref());
        let (_ok, plc) = exchange_live_frame(
            &mut pipeline,
            &mut near_pcm,
            &mut far_pcm,
            &mut out_pkt,
            &mut rx_pkt,
            &mut dec_pcm,
            sock_ref,
        )?;
        let _ = ren_prod.push_slice(&dec_pcm);
        if let Some(ref mut rec) = wav_recorder {
            for &s in &dec_pcm[..frame_samples] {
                rec.write_sample(s)?;
            }
        }
        dec_pcm.zeroize();

        frames_processed += 1;
        if plc {
            plc_frames += 1;
        }
    }

    let _ = capture_dev.stop();
    let _ = render_dev.stop();

    near_pcm.zeroize();
    far_pcm.zeroize();
    dec_pcm.zeroize();
    out_pkt.zeroize();
    rx_pkt.zeroize();

    if let Some(rec) = wav_recorder {
        rec.finalize()?;
        if let Some(ref path) = opts.record_out {
            println!("diam-audio live recorded to {}", path.display());
        }
    }

    println!(
        "diam-audio live stopped: frames={} plc={} capture_recoveries={} render_recoveries={}",
        frames_processed,
        plc_frames,
        capture_dev.recovery_count(),
        render_dev.recovery_count()
    );
    Ok(())
}

fn main() {
    let cli = Cli::parse();
    if let Err(err) = execute(cli) {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_path(name: &str, ext: &str) -> PathBuf {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "diam_audio_cli_test_{}_{}_{}.{}",
            std::process::id(),
            id,
            name,
            ext
        ))
    }

    fn write_test_wav(path: &Path, sample_rate: u32, channels: u16, samples: &[f32]) {
        let spec = WavSpec {
            channels,
            sample_rate,
            bits_per_sample: 32,
            sample_format: SampleFormat::Float,
        };
        let mut writer = WavWriter::create(path, spec).expect("create wav");
        for &s in samples {
            writer.write_sample(s).expect("write wav sample");
        }
        writer.finalize().expect("finalize wav");
    }

    #[test]
    fn dopus_header_roundtrip() {
        let hdr = DopusHeader {
            version: DOPUS_VERSION,
            sample_rate: 48_000,
            channels: 2,
            frame_ms: 20,
            fixed_packet_bytes: 120,
        };
        let raw = hdr.encode();
        assert_eq!(raw.len(), 18);
        assert_eq!(&raw[0..8], b"DIAMOPUS");
        let decoded = DopusHeader::decode(&raw).expect("decode header");
        assert_eq!(decoded, hdr);
    }

    #[test]
    fn dopus_header_rejects_bad_magic_and_version() {
        let mut raw = DopusHeader {
            version: 1,
            sample_rate: 48_000,
            channels: 1,
            frame_ms: 10,
            fixed_packet_bytes: 80,
        }
        .encode();
        raw[0] = b'X';
        assert!(DopusHeader::decode(&raw).is_err());

        raw[0] = b'D';
        raw[8] = 2;
        raw[9] = 0;
        assert!(DopusHeader::decode(&raw).is_err());
    }

    #[test]
    fn cli_parses_all_five_subcommands() {
        let c1 = Cli::try_parse_from([
            "diam-audio",
            "process",
            "--input",
            "mic.wav",
            "--ref",
            "spk.wav",
            "--out",
            "stream.dopus",
            "--frame-ms",
            "10",
            "--bitrate",
            "48000",
            "--pad-bytes",
            "80",
            "--privacy-strict",
        ])
        .expect("parse process");
        match c1.command {
            Commands::Process {
                input,
                far_ref,
                out,
                frame_ms,
                bitrate,
                pad_bytes,
                privacy_strict,
            } => {
                assert_eq!(input, PathBuf::from("mic.wav"));
                assert_eq!(far_ref, Some(PathBuf::from("spk.wav")));
                assert_eq!(out, PathBuf::from("stream.dopus"));
                assert_eq!(frame_ms, 10);
                assert_eq!(bitrate, 48_000);
                assert_eq!(pad_bytes, 80);
                assert!(privacy_strict);
            }
            _ => panic!("expected Process"),
        }

        let c2 = Cli::try_parse_from([
            "diam-audio",
            "decode",
            "--input",
            "stream.dopus",
            "--out",
            "recovered.wav",
            "--simulate-loss-pct",
            "5.0",
        ])
        .expect("parse decode");
        match c2.command {
            Commands::Decode {
                simulate_loss_pct, ..
            } => assert!((simulate_loss_pct - 5.0).abs() < 1.0e-6),
            _ => panic!("expected Decode"),
        }

        let c3 = Cli::try_parse_from([
            "diam-audio",
            "verify-privacy",
            "--input",
            "stream.dopus",
            "--expected-packet-bytes",
            "80",
        ])
        .expect("parse verify-privacy");
        match c3.command {
            Commands::VerifyPrivacy {
                expected_packet_bytes,
                ..
            } => assert_eq!(expected_packet_bytes, 80),
            _ => panic!("expected VerifyPrivacy"),
        }

        let c4 = Cli::try_parse_from([
            "diam-audio",
            "bench",
            "--sample-rate",
            "48000",
            "--frame-ms",
            "10",
            "--iterations",
            "50000",
        ])
        .expect("parse bench");
        match c4.command {
            Commands::Bench {
                sample_rate,
                frame_ms,
                iterations,
                ..
            } => {
                assert_eq!(sample_rate, 48_000);
                assert_eq!(frame_ms, 10);
                assert_eq!(iterations, 50_000);
            }
            _ => panic!("expected Bench"),
        }

        let c5 = Cli::try_parse_from(["diam-audio", "inspect"]).expect("parse inspect");
        assert!(matches!(c5.command, Commands::Inspect));
    }

    #[test]
    fn process_verify_privacy_decode_roundtrip_with_aec_and_loss() {
        let near_wav = temp_path("near", "wav");
        let ref_wav = temp_path("ref", "wav");
        let dopus_path = temp_path("stream", "dopus");
        let out_wav = temp_path("decoded", "wav");

        // 40 frames (400 ms @ 48 kHz): 1 kHz speech-band tone + 21.5 kHz ultrasonic beacon
        let n = 40 * 480;
        let mut near_pcm = Vec::with_capacity(n);
        let mut ref_pcm = Vec::with_capacity(n);
        for i in 0..n {
            let t = (i as f64) / 48_000.0;
            let near =
                0.35 * (2.0 * PI * 1_000.0 * t).sin() + 0.35 * (2.0 * PI * 21_500.0 * t).sin();
            let far = 0.12 * (2.0 * PI * 420.0 * t).sin();
            near_pcm.push(near as f32);
            ref_pcm.push(far as f32);
        }
        write_test_wav(&near_wav, 48_000, 1, &near_pcm);
        write_test_wav(&ref_wav, 48_000, 1, &ref_pcm);

        run_process(&near_wav, Some(&ref_wav), &dopus_path, 10, 48_000, 80, true).expect("process");

        run_verify_privacy(&dopus_path, 80).expect("verify-privacy");
        // Mismatched expected packet length must fail privacy check
        assert!(run_verify_privacy(&dopus_path, 96).is_err());

        run_decode(&dopus_path, &out_wav, 5.0).expect("decode with 5% PLC");
        let (out_spec, out_samples) = read_wav_f32(&out_wav).expect("read decoded wav");
        assert_eq!(out_spec.sample_rate, 48_000);
        assert_eq!(out_spec.channels, 1);
        assert_eq!(out_spec.sample_format, SampleFormat::Float);
        assert_eq!(out_samples.len(), n);
        assert!(out_samples.iter().all(|s| s.is_finite() && s.abs() <= 1.5));

        let _ = std::fs::remove_file(&near_wav);
        let _ = std::fs::remove_file(&ref_wav);
        let _ = std::fs::remove_file(&dopus_path);
        let _ = std::fs::remove_file(&out_wav);
    }

    #[test]
    fn inspect_succeeds() {
        run_inspect().expect("inspect");
    }

    #[test]
    fn live_cli_parses_loopback_and_udp_peer() {
        let loop_cmd = Cli::try_parse_from([
            "diam-audio",
            "live",
            "--loopback",
            "--sample-rate",
            "48000",
            "--frame-ms",
            "10",
            "--pad-bytes",
            "80",
            "--duration-secs",
            "0.5",
        ])
        .expect("parse live loopback");
        match loop_cmd.command {
            Commands::Live {
                loopback,
                udp_peer,
                duration_secs,
                ..
            } => {
                assert!(loopback);
                assert!(udp_peer.is_none());
                assert!((duration_secs - 0.5).abs() < 1.0e-6);
            }
            _ => panic!("expected Live"),
        }

        let udp_cmd = Cli::try_parse_from([
            "diam-audio",
            "live",
            "--udp-peer",
            "127.0.0.1:5005",
            "--bind",
            "127.0.0.1:5004",
        ])
        .expect("parse live udp");
        match udp_cmd.command {
            Commands::Live {
                loopback,
                udp_peer,
                bind,
                ..
            } => {
                assert!(!loopback);
                assert_eq!(udp_peer.as_deref(), Some("127.0.0.1:5005"));
                assert_eq!(bind.as_deref(), Some("127.0.0.1:5004"));
            }
            _ => panic!("expected Live"),
        }
    }

    #[test]
    fn live_validation_rejects_missing_or_conflicting_mode() {
        assert!(
            run_live(LiveOptions {
                loopback: false,
                udp_peer: None,
                bind: None,
                sample_rate: 48_000,
                channels: 1,
                frame_ms: 10,
                bitrate: 48_000,
                pad_bytes: 80,
                privacy_strict: true,
                duration_secs: 0.1,
                record_out: None,
            })
            .is_err()
        );

        assert!(
            run_live(LiveOptions {
                loopback: true,
                udp_peer: Some("127.0.0.1:5005".to_string()),
                bind: None,
                sample_rate: 48_000,
                channels: 1,
                frame_ms: 10,
                bitrate: 48_000,
                pad_bytes: 80,
                privacy_strict: true,
                duration_secs: 0.1,
                record_out: None,
            })
            .is_err()
        );
    }

    #[test]
    fn live_udp_duplex_exchange_and_plc_roundtrip() {
        let cfg = PipelineConfig {
            input_sample_rate: 48_000,
            channels: 1,
            frame_ms: 10,
            bitrate_bps: 48_000,
            fixed_packet_bytes: 80,
            privacy_strict: true,
            bypass_vocal_eq: false,
        };
        let mut p_a = DiamPipeline::new(cfg).expect("pipeline A");
        let mut p_b = DiamPipeline::new(cfg).expect("pipeline B");

        let sock_a = UdpSocket::bind("127.0.0.1:0").expect("bind A");
        let sock_b = UdpSocket::bind("127.0.0.1:0").expect("bind B");
        sock_a.set_nonblocking(true).expect("nb A");
        sock_b.set_nonblocking(true).expect("nb B");
        let addr_a = sock_a.local_addr().expect("addr A").to_string();
        let addr_b = sock_b.local_addr().expect("addr B").to_string();

        let mut near_a = [0.25_f32; 480];
        let mut far_a = [0.0_f32; 480];
        let mut dec_a = [0.0_f32; 480];
        let mut out_pkt_a = [0_u8; 80];
        let mut rx_pkt_a = [0_u8; 128];

        let mut near_b = [0.15_f32; 480];
        let mut far_b = [0.0_f32; 480];
        let mut dec_b = [0.0_f32; 480];
        let mut out_pkt_b = [0_u8; 80];
        let mut rx_pkt_b = [0_u8; 128];

        // Step 1: A sends to B while A's socket has no packet yet -> triggers PLC on A
        let (_ok_a, plc_a) = exchange_live_frame(
            &mut p_a,
            &mut near_a,
            &mut far_a,
            &mut out_pkt_a,
            &mut rx_pkt_a,
            &mut dec_a,
            Some((&sock_a, &addr_b)),
        )
        .expect("exchange A");
        assert!(plc_a);
        assert!(near_a.iter().all(|&s| s.to_bits() == 0));

        // Step 2: B receives A's constant-size packet and replies to A (zero PLC on B)
        let (_ok_b, plc_b) = exchange_live_frame(
            &mut p_b,
            &mut near_b,
            &mut far_b,
            &mut out_pkt_b,
            &mut rx_pkt_b,
            &mut dec_b,
            Some((&sock_b, &addr_a)),
        )
        .expect("exchange B");
        assert!(!plc_b);
        assert!(near_b.iter().all(|&s| s.to_bits() == 0));
        assert!(far_b.iter().all(|&s| s.is_finite()));

        // Step 3: A now receives B's constant-size packet cleanly (zero PLC on A)
        near_a.fill(0.25_f32);
        let (_ok_a2, plc_a2) = exchange_live_frame(
            &mut p_a,
            &mut near_a,
            &mut far_a,
            &mut out_pkt_a,
            &mut rx_pkt_a,
            &mut dec_a,
            Some((&sock_a, &addr_b)),
        )
        .expect("exchange A2");
        assert!(!plc_a2);
        assert!(far_a.iter().all(|&s| s.is_finite()));
    }
}