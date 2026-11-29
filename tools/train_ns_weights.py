"""Offline INT8 GRU noise-suppression trainer and binary serializer for diam-audio-core.

Matches `crates/diam-audio-core/src/dsp/ns.rs` feature extraction, GRU gate equations,
per-row symmetric INT8 quantization, and `DIAMNS01` binary layout byte-for-byte.
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import wave
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import torch

SAMPLE_RATE = 48_000.0
SAMPLE_RATE_INT = 48_000
FRAME_SIZE = 480
WINDOW_SIZE = 960
FFT_SIZE = 1024
NUM_BINS = 513
NUM_BANDS = 32
INPUT_DIM = 64
HIDDEN_DIM = 64
OUTPUT_DIM = 32
MIN_GAIN = 0.031_622_776
MAX_MODEL_BYTES = 160 * 1024
PSD_FLOOR = 1.0e-12
WINDOW_ENERGY_NORM = 480.0
MIN_STAT_WINDOW_FRAMES = 30

WEIGHTS_MAGIC = b"DIAMNS01"
HEADER_BYTES = 20
EXACT_WEIGHTS_BYTES = 29_972


def _require_ml_deps():
    try:
        import numpy as np  # type: ignore
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
        import torch.nn.functional as F  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            f"Training requires 'numpy' and 'torch' installed ({exc}). "
            "Use --verify-format <path> for dependency-free binary validation."
        ) from exc
    return np, torch, nn, F


def verify_weights_bytes(data: bytes) -> dict:
    """Validates a serialized `DIAMNS01` INT8 GRU binary and returns summary stats."""
    if len(data) != EXACT_WEIGHTS_BYTES:
        raise ValueError(
            f"Invalid binary size: expected {EXACT_WEIGHTS_BYTES} bytes, got {len(data)}"
        )
    if len(data) >= MAX_MODEL_BYTES:
        raise ValueError(
            f"Binary size {len(data)} exceeds MAX_MODEL_BYTES ({MAX_MODEL_BYTES})"
        )
    if data[:8] != WEIGHTS_MAGIC:
        raise ValueError(
            f"Invalid magic header: expected {WEIGHTS_MAGIC!r}, got {data[:8]!r}"
        )

    in_dim, hid_dim, out_dim = struct.unpack_from("<III", data, 8)
    if (in_dim, hid_dim, out_dim) != (INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM):
        raise ValueError(
            f"Invalid dimensions: expected ({INPUT_DIM}, {HIDDEN_DIM}, {OUTPUT_DIM}), "
            f"got ({in_dim}, {hid_dim}, {out_dim})"
        )

    offset = HEADER_BYTES

    def read_quant_matrix(name: str, rows: int, cols: int) -> dict:
        nonlocal offset
        scale_bytes = rows * 4
        weight_bytes = rows * cols
        if len(data) - offset < scale_bytes + weight_bytes:
            raise ValueError(f"Truncated matrix '{name}' at offset {offset}")

        scales = struct.unpack_from(f"<{rows}f", data, offset)
        offset += scale_bytes
        for r, s in enumerate(scales):
            if not math.isfinite(s) or s <= 0.0:
                raise ValueError(
                    f"Non-finite or non-positive scale in '{name}' row {r}: {s}"
                )

        weights = struct.unpack_from(f"<{weight_bytes}b", data, offset)
        offset += weight_bytes

        min_w = min(weights)
        max_w = max(weights)
        zero_cnt = sum(1 for w in weights if w == 0)
        return {
            "name": name,
            "shape": (rows, cols),
            "scale_min": min(scales),
            "scale_max": max(scales),
            "weight_min": min_w,
            "weight_max": max_w,
            "zero_frac": zero_cnt / len(weights),
        }

    def read_f32_array(name: str, length: int) -> dict:
        nonlocal offset
        needed = length * 4
        if len(data) - offset < needed:
            raise ValueError(f"Truncated bias array '{name}' at offset {offset}")
        vals = struct.unpack_from(f"<{length}f", data, offset)
        offset += needed
        for i, v in enumerate(vals):
            if not math.isfinite(v):
                raise ValueError(f"Non-finite bias in '{name}'[{i}]: {v}")
        return {
            "name": name,
            "len": length,
            "min": min(vals),
            "max": max(vals),
        }

    matrices = [
        read_quant_matrix("w_z", HIDDEN_DIM, INPUT_DIM),
        read_quant_matrix("w_r", HIDDEN_DIM, INPUT_DIM),
        read_quant_matrix("w_h", HIDDEN_DIM, INPUT_DIM),
        read_quant_matrix("u_z", HIDDEN_DIM, HIDDEN_DIM),
        read_quant_matrix("u_r", HIDDEN_DIM, HIDDEN_DIM),
        read_quant_matrix("u_h", HIDDEN_DIM, HIDDEN_DIM),
    ]
    biases = [
        read_f32_array("b_wz", HIDDEN_DIM),
        read_f32_array("b_wr", HIDDEN_DIM),
        read_f32_array("b_wh", HIDDEN_DIM),
        read_f32_array("b_uz", HIDDEN_DIM),
        read_f32_array("b_ur", HIDDEN_DIM),
        read_f32_array("b_uh", HIDDEN_DIM),
    ]
    matrices.append(read_quant_matrix("w_out", OUTPUT_DIM, HIDDEN_DIM))
    biases.append(read_f32_array("b_out", OUTPUT_DIM))

    if offset != len(data):
        raise ValueError(
            f"Trailing unparsed bytes: parsed {offset} of {len(data)} bytes"
        )

    return {
        "magic": WEIGHTS_MAGIC.decode("ascii"),
        "dims": (in_dim, hid_dim, out_dim),
        "bytes": len(data),
        "matrices": matrices,
        "biases": biases,
    }


def print_verification_report(path: Path, summary: dict) -> None:
    in_dim, hid_dim, out_dim = summary["dims"]
    print(f"Verified: {path}")
    print(
        f"Header: {summary['magic']} | dims=({in_dim}, {hid_dim}, {out_dim}) | "
        f"size={summary['bytes']} bytes"
    )
    print("Quantized matrices:")
    for m in summary["matrices"]:
        r, c = m["shape"]
        print(
            f"  {m['name']:<5s} ({r:2d}x{c:2d}) | "
            f"scale=[{m['scale_min']:.6f}, {m['scale_max']:.6f}] | "
            f"i8=[{m['weight_min']:4d}, {m['weight_max']:4d}] | "
            f"zeros={m['zero_frac'] * 100.0:5.1f}%"
        )
    print("Biases:")
    for b in summary["biases"]:
        print(
            f"  {b['name']:<5s} ({b['len']:2d})     | "
            f"range=[{b['min']:.6f}, {b['max']:.6f}]"
        )


def hz_to_erb(f_hz: float) -> float:
    return 21.4 * math.log10(1.0 + 0.004_37 * f_hz)


def erb_to_hz(erb: float) -> float:
    return (math.pow(10.0, erb / 21.4) - 1.0) / 0.004_37


def build_bark_filterbank_matrix(np) -> "np.ndarray":
    """Builds the exact 32x513 Bark/ERB normalized analysis matrix matching `ns.rs`."""
    erb_min = hz_to_erb(20.0)
    erb_max = hz_to_erb(20_000.0)
    edges_hz = [
        erb_to_hz(erb_min + (erb_max - erb_min) * (i / float(NUM_BANDS + 1)))
        for i in range(NUM_BANDS + 2)
    ]

    bin_hz = SAMPLE_RATE / float(FFT_SIZE)
    raw_tri = np.zeros((NUM_BANDS, NUM_BINS), dtype=np.float32)

    for b in range(NUM_BANDS):
        f_l = edges_hz[b]
        f_c = edges_hz[b + 1]
        f_r = edges_hz[b + 2]
        for k in range(1, NUM_BINS):
            f = k * bin_hz
            if f_l < f <= f_c:
                raw_tri[b, k] = np.float32((f - f_l) / (f_c - f_l))
            elif f_c < f < f_r:
                raw_tri[b, k] = np.float32((f_r - f) / (f_r - f_c))

    fb = np.zeros((NUM_BANDS, NUM_BINS), dtype=np.float32)
    for b in range(NUM_BANDS):
        row = raw_tri[b]
        pos = np.where(row > 0.0)[0]
        if pos.size > 0:
            s = int(pos[0])
            e = int(pos[-1])
            norm = float(np.sum(row[s : e + 1]))
            fb[b, s : e + 1] = row[s : e + 1] / np.float32(norm)
        else:
            center_bin = int(min(max(edges_hz[b + 1] / bin_hz + 0.5, 1.0), float(NUM_BINS - 1)))
            fb[b, center_bin] = np.float32(1.0)
    return fb


class NsFeatureExtractor:
    """Exact offline mirror of `NoiseSuppressor` STFT, noise PSD tracker, and GRU features."""

    def __init__(self, np) -> None:
        self.np = np
        self.window = np.sin(
            np.pi * np.arange(WINDOW_SIZE, dtype=np.float32) / np.float32(WINDOW_SIZE)
        ).astype(np.float32)
        self.fb = build_bark_filterbank_matrix(np)
        self.inv_win_norm = np.float32(1.0 / WINDOW_ENERGY_NORM)

    def _stft_bin_power(self, signal: "np.ndarray") -> "np.ndarray":
        np = self.np
        num_frames = len(signal) // FRAME_SIZE
        powers = np.empty((num_frames, NUM_BINS), dtype=np.float32)
        input_prev = np.zeros(FRAME_SIZE, dtype=np.float32)
        time_buf = np.zeros(FFT_SIZE, dtype=np.float32)

        for f in range(num_frames):
            frame = signal[f * FRAME_SIZE : (f + 1) * FRAME_SIZE]
            time_buf[:FRAME_SIZE] = input_prev * self.window[:FRAME_SIZE]
            time_buf[FRAME_SIZE:WINDOW_SIZE] = frame * self.window[FRAME_SIZE:]
            time_buf[WINDOW_SIZE:] = 0.0
            input_prev = frame

            spec = np.fft.rfft(time_buf, n=FFT_SIZE)
            p = (spec.real * spec.real + spec.imag * spec.imag) * self.inv_win_norm
            p = np.where(np.isfinite(p), p, 0.0).astype(np.float32)
            powers[f] = p
        return powers

    def _track_noise_psd(self, bin_powers: "np.ndarray") -> "np.ndarray":
        """Exact mirror of `NoiseSuppressor::update_noise_psd` in `ns.rs`."""
        np = self.np
        num_frames = bin_powers.shape[0]
        noise_psds = np.empty_like(bin_powers)

        bin_smooth = np.zeros(NUM_BINS, dtype=np.float32)
        bin_min_curr = np.zeros(NUM_BINS, dtype=np.float32)
        bin_min_prev = np.zeros(NUM_BINS, dtype=np.float32)
        bin_min = np.zeros(NUM_BINS, dtype=np.float32)
        bin_noise_psd = np.zeros(NUM_BINS, dtype=np.float32)
        min_block_pos = 0

        alpha_s = np.full(NUM_BINS, 0.85, dtype=np.float32)
        alpha_s[:3] = 0.92

        for frame_count in range(num_frames):
            bp = bin_powers[frame_count]
            if frame_count == 0:
                bin_smooth[:] = bp
                bin_min_curr[:] = bp
                bin_min_prev[:] = bp
                bin_min[:] = bp
            else:
                bin_smooth = alpha_s * bin_smooth + (1.0 - alpha_s) * bp
                if frame_count < 6:
                    bin_min_curr[:] = bin_smooth
                    bin_min_prev[:] = bin_smooth
                    bin_min[:] = bin_smooth
                else:
                    bin_min_curr = np.minimum(bin_min_curr, bin_smooth)
                    bin_min = np.minimum(bin_min_curr, bin_min_prev)

            if frame_count >= 6:
                min_block_pos += 1
                if min_block_pos >= MIN_STAT_WINDOW_FRAMES:
                    min_block_pos = 0
                    bin_min_prev[:] = bin_min_curr
                    bin_min_curr[:] = bin_smooth

            v_l3 = min(float(bin_min[1]), float(bin_min[2]))
            v_r3 = min(float(bin_min[4]), float(bin_min[5]), float(bin_min[6]))
            gm_3 = math.sqrt(v_l3 * v_r3)
            raw_bg_3 = gm_3 if float(bin_min[3]) > 2.2 * gm_3 else float(bin_min[3])

            target_noise = np.empty(NUM_BINS, dtype=np.float32)
            # k == 0
            target_noise[0] = bin_min[0] * np.float32(2.50)
            # k == 1, 2
            for k in (1, 2):
                slope_cap = 4.0 * raw_bg_3 * (3.0 / float(k))
                target_noise[k] = np.float32(min(float(bin_min[k]), slope_cap) * 2.00)
            # k == 3
            target_noise[3] = np.float32(raw_bg_3 * 1.50)
            # k in 4..509
            for k in range(4, NUM_BINS - 3):
                lo_start = max(k - 3, 1)
                v_left = float(np.min(bin_min[lo_start:k]))
                v_right = float(np.min(bin_min[k + 1 : k + 4]))
                valley_gm = math.sqrt(v_left * v_right)
                bg = valley_gm if float(bin_min[k]) > 2.2 * valley_gm else float(bin_min[k])
                target_noise[k] = np.float32(bg * 1.45)
            # k in 510..512
            for k in range(NUM_BINS - 3, NUM_BINS):
                v_left = float(np.min(bin_min[k - 3 : k]))
                bg = v_left if float(bin_min[k]) > 2.2 * v_left else float(bin_min[k])
                target_noise[k] = np.float32(bg * 1.45)

            if frame_count == 0:
                bin_noise_psd[:] = target_noise
            elif frame_count < 8:
                bin_noise_psd = np.float32(0.50) * bin_noise_psd + np.float32(0.50) * target_noise
            else:
                lt = target_noise < bin_noise_psd
                bin_noise_psd = np.where(
                    lt,
                    np.float32(0.70) * bin_noise_psd + np.float32(0.30) * target_noise,
                    np.float32(0.88) * bin_noise_psd + np.float32(0.12) * target_noise,
                )

            noise_psds[frame_count] = bin_noise_psd

        return noise_psds

    def extract_pair(
        self, clean: "np.ndarray", noise: "np.ndarray", noisy: "np.ndarray"
    ) -> tuple["np.ndarray", "np.ndarray"]:
        """Returns `(features [T, 64], oracle_gains [T, 32])` aligned with `ns.rs`."""
        np = self.np
        noisy_bins = self._stft_bin_power(noisy)
        est_noise_bins = self._track_noise_psd(noisy_bins)
        clean_bins = self._stft_bin_power(clean)
        noise_bins = self._stft_bin_power(noise)

        band_sig = noisy_bins @ self.fb.T
        band_est_noise = np.maximum(est_noise_bins @ self.fb.T, np.float32(PSD_FLOOR))

        log_snr = np.clip(
            np.log((band_sig + np.float32(PSD_FLOOR)) / band_est_noise),
            -1.0,
            6.0,
        ).astype(np.float32)
        feats = np.float32(0.25) * log_snr

        deltas = np.empty_like(feats)
        deltas[0] = np.clip(feats[0], -1.0, 1.0)
        deltas[1:] = np.clip(feats[1:] - feats[:-1], -1.0, 1.0)
        gru_inputs = np.concatenate([feats, deltas], axis=1).astype(np.float32)

        clean_bands = clean_bins @ self.fb.T
        noise_bands = noise_bins @ self.fb.T
        # Ideal Wiener ratio target on the 32 Bark bands, matching `MIN_GAIN..1.0`.
        oracle_gains = clean_bands / (clean_bands + noise_bands + np.float32(PSD_FLOOR))
        oracle_gains = np.clip(oracle_gains, MIN_GAIN, 1.0).astype(np.float32)
        # Drive pure silence frames toward MIN_GAIN to match VAD floor behavior.
        silent_mask = np.sum(clean_bands, axis=1) < 1.0e-8
        oracle_gains[silent_mask] = np.float32(MIN_GAIN)

        return gru_inputs, oracle_gains


def read_wav_mono_48k(path: Path, np) -> "np.ndarray":
    """Reads a WAV file (8/16/24/32-bit PCM or 32-bit float) and resamples to 48 kHz mono."""
    raw = path.read_bytes()
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        pos = 12
        fmt_code = 1
        channels = 1
        sample_rate = SAMPLE_RATE_INT
        bits_per_sample = 16
        data_bytes = b""
        while pos + 8 <= len(raw):
            chunk_id = raw[pos : pos + 4]
            chunk_size = struct.unpack_from("<I", raw, pos + 4)[0]
            pos += 8
            chunk_payload = raw[pos : pos + chunk_size]
            if chunk_id == b"fmt " and len(chunk_payload) >= 16:
                fmt_code, channels, sample_rate, _, _, bits_per_sample = struct.unpack_from(
                    "<HHIIHH", chunk_payload, 0
                )
            elif chunk_id == b"data":
                data_bytes = chunk_payload
                break
            pos += chunk_size + (chunk_size & 1)

        if fmt_code == 3 and bits_per_sample == 32:
            audio = np.frombuffer(data_bytes, dtype="<f4").astype(np.float32)
        elif fmt_code == 1 and bits_per_sample == 16:
            audio = np.frombuffer(data_bytes, dtype="<i2").astype(np.float32) / 32768.0
        elif fmt_code == 1 and bits_per_sample == 32:
            audio = np.frombuffer(data_bytes, dtype="<i4").astype(np.float32) / 2147483648.0
        elif fmt_code == 1 and bits_per_sample == 24:
            n_samples = len(data_bytes) // 3
            raw_u8 = np.frombuffer(data_bytes[: n_samples * 3], dtype=np.uint8).reshape(-1, 3)
            signed = (
                raw_u8[:, 0].astype(np.int32)
                | (raw_u8[:, 1].astype(np.int32) << 8)
                | (raw_u8[:, 2].astype(np.int32) << 16)
            )
            signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
            audio = signed.astype(np.float32) / 8388608.0
        elif fmt_code == 1 and bits_per_sample == 8:
            audio = (np.frombuffer(data_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(
                f"Unsupported WAV format in {path}: fmt={fmt_code}, bits={bits_per_sample}"
            )
    else:
        with wave.open(str(path), "rb") as wf:
            channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            sampwidth = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
        if sampwidth == 2:
            audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif sampwidth == 4:
            audio = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported sample width {sampwidth} in {path}")

    if channels > 1:
        trimmed = (len(audio) // channels) * channels
        audio = audio[:trimmed].reshape(-1, channels).mean(axis=1).astype(np.float32)

    if sample_rate != SAMPLE_RATE_INT and len(audio) > 1:
        new_len = max(1, int(round(len(audio) * (SAMPLE_RATE / float(sample_rate)))))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False, dtype=np.float64)
        audio = np.interp(x_new, x_old, audio.astype(np.float64)).astype(np.float32)

    return audio.astype(np.float32)


def generate_synthetic_speech(num_samples: int, rng, np) -> "np.ndarray":
    """Generates formant-weighted harmonic speech-like waveforms with syllabic modulation."""
    t = np.arange(num_samples, dtype=np.float32) / np.float32(SAMPLE_RATE)
    f0 = float(rng.uniform(110.0, 320.0))
    f1 = float(rng.uniform(420.0, 780.0))
    f2 = float(rng.uniform(1050.0, 2200.0))
    bw1 = float(rng.uniform(140.0, 260.0))
    bw2 = float(rng.uniform(180.0, 340.0))
    g2 = float(rng.uniform(0.35, 0.75))

    sig = np.zeros(num_samples, dtype=np.float32)
    max_h = min(10, int(6000.0 / f0))
    for h in range(1, max_h + 1):
        freq = h * f0
        amp = 1.0 / (1.0 + ((freq - f1) / bw1) ** 2) + g2 / (1.0 + ((freq - f2) / bw2) ** 2)
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        sig += np.float32(amp) * np.sin(np.float32(2.0 * math.pi * freq) * t + np.float32(phase))

    syll_rate = float(rng.uniform(1.5, 4.0))
    syll_phase = float(rng.uniform(0.0, 2.0 * math.pi))
    duty_thresh = float(rng.uniform(-0.1, 0.5))
    syll = np.sin(np.float32(2.0 * math.pi * syll_rate) * t + np.float32(syll_phase))
    env = np.clip((syll - duty_thresh) / max(1.0 - duty_thresh, 0.1), 0.0, 1.0)
    sig *= env

    rms = float(np.sqrt(np.mean(sig * sig)))
    if rms > 1.0e-8:
        target_rms = float(10.0 ** (rng.uniform(-24.0, -14.0) / 20.0))
        sig *= np.float32(target_rms / rms)
    return sig.astype(np.float32)


def generate_colored_noise(num_samples: int, kind: str, rng, np) -> "np.ndarray":
    """Generates deterministic pink (Paul Kellet Voss-McCartney) or AR-colored noise."""
    white = rng.uniform(-1.0, 1.0, size=num_samples).astype(np.float32)
    if kind == "white":
        return (white * np.float32(0.10)).astype(np.float32)

    out = np.empty(num_samples, dtype=np.float32)
    if kind == "pink":
        b0 = b1 = b2 = b3 = b4 = b5 = b6 = 0.0
        for i in range(num_samples):
            w = float(white[i])
            b0 = 0.99886 * b0 + w * 0.0555179
            b1 = 0.99332 * b1 + w * 0.0750759
            b2 = 0.96900 * b2 + w * 0.153852
            b3 = 0.86650 * b3 + w * 0.3104856
            b4 = 0.55000 * b4 + w * 0.5329522
            b5 = -0.7616 * b5 - w * 0.0168980
            pink = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362
            b6 = w * 0.115926
            out[i] = np.float32(pink * 0.11)
        return out

    # Low-pass colored (babble/rumble) or high-tilt noise.
    pole = 0.92 if kind == "brown" else -0.45
    acc = 0.0
    for i in range(num_samples):
        acc = pole * acc + (1.0 - abs(pole)) * float(white[i])
        out[i] = np.float32(acc * 0.25)
    return out


def build_training_sequences(args, np) -> tuple["np.ndarray", "np.ndarray"]:
    extractor = NsFeatureExtractor(np)
    rng = np.random.default_rng(args.seed)
    seq_frames = 200  # 2.0 s per sequence
    seq_samples = seq_frames * FRAME_SIZE

    all_x = []
    all_y = []

    if args.clean_dir is not None and args.noise_dir is not None:
        clean_paths = sorted(Path(args.clean_dir).rglob("*.wav"))
        noise_paths = sorted(Path(args.noise_dir).rglob("*.wav"))
        if not clean_paths:
            raise SystemExit(f"No WAV files found in --clean-dir: {args.clean_dir}")
        if not noise_paths:
            raise SystemExit(f"No WAV files found in --noise-dir: {args.noise_dir}")

        clean_clips = [read_wav_mono_48k(p, np) for p in clean_paths]
        noise_clips = [read_wav_mono_48k(p, np) for p in noise_paths]

        num_pairs = max(64, len(clean_clips) * 4)
        for idx in range(num_pairs):
            c = clean_clips[idx % len(clean_clips)]
            n = noise_clips[int(rng.integers(0, len(noise_clips)))]

            if len(c) < seq_samples:
                c_seg = np.tile(c, (seq_samples // max(len(c), 1)) + 1)[:seq_samples]
            else:
                start = int(rng.integers(0, len(c) - seq_samples + 1))
                c_seg = c[start : start + seq_samples]

            if len(n) < seq_samples:
                n_seg = np.tile(n, (seq_samples // max(len(n), 1)) + 1)[:seq_samples]
            else:
                start = int(rng.integers(0, len(n) - seq_samples + 1))
                n_seg = n[start : start + seq_samples]

            snr_db = float(rng.uniform(-2.0, 25.0))
            c_rms = float(np.sqrt(np.mean(c_seg * c_seg)))
            n_rms = float(np.sqrt(np.mean(n_seg * n_seg)))
            if c_rms > 1.0e-8 and n_rms > 1.0e-8:
                scale = (c_rms / (10.0 ** (snr_db / 20.0))) / n_rms
                n_seg = n_seg * np.float32(scale)

            noisy_seg = c_seg + n_seg
            x_seq, y_seq = extractor.extract_pair(c_seg, n_seg, noisy_seg)
            all_x.append(x_seq)
            all_y.append(y_seq)
    else:
        noise_kinds = ("pink", "pink", "brown", "white")
        num_sequences = 64
        for idx in range(num_sequences):
            mode = idx % 8
            if mode == 0:
                # Pure stationary noise sequence.
                c_seg = np.zeros(seq_samples, dtype=np.float32)
                n_seg = generate_colored_noise(seq_samples, noise_kinds[idx % len(noise_kinds)], rng, np)
            elif mode == 1:
                # Near-clean speech sequence.
                c_seg = generate_synthetic_speech(seq_samples, rng, np)
                n_seg = np.zeros(seq_samples, dtype=np.float32)
            else:
                c_seg = generate_synthetic_speech(seq_samples, rng, np)
                n_seg = generate_colored_noise(seq_samples, noise_kinds[idx % len(noise_kinds)], rng, np)
                snr_db = float(rng.uniform(0.0, 22.0))
                c_rms = float(np.sqrt(np.mean(c_seg * c_seg)))
                n_rms = float(np.sqrt(np.mean(n_seg * n_seg)))
                if c_rms > 1.0e-8 and n_rms > 1.0e-8:
                    scale = (c_rms / (10.0 ** (snr_db / 20.0))) / n_rms
                    n_seg = n_seg * np.float32(scale)

            noisy_seg = c_seg + n_seg
            x_seq, y_seq = extractor.extract_pair(c_seg, n_seg, noisy_seg)
            all_x.append(x_seq)
            all_y.append(y_seq)

    return np.stack(all_x, axis=0), np.stack(all_y, axis=0)


def quantize_and_pack_matrix(rows: int, cols: int, data: "np.ndarray", np) -> bytes:
    """Per-row symmetric INT8 quantization matching `quantize_and_push_matrix` in `ns.rs`."""
    if data.shape != (rows, cols):
        raise ValueError(f"Expected matrix shape {(rows, cols)}, got {data.shape}")

    scales = np.empty(rows, dtype=np.float32)
    q_weights = np.empty((rows, cols), dtype=np.int8)

    for r in range(rows):
        row = data[r].astype(np.float32, copy=False)
        max_abs = float(np.max(np.abs(row)))
        scale = np.float32(max_abs / 127.0) if max_abs > 1.0e-12 else np.float32(1.0 / 127.0)
        inv_scale = np.float32(1.0 / float(scale))
        scales[r] = scale

        scaled = row * inv_scale
        # Match `libm::roundf` (round half away from zero) clamped to [-127, 127].
        rounded = np.sign(scaled) * np.floor(np.abs(scaled) + np.float32(0.5))
        q_weights[r] = np.clip(rounded, -127.0, 127.0).astype(np.int8)

    return struct.pack(f"<{rows}f", *scales.tolist()) + q_weights.tobytes(order="C")


def pack_f32_array(arr: "np.ndarray", expected_len: int) -> bytes:
    if arr.shape != (expected_len,):
        raise ValueError(f"Expected bias shape {(expected_len,)}, got {arr.shape}")
    return struct.pack(f"<{expected_len}f", *[float(x) for x in arr])


def export_pytorch_gru_to_bytes(model, np) -> bytes:
    """Maps PyTorch `nn.GRU` `(r, z, n)` gates to `ns.rs` `(z, r, h)` order and serializes."""
    w_ih = model.gru.weight_ih_l0.detach().cpu().numpy().astype(np.float32)
    w_hh = model.gru.weight_hh_l0.detach().cpu().numpy().astype(np.float32)
    b_ih = model.gru.bias_ih_l0.detach().cpu().numpy().astype(np.float32)
    b_hh = model.gru.bias_hh_l0.detach().cpu().numpy().astype(np.float32)
    w_out = model.fc_out.weight.detach().cpu().numpy().astype(np.float32)
    b_out = model.fc_out.bias.detach().cpu().numpy().astype(np.float32)

    # PyTorch nn.GRU gate order is (r, z, n) = [0:H, H:2H, 2H:3H].
    # `ns.rs` expects (w_z, w_r, w_h) and (u_z, u_r, u_h) plus separate b_w* and b_u*.
    h = HIDDEN_DIM
    w_r, w_z, w_h = w_ih[0:h, :], w_ih[h : 2 * h, :], w_ih[2 * h : 3 * h, :]
    u_r, u_z, u_h = w_hh[0:h, :], w_hh[h : 2 * h, :], w_hh[2 * h : 3 * h, :]
    b_wr, b_wz, b_wh = b_ih[0:h], b_ih[h : 2 * h], b_ih[2 * h : 3 * h]
    b_ur, b_uz, b_uh = b_hh[0:h], b_hh[h : 2 * h], b_hh[2 * h : 3 * h]

    chunks = [
        WEIGHTS_MAGIC,
        struct.pack("<III", INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM),
        quantize_and_pack_matrix(HIDDEN_DIM, INPUT_DIM, w_z, np),
        quantize_and_pack_matrix(HIDDEN_DIM, INPUT_DIM, w_r, np),
        quantize_and_pack_matrix(HIDDEN_DIM, INPUT_DIM, w_h, np),
        quantize_and_pack_matrix(HIDDEN_DIM, HIDDEN_DIM, u_z, np),
        quantize_and_pack_matrix(HIDDEN_DIM, HIDDEN_DIM, u_r, np),
        quantize_and_pack_matrix(HIDDEN_DIM, HIDDEN_DIM, u_h, np),
        pack_f32_array(b_wz, HIDDEN_DIM),
        pack_f32_array(b_wr, HIDDEN_DIM),
        pack_f32_array(b_wh, HIDDEN_DIM),
        pack_f32_array(b_uz, HIDDEN_DIM),
        pack_f32_array(b_ur, HIDDEN_DIM),
        pack_f32_array(b_uh, HIDDEN_DIM),
        quantize_and_pack_matrix(OUTPUT_DIM, HIDDEN_DIM, w_out, np),
        pack_f32_array(b_out, OUTPUT_DIM),
    ]
    blob = b"".join(chunks)
    verify_weights_bytes(blob)
    return blob


def run_quantized_gru_numpy(blob: bytes, seq_x: "np.ndarray", np) -> "np.ndarray":
    """Reference INT8 `ns.rs` GRU forward pass in NumPy to verify quantization fidelity."""
    offset = HEADER_BYTES

    def parse_mat(rows: int, cols: int):
        nonlocal offset
        scales = np.frombuffer(blob, dtype="<f4", count=rows, offset=offset).copy()
        offset += rows * 4
        weights = (
            np.frombuffer(blob, dtype=np.int8, count=rows * cols, offset=offset)
            .reshape(rows, cols)
            .astype(np.float32)
        )
        offset += rows * cols
        return scales, weights

    def parse_vec(length: int):
        nonlocal offset
        vec = np.frombuffer(blob, dtype="<f4", count=length, offset=offset).copy()
        offset += length * 4
        return vec

    w_z = parse_mat(HIDDEN_DIM, INPUT_DIM)
    w_r = parse_mat(HIDDEN_DIM, INPUT_DIM)
    w_h = parse_mat(HIDDEN_DIM, INPUT_DIM)
    u_z = parse_mat(HIDDEN_DIM, HIDDEN_DIM)
    u_r = parse_mat(HIDDEN_DIM, HIDDEN_DIM)
    u_h = parse_mat(HIDDEN_DIM, HIDDEN_DIM)
    b_wz = parse_vec(HIDDEN_DIM)
    b_wr = parse_vec(HIDDEN_DIM)
    b_wh = parse_vec(HIDDEN_DIM)
    b_uz = parse_vec(HIDDEN_DIM)
    b_ur = parse_vec(HIDDEN_DIM)
    b_uh = parse_vec(HIDDEN_DIM)
    w_out = parse_mat(OUTPUT_DIM, HIDDEN_DIM)
    b_out = parse_vec(OUTPUT_DIM)

    def matvec(mat, x):
        scales, w_i8 = mat
        return scales * (w_i8 @ x)

    def fast_sigmoid(x):
        xc = np.clip(x, -16.0, 16.0)
        return 1.0 / (1.0 + np.exp(-xc))

    def fast_tanh(x):
        return np.tanh(np.clip(x, -10.0, 10.0))

    h = np.zeros(HIDDEN_DIM, dtype=np.float32)
    gains = np.empty((seq_x.shape[0], OUTPUT_DIM), dtype=np.float32)
    for t in range(seq_x.shape[0]):
        x = seq_x[t]
        z = fast_sigmoid(matvec(w_z, x) + b_wz + matvec(u_z, h) + b_uz)
        r = fast_sigmoid(matvec(w_r, x) + b_wr + matvec(u_r, h) + b_ur)
        n = fast_tanh(matvec(w_h, x) + b_wh + r * (matvec(u_h, h) + b_uh))
        h = (1.0 - z) * n + z * h
        g = fast_sigmoid(matvec(w_out, h) + b_out)
        gains[t] = np.clip(g, MIN_GAIN, 1.0)
    return gains


def train(args) -> int:
    np, torch, nn, F = _require_ml_deps()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if (args.clean_dir is None) ^ (args.noise_dir is None):
        raise SystemExit("Provide both --clean-dir and --noise-dir, or use --synthetic.")

    mode_label = "synthetic" if (args.synthetic or args.clean_dir is None) else "wav-dataset"
    print(f"Preparing training dataset ({mode_label}, seed={args.seed})...")
    x_np, y_np = build_training_sequences(args, np)
    print(f"Dataset shape: features={x_np.shape}, targets={y_np.shape}")

    class DiamNsGru(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gru = nn.GRU(INPUT_DIM, HIDDEN_DIM, num_layers=1, batch_first=True)
            self.fc_out = nn.Linear(HIDDEN_DIM, OUTPUT_DIM)

        def forward(self, x):
            out, _ = self.gru(x)
            return torch.sigmoid(self.fc_out(out))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DiamNsGru().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.0e-4)

    x_tensor = torch.from_numpy(x_np)
    y_tensor = torch.from_numpy(y_np)
    dataset = torch.utils.data.TensorDataset(x_tensor, y_tensor)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=False
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for bx, by in loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = F.mse_loss(pred, by) + 0.25 * F.l1_loss(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1
        avg_loss = total_loss / max(steps, 1)
        if epoch == 1 or epoch == args.epochs or epoch % max(1, args.epochs // 5) == 0:
            print(f"Epoch {epoch:3d}/{args.epochs} | loss={avg_loss:.6f}")

    model.eval()
    blob = export_pytorch_gru_to_bytes(model, np)

    with torch.no_grad():
        fp32_out = torch.clamp(model(x_tensor[:1].to(device)), MIN_GAIN, 1.0).cpu().numpy()[0]
    int8_out = run_quantized_gru_numpy(blob, x_np[0], np)
    quant_mae = float(np.mean(np.abs(fp32_out - int8_out)))
    print(f"Quantization parity MAE (FP32 vs INT8): {quant_mae:.6f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)

    summary = verify_weights_bytes(blob)
    print_verification_report(out_path, summary)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline INT8 GRU noise-suppression weight trainer for diam-audio-core."
    )
    parser.add_argument(
        "--clean-dir",
        type=str,
        default=None,
        help="Directory containing clean speech WAV files (expected/resampled to 48 kHz).",
    )
    parser.add_argument(
        "--noise-dir",
        type=str,
        default=None,
        help="Directory containing noise WAV files (expected/resampled to 48 kHz).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Train on deterministic synthetic speech-like harmonics and pink/colored noise.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=40,
        help="Number of training epochs (default: 40).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Training mini-batch size (default: 16).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2.0e-3,
        help="AdamW learning rate (default: 2e-3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0x4449414D,
        help="Deterministic PRNG seed.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="weights/diam_ns_gru_int8.bin",
        help="Output binary path (default: weights/diam_ns_gru_int8.bin).",
    )
    parser.add_argument(
        "--verify-format",
        type=str,
        default=None,
        help="Validate an existing DIAMNS01 weights binary using pure Python stdlib.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.verify_format is not None:
        path = Path(args.verify_format)
        if not path.is_file():
            print(f"Error: file not found: {path}", file=sys.stderr)
            return 1
        try:
            data = path.read_bytes()
            summary = verify_weights_bytes(data)
        except ValueError as exc:
            print(f"Verification failed for {path}: {exc}", file=sys.stderr)
            return 1
        print_verification_report(path, summary)
        return 0

    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())