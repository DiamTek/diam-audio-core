"""End-to-end 48 kHz fullband neural noise & de-reverb training pipeline for diam-audio-core.

Matches `crates/diam-audio-core/src/dsp/ns.rs` STFT, Bark filterbank, minimum-statistics
noise PSD tracker, GRU(64 -> 64) -> Linear(64 -> 32) gate equations, per-row symmetric INT8
quantization, and `DIAMNS01` binary layout (29,972 bytes).
"""

from __future__ import annotations

import argparse
import io
import math
import struct
import sys
import urllib.request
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
DEFAULT_OUT_PATH = "crates/diam-audio-core/weights/diam_ns_gru_int8.bin"

# Public 48 kHz studio speech, noise, and RIR mirrors for optional bootstrap.
VCTK_SPEAKERS = ("p225", "p226", "p227", "p228")
SAMPLE_HTTP_MANIFEST = {
    "clean": [
        (
            "vctk_p225_sample.wav",
            "https://huggingface.co/datasets/FluidInference/vctk-48k-sample/resolve/main/clean/p225_001.wav",
        ),
        (
            "vctk_p226_sample.wav",
            "https://huggingface.co/datasets/FluidInference/vctk-48k-sample/resolve/main/clean/p226_001.wav",
        ),
        (
            "vctk_p227_sample.wav",
            "https://huggingface.co/datasets/FluidInference/vctk-48k-sample/resolve/main/clean/p227_001.wav",
        ),
        (
            "vctk_p228_sample.wav",
            "https://huggingface.co/datasets/FluidInference/vctk-48k-sample/resolve/main/clean/p228_001.wav",
        ),
    ],
    "noise": [
        (
            "demand_dkitchen_48k.wav",
            "https://zenodo.org/records/1227121/files/DKITCHEN_48k.zip",
        ),
        (
            "demand_ooffice_48k.wav",
            "https://zenodo.org/records/1227121/files/OOFFICE_48k.zip",
        ),
    ],
}


def _require_ml_deps():
    try:
        import numpy as np  # type: ignore
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore
        import torch.nn.functional as F  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            f"Training requires 'numpy' and 'torch' installed ({exc}). "
            "Use --verify-format <path> or --generate-synthetic-fallback with stdlib only."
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


def write_pcm16_mono_48k_wav(path: Path, samples: list[float]) -> None:
    """Writes normalized mono 48 kHz 16-bit WAV using Python stdlib only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    for x in samples:
        clamped = max(-1.0, min(1.0, x))
        val = int(round(clamped * 32767.0))
        buf.write(struct.pack("<h", max(-32768, min(32767, val))))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE_INT)
        wf.writeframes(buf.getvalue())


def generate_synthetic_dataset_files(data_root: Path | str, seed: int = 0x4449414D) -> None:
    """Generates clean speech, environmental noise, and RIR 48 kHz WAVs using stdlib only."""
    import random

    data_root = Path(data_root)
    rng = random.Random(seed)
    clean_dir = data_root / "clean"
    noise_dir = data_root / "noise"
    rir_dir = data_root / "rir"
    clean_dir.mkdir(parents=True, exist_ok=True)
    noise_dir.mkdir(parents=True, exist_ok=True)
    rir_dir.mkdir(parents=True, exist_ok=True)

    dur_samples = SAMPLE_RATE_INT * 3
    for idx, spk in enumerate(VCTK_SPEAKERS):
        f0 = 115.0 + idx * 38.0
        f1 = 480.0 + idx * 65.0
        f2 = 1280.0 + idx * 180.0
        samples = [0.0] * dur_samples
        for i in range(dur_samples):
            t = i / SAMPLE_RATE
            syll = 0.5 + 0.5 * math.sin(2.0 * math.pi * (2.2 + 0.4 * idx) * t)
            env = (syll ** 0.7) if syll > 0.28 else 0.0
            voiced = (
                0.55 * math.sin(2.0 * math.pi * f0 * t)
                + 0.30 * math.sin(2.0 * math.pi * 2.0 * f0 * t + 0.4)
                + 0.18 * math.sin(2.0 * math.pi * (f1 / 3.0) * t)
                + 0.10 * math.sin(2.0 * math.pi * f2 * t + 0.9)
            )
            samples[i] = max(-0.85, min(0.85, 0.32 * env * voiced))
        write_pcm16_mono_48k_wav(clean_dir / f"synth_{spk}_48k.wav", samples)

    # Generate PC fan + HVAC + white/pink mic hiss + transient keyboard noise WAVs
    noise_profiles = ("pc_fan", "hvac_hum", "mic_hiss", "keyboard_cafe")
    for kind in noise_profiles:
        samples = [0.0] * dur_samples
        b0 = b1 = b2 = b3 = b4 = b5 = b6 = 0.0
        for i in range(dur_samples):
            t = i / SAMPLE_RATE
            w = rng.uniform(-1.0, 1.0)
            b0 = 0.99886 * b0 + w * 0.0555179
            b1 = 0.99332 * b1 + w * 0.0750759
            b2 = 0.96900 * b2 + w * 0.1538520
            b3 = 0.86650 * b3 + w * 0.3104856
            b4 = 0.55000 * b4 + w * 0.5329522
            b5 = -0.7616 * b5 - w * 0.0168980
            pink = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362) * 0.08
            b6 = w * 0.115926
            if kind == "pc_fan":
                val = pink + 0.03 * math.sin(2.0 * math.pi * 120.0 * t) + 0.02 * math.sin(2.0 * math.pi * 240.0 * t)
            elif kind == "hvac_hum":
                val = pink * 0.7 + 0.05 * math.sin(2.0 * math.pi * 60.0 * t) + 0.025 * math.sin(2.0 * math.pi * 120.0 * t)
            elif kind == "mic_hiss":
                val = 0.04 * w + 0.4 * pink
            else:
                click = 0.18 * w if (i % 9600) < 240 else 0.0
                val = 0.6 * pink + click
            samples[i] = max(-0.9, min(0.9, val))
        write_pcm16_mono_48k_wav(noise_dir / f"synth_{kind}_48k.wav", samples)

    # Generate synthetic Room Impulse Responses (RT60 = 180..420 ms)
    for idx, rt60 in enumerate((0.18, 0.28, 0.42)):
        rir_len = int(SAMPLE_RATE * 0.25)
        tau = rt60 / math.log(1000.0)
        rir = [0.0] * rir_len
        rir[0] = 0.85
        for i in range(96, rir_len):
            t = i / SAMPLE_RATE
            rir[i] = 0.15 * rng.uniform(-1.0, 1.0) * math.exp(-t / tau)
        write_pcm16_mono_48k_wav(rir_dir / f"synth_room_{idx}_rt{int(rt60 * 1000)}ms.wav", rir)

    print(
        f"Generated synthetic 48 kHz bootstrap WAVs into {clean_dir}, {noise_dir}, and {rir_dir}."
    )


def download_sample_dataset(data_root: Path, allow_synthetic_fallback: bool, seed: int) -> None:
    """Attempts huggingface_hub or direct HTTP bootstrap into ./data/{clean,noise,rir}."""
    clean_dir = data_root / "clean"
    noise_dir = data_root / "noise"
    rir_dir = data_root / "rir"
    clean_dir.mkdir(parents=True, exist_ok=True)
    noise_dir.mkdir(parents=True, exist_ok=True)
    rir_dir.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    try:
        import huggingface_hub  # type: ignore  # noqa: F401

        print("Detected huggingface_hub; checking Hugging Face sample mirrors...")
    except ImportError:
        print("huggingface_hub not installed; using urllib HTTP bootstrap where reachable...")

    for subset, items in SAMPLE_HTTP_MANIFEST.items():
        target_dir = data_root / subset
        for filename, url in items:
            dst = target_dir / filename
            if dst.exists() and dst.stat().st_size > 1024:
                downloaded += 1
                continue
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "diam-audio-trainer/0.1"})
                with urllib.request.urlopen(req, timeout=8) as resp:
                    if resp.status == 200:
                        dst.write_bytes(resp.read())
                        downloaded += 1
            except Exception as exc:
                print(f"Note: could not fetch {url} ({exc})")

    have_clean = any(clean_dir.glob("*.wav"))
    have_noise = any(noise_dir.glob("*.wav"))
    have_rir = any(rir_dir.glob("*.wav"))
    if not (have_clean and have_noise and have_rir):
        if allow_synthetic_fallback:
            print("Using --generate-synthetic-fallback to populate missing 48 kHz WAVs...")
            generate_synthetic_dataset_files(data_root, seed=seed)
        else:
            raise SystemExit(
                f"Dataset incomplete in {data_root} (downloaded={downloaded}). "
                "Supply local WAVs in ./data/{clean,noise,rir} or pass --generate-synthetic-fallback."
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
            raw_bg_3 = (
                v_l3
                if (float(bin_min[3]) > 2.2 * v_l3 and float(bin_min[3]) < float(bin_min[4]))
                else float(bin_min[3])
            )

            target_noise = np.empty(NUM_BINS, dtype=np.float32)
            target_noise[0] = bin_min[0] * np.float32(2.50)
            for k in (1, 2):
                slope_cap = 4.0 * raw_bg_3 * (3.0 / float(k))
                target_noise[k] = np.float32(min(float(bin_min[k]), slope_cap) * 2.00)
            target_noise[3] = np.float32(raw_bg_3 * 1.50)

            v_left_low = min(float(bin_min[1]), float(bin_min[2]), float(bin_min[3]))
            for k in (4, 5):
                bg = (
                    v_left_low
                    if (float(bin_min[k]) > 2.2 * v_left_low and float(bin_min[k]) < float(bin_min[k + 1]))
                    else float(bin_min[k])
                )
                target_noise[k] = np.float32(bg * 1.50)

            for k in range(6, NUM_BINS - 3):
                lo_start = max(k - 3, 1)
                v_left = float(np.min(bin_min[lo_start:k]))
                v_right = float(np.min(bin_min[k + 1 : k + 4]))
                valley_gm = math.sqrt(v_left * v_right)
                bg = valley_gm if float(bin_min[k]) > 2.2 * valley_gm else float(bin_min[k])
                target_noise[k] = np.float32(bg * 1.45)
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
        self, clean_dry: "np.ndarray", interference: "np.ndarray", noisy_reverb: "np.ndarray"
    ) -> tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
        """Returns `(features [T, 64], irm_targets [T, 32], clean_bands [T, 32])`."""
        np = self.np
        noisy_bins = self._stft_bin_power(noisy_reverb)
        est_noise_bins = self._track_noise_psd(noisy_bins)
        clean_bins = self._stft_bin_power(clean_dry)
        interf_bins = self._stft_bin_power(interference)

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
        interf_bands = interf_bins @ self.fb.T
        # Ideal Ratio Mask (Wiener/IRM sqrt ratio) suppressing both additive noise and late reverb.
        irm = np.sqrt(clean_bands / (clean_bands + interf_bands + np.float32(PSD_FLOOR)))
        irm = np.clip(irm, MIN_GAIN, 1.0).astype(np.float32)
        silent_mask = np.sum(clean_bands, axis=1) < 1.0e-8
        irm[silent_mask] = np.float32(MIN_GAIN)

        return gru_inputs, irm, clean_bands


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


def fft_convolve_same(sig: "np.ndarray", rir: "np.ndarray", np) -> "np.ndarray":
    """Fast linear convolution truncated to `len(sig)` preserving energy normalization."""
    n = len(sig)
    m = len(rir)
    if m == 0:
        return sig
    nfft = 1 << (n + m - 1).bit_length()
    s_f = np.fft.rfft(sig.astype(np.float64), n=nfft)
    r_f = np.fft.rfft(rir.astype(np.float64), n=nfft)
    conv = np.fft.irfft(s_f * r_f, n=nfft)[:n]
    energy = math.sqrt(float(np.sum(rir.astype(np.float64) ** 2)) + 1.0e-12)
    return (conv / energy).astype(np.float32)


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
    max_h = min(12, int(6500.0 / f0))
    for h in range(1, max_h + 1):
        freq = h * f0
        amp = 1.0 / (1.0 + ((freq - f1) / bw1) ** 2) + g2 / (1.0 + ((freq - f2) / bw2) ** 2)
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        sig += np.float32(amp) * np.sin(np.float32(2.0 * math.pi * freq) * t + np.float32(phase))

    syll_rate = float(rng.uniform(1.5, 4.0))
    syll_phase = float(rng.uniform(0.0, 2.0 * math.pi))
    duty_thresh = float(rng.uniform(-0.1, 0.45))
    syll = np.sin(np.float32(2.0 * math.pi * syll_rate) * t + np.float32(syll_phase))
    env = np.clip((syll - duty_thresh) / max(1.0 - duty_thresh, 0.1), 0.0, 1.0)
    sig *= env

    rms = float(np.sqrt(np.mean(sig * sig)))
    if rms > 1.0e-8:
        target_rms = float(10.0 ** (rng.uniform(-24.0, -14.0) / 20.0))
        sig *= np.float32(target_rms / rms)
    return sig.astype(np.float32)


def generate_colored_noise(num_samples: int, kind: str, rng, np) -> "np.ndarray":
    """Generates stationary pink, HVAC/fan, white, or brown noise."""
    white = rng.uniform(-1.0, 1.0, size=num_samples).astype(np.float32)
    if kind == "white":
        return (white * np.float32(0.10)).astype(np.float32)

    out = np.empty(num_samples, dtype=np.float32)
    if kind in ("pink", "fan"):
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
        if kind == "fan":
            t = np.arange(num_samples, dtype=np.float32) / np.float32(SAMPLE_RATE)
            out += np.float32(0.03) * np.sin(np.float32(2.0 * math.pi * 120.0) * t)
        return out

    pole = 0.92 if kind == "brown" else -0.45
    acc = 0.0
    for i in range(num_samples):
        acc = pole * acc + (1.0 - abs(pole)) * float(white[i])
        out[i] = np.float32(acc * 0.25)
    return out


def build_training_sequences(args, np) -> tuple["np.ndarray", "np.ndarray", "np.ndarray", dict]:
    extractor = NsFeatureExtractor(np)
    rng = np.random.default_rng(args.seed)
    seq_frames = 200  # 2.0 s per sequence
    seq_samples = seq_frames * FRAME_SIZE

    clean_clips: list["np.ndarray"] = []
    noise_clips: list["np.ndarray"] = []
    rir_clips: list["np.ndarray"] = []

    if args.clean_dir is not None:
        clean_paths = sorted(Path(args.clean_dir).rglob("*.wav"))
        if not clean_paths:
            raise SystemExit(f"No WAV files found in --clean-dir: {args.clean_dir}")
        clean_clips = [read_wav_mono_48k(p, np) for p in clean_paths]

    if args.noise_dir is not None:
        noise_paths = sorted(Path(args.noise_dir).rglob("*.wav"))
        if not noise_paths:
            raise SystemExit(f"No WAV files found in --noise-dir: {args.noise_dir}")
        noise_clips = [read_wav_mono_48k(p, np) for p in noise_paths]

    if args.self_noise_wav is not None:
        self_path = Path(args.self_noise_wav)
        if not self_path.is_file():
            raise SystemExit(f"Custom mic noise WAV not found: {self_path}")
        noise_clips.append(read_wav_mono_48k(self_path, np))

    if args.rir_dir is not None:
        rir_paths = sorted(Path(args.rir_dir).rglob("*.wav"))
        if not rir_paths:
            raise SystemExit(f"No RIR WAV files found in --rir-dir: {args.rir_dir}")
        rir_clips = [read_wav_mono_48k(p, np) for p in rir_paths]

    all_x = []
    all_y = []
    all_w = []
    eval_examples = []

    use_wav = len(clean_clips) > 0 or len(noise_clips) > 0
    num_sequences = max(96, len(clean_clips) * 8) if use_wav else 96

    noise_kinds = ("pink", "fan", "brown", "white")
    for idx in range(num_sequences):
        if clean_clips:
            c = clean_clips[idx % len(clean_clips)]
            if len(c) < seq_samples:
                c_seg = np.tile(c, (seq_samples // max(len(c), 1)) + 1)[:seq_samples]
            else:
                start = int(rng.integers(0, len(c) - seq_samples + 1))
                c_seg = c[start : start + seq_samples]
        else:
            c_seg = (
                np.zeros(seq_samples, dtype=np.float32)
                if idx % 10 == 0
                else generate_synthetic_speech(seq_samples, rng, np)
            )

        if noise_clips:
            n = noise_clips[int(rng.integers(0, len(noise_clips)))]
            if len(n) < seq_samples:
                n_seg = np.tile(n, (seq_samples // max(len(n), 1)) + 1)[:seq_samples]
            else:
                start = int(rng.integers(0, len(n) - seq_samples + 1))
                n_seg = n[start : start + seq_samples]
        else:
            n_seg = generate_colored_noise(seq_samples, noise_kinds[idx % len(noise_kinds)], rng, np)

        # Convolve with optional RIR so the model suppresses late reverb tails cleanly.
        if rir_clips and (idx % 3 != 0):
            rir = rir_clips[int(rng.integers(0, len(rir_clips)))]
            reverb_speech = fft_convolve_same(c_seg, rir, np)
            # Early 5 ms (240 samples) acts as direct-path target for dereverberation.
            direct_rir = np.zeros_like(rir)
            early_n = min(len(rir), 240)
            direct_rir[:early_n] = rir[:early_n]
            c_dry = fft_convolve_same(c_seg, direct_rir, np)
            late_reverb = reverb_speech - c_dry
        else:
            c_dry = c_seg
            late_reverb = np.zeros(seq_samples, dtype=np.float32)

        snr_db = float(rng.uniform(-5.0, 20.0))
        c_rms = float(np.sqrt(np.mean(c_dry * c_dry)))
        n_rms = float(np.sqrt(np.mean(n_seg * n_seg)))
        if c_rms > 1.0e-8 and n_rms > 1.0e-8:
            scale = (c_rms / (10.0 ** (snr_db / 20.0))) / n_rms
            n_seg = n_seg * np.float32(scale)

        interference = n_seg + late_reverb
        noisy_mix = c_dry + interference
        x_seq, y_seq, clean_bands = extractor.extract_pair(c_dry, interference, noisy_mix)

        # Perceptual speech-distortion weights prioritize active vocal formants.
        speech_energy = np.clip(clean_bands / (np.max(clean_bands) + 1.0e-9), 0.1, 1.0)
        weights = (0.5 + 1.5 * speech_energy).astype(np.float32)

        all_x.append(x_seq)
        all_y.append(y_seq)
        all_w.append(weights)
        if idx >= num_sequences - 8:
            eval_examples.append((c_dry, interference, noisy_mix, x_seq))

    return np.stack(all_x, axis=0), np.stack(all_y, axis=0), np.stack(all_w, axis=0), {
        "eval_examples": eval_examples,
        "extractor": extractor,
    }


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
    """Reference INT8 `ns.rs` GRU forward pass in NumPy to verify quantization parity."""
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


def evaluate_heldout_metrics(model, blob: bytes, eval_info: dict, device, np, torch) -> tuple[float, float]:
    """Computes FP32 vs INT8 cosine similarity and held-out SNR improvement (dB)."""
    cos_sims = []
    snr_gains_db = []
    extractor: NsFeatureExtractor = eval_info["extractor"]

    for c_dry, interf, _noisy, x_seq in eval_info["eval_examples"]:
        with torch.no_grad():
            x_t = torch.from_numpy(x_seq).unsqueeze(0).to(device)
            fp32 = torch.clamp(model(x_t), MIN_GAIN, 1.0).cpu().numpy()[0]
        int8 = run_quantized_gru_numpy(blob, x_seq, np)

        dot = float(np.sum(fp32 * int8))
        norm = math.sqrt(float(np.sum(fp32 * fp32)) * float(np.sum(int8 * int8)) + 1.0e-12)
        cos_sims.append(dot / norm)

        clean_bands = extractor._stft_bin_power(c_dry) @ extractor.fb.T
        interf_bands = extractor._stft_bin_power(interf) @ extractor.fb.T
        c_pow = float(np.sum(clean_bands))
        n_pow = float(np.sum(interf_bands))
        if c_pow > 1.0e-8 and n_pow > 1.0e-8:
            in_snr = 10.0 * math.log10(c_pow / n_pow)
            g2 = int8 * int8
            out_sig = float(np.sum(clean_bands * g2))
            out_noise = float(np.sum(interf_bands * g2)) + 1.0e-12
            out_snr = 10.0 * math.log10(max(out_sig, 1.0e-12) / out_noise)
            snr_gains_db.append(out_snr - in_snr)

    mean_cos = sum(cos_sims) / max(len(cos_sims), 1)
    mean_snr_imp = sum(snr_gains_db) / max(len(snr_gains_db), 1)
    return mean_cos, mean_snr_imp


def train(args) -> int:
    data_root = Path(args.data_dir)
    if args.download_sample_dataset:
        download_sample_dataset(
            data_root, allow_synthetic_fallback=args.generate_synthetic_fallback, seed=args.seed
        )
        if args.clean_dir is None:
            args.clean_dir = str(data_root / "clean")
        if args.noise_dir is None:
            args.noise_dir = str(data_root / "noise")
        if args.rir_dir is None and any((data_root / "rir").glob("*.wav")):
            args.rir_dir = str(data_root / "rir")
    elif args.generate_synthetic_fallback and args.clean_dir is None and args.noise_dir is None:
        generate_synthetic_dataset_files(data_root, seed=args.seed)
        args.clean_dir = str(data_root / "clean")
        args.noise_dir = str(data_root / "noise")
        args.rir_dir = str(data_root / "rir")

    np, torch, nn, F = _require_ml_deps()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"Preparing 48 kHz neural NS & de-reverb dataset (seed={args.seed})...")
    x_np, y_np, w_np, eval_info = build_training_sequences(args, np)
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

    n_train = max(1, int(0.85 * len(x_np)))
    train_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(x_np[:n_train]),
        torch.from_numpy(y_np[:n_train]),
        torch.from_numpy(w_np[:n_train]),
    )
    loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for bx, by, bw in loader:
            bx = bx.to(device)
            by = by.to(device)
            bw = bw.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            # Perceptual speech-distortion-weighted MSE + L1 loss.
            sq = (pred - by) ** 2
            l1 = torch.abs(pred - by)
            loss = torch.mean(bw * (sq + 0.30 * l1))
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
    cos_sim, snr_imp = evaluate_heldout_metrics(model, blob, eval_info, device, np, torch)
    print(f"Quantized INT8 vs FP32 cosine similarity: {cos_sim:.6f} (target > 0.995000)")
    print(f"Held-out noisy/reverb SNR improvement:   +{snr_imp:.2f} dB (target > +16.00 dB)")

    if cos_sim <= 0.995:
        print(f"Warning: INT8 cosine similarity {cos_sim:.4f} <= 0.995", file=sys.stderr)
    if snr_imp <= 16.0:
        print(f"Warning: held-out SNR improvement +{snr_imp:.2f} dB <= +16.0 dB", file=sys.stderr)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)

    summary = verify_weights_bytes(blob)
    print_verification_report(out_path, summary)
    print("\nNext steps to bake weights into diam-audio-core and verify:")
    print("  cargo test -p diam-audio-core --release --test aec_and_ns_metrics")
    print("  cargo build --release --workspace")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end 48 kHz neural NS & de-reverb trainer for diam-audio-core."
    )
    parser.add_argument(
        "--clean-dir",
        type=str,
        default=None,
        help="Directory containing clean speech WAV files (auto-resampled to 48 kHz mono).",
    )
    parser.add_argument(
        "--noise-dir",
        type=str,
        default=None,
        help="Directory containing noise WAV files (auto-resampled to 48 kHz mono).",
    )
    parser.add_argument(
        "--self-noise-wav",
        type=str,
        default=None,
        help="Optional user desk microphone noise WAV (e.g. recorded via diam-audio live --record-out).",
    )
    parser.add_argument(
        "--rir-dir",
        type=str,
        default=None,
        help="Optional directory containing Room Impulse Response (RIR) WAVs for de-reverb training.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data",
        help="Bootstrap dataset root directory (default: ./data).",
    )
    parser.add_argument(
        "--download-sample-dataset",
        action="store_true",
        help="Download 48 kHz speech/noise subsets into ./data/{clean,noise,rir}.",
    )
    parser.add_argument(
        "--generate-synthetic-fallback",
        action="store_true",
        help="Generate synthetic 48 kHz clean/noise/RIR WAVs in --data-dir if offline or empty.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Train in-memory on deterministic synthetic speech harmonics and colored noise.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=60,
        help="Number of training epochs (default: 60).",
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
        default=DEFAULT_OUT_PATH,
        help=f"Output binary path (default: {DEFAULT_OUT_PATH}).",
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