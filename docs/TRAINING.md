# Neural Noise Suppression & De-Reverb Training Guide

Stage 3 combines Ephraim-Malah MMSE-LSA spectral suppression with a statically baked quantized INT8 `GRU(64 -> 64) -> Linear(64 -> 32)` neural mask stored in [`crates/diam-audio-core/weights/diam_ns_gru_int8.bin`](../crates/diam-audio-core/weights/diam_ns_gru_int8.bin) (`29,972` bytes exact, magic `DIAMNS01`).

[`tools/train_ns_weights.py`](../tools/train_ns_weights.py) mirrors [`crates/diam-audio-core/src/dsp/ns.rs`](../crates/diam-audio-core/src/dsp/ns.rs) bit-for-bit across `48 kHz` framing (`480`-sample hop, `960`-sample periodic sqrt-Hann window, `1024`-pt FFT), 32-band Bark/ERB filterbank, minimum-statistics noise PSD tracking, log-SNR + temporal delta features, and per-row symmetric INT8 quantization.

---

## 1. Environment Setup

Format verification (`--verify-format`) uses pure Python stdlib. Full offline training requires Python 3.10+, `numpy`, and `torch` (and optionally `huggingface_hub` for dataset downloads):

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install numpy torch huggingface_hub
```

---

## 2. Capture Custom Desk Mic & Room Noise (Optional)

Record 10 seconds of ambient room hum, PC fan noise, keyboard clatter, or USB/ADC microphone self-noise directly at `48 kHz` mono:

```bash
cargo run --release -p diam-audio-cli -- live --loopback --sample-rate 48000 --channels 1 --duration-secs 10 --record-out mic_self_noise.wav
```

---

## 3. Bootstrap Dataset & Train INT8 Weights

### Option A: Automated 48 kHz Sample Dataset + Synthetic Fallback

```bash
python tools/train_ns_weights.py \
  --download-sample-dataset \
  --generate-synthetic-fallback \
  --epochs 60 \
  --out crates/diam-audio-core/weights/diam_ns_gru_int8.bin
```

### Option B: Custom Speech, Noise, Microphone Calibration & Room Impulse Responses

```bash
python tools/train_ns_weights.py \
  --clean-dir ./data/clean \
  --noise-dir ./data/noise \
  --self-noise-wav ./mic_self_noise.wav \
  --rir-dir ./data/rir \
  --epochs 80 \
  --batch-size 16 \
  --lr 2e-3 \
  --out crates/diam-audio-core/weights/diam_ns_gru_int8.bin
```

`train_ns_weights.py` mixes clean speech with noise and room impulse responses across `-5 dB` to `+20 dB` SNRs, trains against perceptual speech-distortion-weighted IRM targets (early 5 ms direct path target for dereverberation), quantizes weights symmetrically per row (`scale_f32 + i8`), and checks held-out INT8 vs FP32 cosine similarity (`> 0.995`) and SNR improvement (`> +16 dB`).

---

## 4. Verify & Bake Weights into Rust Binaries

Because `ns.rs` embeds `crates/diam-audio-core/weights/diam_ns_gru_int8.bin` at compile time via `include_bytes!`, rebuild after writing new weights:

```bash
# 1. Validate binary format & quantization statistics (stdlib-only)
python tools/train_ns_weights.py --verify-format crates/diam-audio-core/weights/diam_ns_gru_int8.bin

# 2. Verify Stage 2 AEC & Stage 3 NS acoustic metrics (>14 dB pink noise, >=15 dB fan/HVAC/hiss)
cargo test -p diam-audio-core --release --test aec_and_ns_metrics

# 3. Rebuild release workspace and shared libraries with newly baked weights
cargo build --release --workspace
```