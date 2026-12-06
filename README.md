# `diam-audio-core`

Zero-dependency, memory-safe real-time voice DSP & constant-size Opus engine in pure Rust.

> **Demand Precision, Deliver Excellence** | Licensed under **LGPL-3.0**

Built as a `#![no_std]` + `alloc` pure-Rust DSP and Opus Fullband engine with zero C/C++ build dependencies, page-locked volatile-zeroized memory (`ArenaPool`), hardware-accelerated SIMD (`AVX2 + FMA`, `NEON`, `Scalar`), an arena-backed QUIC jitter buffer with in-band LBRR FEC, and native bindings for C11, Java 21+ Project Panama FFM, Android / GrapheneOS ART JNI, WASAPI, AAudio, PipeWire/ALSA, and standalone CLI verification.

---

## Key Capabilities

- **Zero C/C++ Build Dependencies:** Compiles cleanly via `cargo build --release` without C compilers, `build.rs` scripts, CMake, `bindgen`, `pkg-config`, OpenSSL, or `libopus`. Windows release artifacts link `+crt-static` with zero external MSVC/UCRT runtime DLLs (`KERNEL32.dll`, `ntdll.dll`, `bcryptprimitives.dll`, `api-ms-win-core-synch-l1-2-0.dll` only).
- **Strict `unsafe` Isolation:** Crate roots enforce `#![deny(unsafe_code)]`; `unsafe` is confined to SIMD intrinsics (`src/simd/`), arena memory locking/volatile zeroization (`src/arena.rs`), C11/JNI ABI boundaries (`diam-audio-ffi/src/lib.rs`), and OS audio drivers (`diam-audio-io/src/`).
- **Deterministic Real-Time Execution:** After `DiamPipeline::new()`, hot-path methods (`process_encode`, `process_decode`, `push_jitter_packet`, `pop_jitter_frame`, `report_buffer_fill`, `reset`) perform zero heap allocations, zero mutex locks, zero syscalls, and zero panics.
- **Anti-Surveillance & Privacy Invariants:**
  - Constant-size RFC 6716 CBR packets (`DTX = false`, `stddev(packet_len) == 0.0`) preventing VBR traffic analysis.
  - Linear-phase 127-tap symmetric Kaiser ultrasonic brickwall FIR (`> 65 dB` attenuation at `>= 21.5 kHz`, `< 0.05 dB` passband ripple up to `19.5 kHz`, flat FIR group delay) + `-126.0 dBFS` `Xoshiro256**` TPDF micro-dither.
  - Immediate `core::ptr::write_volatile` scrubbing on caller PCM/packet buffers, OS DMA/mmap capture buffers before release back to the audio server, `JitterBuffer` slots on pop/eviction, and all `262,144` arena bytes on drop.
- **Broadcast Voice DSP Graph (48 kHz internal):**
  - 5-band `f64` DF2T vocal conditioning EQ (80 Hz Butterworth HPF, 140 Hz warmth low-shelf, 320 Hz boxiness cut, 4.5 kHz presence peak, 10 kHz air high-shelf; toggleable via `PipelineConfig::bypass_vocal_eq`).
  - 16-partition (`160 ms` tail) PBFDAF Acoustic Echo Canceller with coherence double-talk detector (`> 25 dB` ERLE, `> 0.92` double-talk correlation) + Wiener residual echo suppressor.
  - 32-band Bark spectral minimum-statistics + Ephraim-Malah MMSE-LSA + quantized INT8 `GRU(64 -> 64) -> Linear(64 -> 32)` neural noise suppressor (`crates/diam-audio-core/weights/diam_ns_gru_int8.bin`, `29,972` bytes).
  - Split-band 7.2 kHz (`Q = 3.2`) de-esser (`-18 dBFS` threshold, `-4.5 dB` max), 3.5:1 soft-knee vocal compressor (`-18 dBFS` threshold, `+1.0 dB` makeup), VAD-gated RMS AGC (`+6.0 dB` ceiling, `-42.0 dBFS` threshold, `150 ms` hangover timer), and 2 ms lookahead brickwall limiter (`-1.0 dBFS` ceiling).
  - 256-phase, 64-tap Kaiser polyphase resampler (`8 / 16 / 24 / 32 / 44.1 / 48 kHz`) with `±500 ppm` PI clock-drift compensation.
- **Pure-Rust Opus Fullband + In-Band LBRR FEC + QUIC Jitter Buffer:**
  - RFC 6716 / RFC 8251 CELT & Hybrid (`10 ms` / `20 ms`, mono / stereo), transient short-block MDCT switching, strict bit-budget enforcement (`fixed_packet_bytes >= (bitrate_bps * frame_ms / 8000) + 4`), RFC 6716 Section 2.1.5 in-band LBRR FEC (`Decoder::decode_fec`), and 16-slot adaptive (`20–80 ms`) arena `JitterBuffer`.

---

## Verified Benchmark & Quality Metrics

Measured with `cargo run --release --locked -p diam-audio-cli -- bench --sample-rate 48000 --frame-ms 10 --iterations 50000` on `x86_64` (`AVX2 + FMA`, full 127-tap FIR + broadcast vocal EQ/dynamics + NS + AGC + limiter + Opus + LBRR):

| Metric | Observed Value | Budget / Gate |
| --- | --- | --- |
| Single-frame `min` latency | `87.30 us` (`0.0873 ms`) | - |
| Single-frame `mean` / `p50` | `93.02 us` / `91.60 us` | - |
| Single-frame `p99` / `p99.9` | `125.50 us` / `144.20 us` | - |
| Single-frame **`P99.99`** | **`164.60 us` (`0.1646 ms`)** | `< 2.00 ms` |
| Single-frame `max` (`50,000` frames) | `230.50 us` (`0.2305 ms`) | `< 2.00 ms` |
| Stripped `diam-audio.exe` / `diamaudio.dll` | `1.73 MiB` / `1.10 MiB` | `< 3.5 MiB` |
| Ultrasonic cut (`>= 21.5 kHz`) | `> 65.0 dB` (`< 0.05 dB` ripple `<= 19.5 kHz`) | `> 65.0 dB` |
| AECl 120 ms RIR ERLE / Double-talk corr | `> 25.0 dB` / `> 0.92` | `> 25.0 dB` / `> 0.92` |
| NS suppression (5 dB pink / fan / HVAC / hiss) | `> 14.0 dB` pink, `>= 15.0 dB` fan/HVAC/hiss | `> 14.0 dB` |
| Wire packet length invariance (`5,000` frames) | `stddev == 0.0` | `stddev == 0.0` |

---

## Architecture & Workspace Layout

```mermaid
flowchart LR
    MIC["Mic PCM + OS DMA Scrub"] --> RES["Stage 5: Polyphase Resampler (48 kHz + PI Drift)"]
    RES --> S1["Stage 1: 20 Hz HPF + 127-Tap Kaiser FIR + 5-Band Vocal EQ + -126 dBFS Dither"]
    S1 --> S2["Stage 2: 16-Part PBFDAF AEC + Coherence DTD + Wiener RES"]
    S2 --> S3["Stage 3: 32-Band Bark MMSE-LSA + INT8 GRU NS"]
    S3 --> S4["Stage 4: De-Esser + 3.5:1 Comp + VAD AGC (+9 dB) + 2 ms Limiter"]
    S4 --> S6["Stage 6: Pure-Rust Opus (CELT/Hybrid + LBRR FEC + Constant-Size Padder)"]
    S6 --> NET["Fixed-Size QUIC Packet (stddev == 0)"]
    NET --> JB["16-Slot Arena JitterBuffer (20-80 ms) + LBRR FEC -> PLC"]
```

| Path | Description |
| --- | --- |
| [`crates/diam-audio-codec/`](crates/diam-audio-codec/) | `#![no_std]` + `alloc` pure-Rust RFC 6716 Opus Fullband codec, MDCT, PVQ, LBRR FEC, and `ConstantSizePadder` |
| [`crates/diam-audio-core/`](crates/diam-audio-core/) | `#![no_std]` + `alloc` DSP graph, `ArenaPool`, `SpscRingBuffer`, `JitterBuffer`, SIMD (`AVX2`/`NEON`/`Scalar`), INT8 GRU weights |
| [`crates/diam-audio-ffi/`](crates/diam-audio-ffi/) | C11 ABI library (`diamaudio`: `cdylib`, `staticlib`, `rlib`) + optional `android-jni` / `io-aaudio` (`publish = false`) |
| [`crates/diam-audio-io/`](crates/diam-audio-io/) | Feature-gated OS backends (`io-aaudio`, `io-wasapi`, `io-pipewire`) with exclusive mode, device ID routing, and DMA scrubbing |
| [`crates/diam-audio-cli/`](crates/diam-audio-cli/) | Standalone `diam-audio` CLI (`process`, `decode`, `verify-privacy`, `bench`, `inspect`, `live`) |
| [`include/diamaudio.h`](include/diamaudio.h) | Canonical C11 ABI header (`DIAM_AUDIO_ABI_VERSION = 0x00010000u`) |
| [`bindings/java/com/diamtek/audio/DiamAudioFFM.java`](bindings/java/com/diamtek/audio/DiamAudioFFM.java) | Zero-copy Java 21+ Project Panama FFM binding (`Linker.Option.critical(true)`) |
| [`bindings/kotlin/com/diamtek/audio/DiamAudio.kt`](bindings/kotlin/com/diamtek/audio/DiamAudio.kt) | Zero-copy Android / GrapheneOS Kotlin JNI binding (`ByteBuffer.allocateDirect`) |
| [`tools/train_ns_weights.py`](tools/train_ns_weights.py) | End-to-end 48 kHz PyTorch/NumPy neural NS/de-reverb trainer & `DIAMNS01` INT8 serializer |
| [`scripts/package_release.ps1`](scripts/package_release.ps1) | Windows release bundler, `< 3.5 MB` + PE import auditor, and Scoop manifest sync |

---

## Quickstart

### Installation

```bash
# Library (pure-Rust #![no_std] DSP + Opus engine)
cargo add diam-audio-core

# CLI binary
cargo install diam-audio-cli
```

```powershell
# Windows (Scoop)
scoop bucket add diamtek https://github.com/DiamTek/scoop-bucket
scoop install diam-audio
```

### Toolchain (`rust-toolchain.toml`)

Workspace crates target Rust `edition = "2024"` (`resolver = "3"`, MSRV `1.102`). Root [`rust-toolchain.toml`](rust-toolchain.toml) defaults to `nightly` with `rustfmt`, `clippy`, `rust-src`, and `miri`, while keeping crate code `#![feature(...)]`-free so downstream stable Edition 2024 consumers compile cleanly.

```bash
# Build release workspace + run all unit, integration, I/O, and security pentest gates
cargo build --release --workspace
cargo test --workspace --release
cargo test -p diam-audio-io --all-features --release
cargo test -p diam-audio-ffi --features android-jni --release
cargo test --workspace --test security_pentest --release
cargo test -p diam-audio-ffi --features android-jni --test security_pentest --release
RUSTFLAGS="--cfg loom" cargo test -p diam-audio-core --release loom_spsc_concurrency

# Package isolation dry-run & latency benchmark
cargo package --workspace --no-verify --allow-dirty
cargo run --release -p diam-audio-cli -- bench --sample-rate 48000 --frame-ms 10 --iterations 50000
```

### CLI Examples (`diam-audio`)

```bash
# Process WAV through DSP + constant-size Opus container (.dopus)
diam-audio process --input mic.wav --ref speaker.wav --out stream.dopus --frame-ms 10 --bitrate 48000 --pad-bytes 80 --privacy-strict

# Verify packet-length constancy and >65 dB ultrasonic rejection
diam-audio verify-privacy --input stream.dopus --expected-packet-bytes 80

# Decode .dopus back to 32-bit float WAV with simulated 5% packet loss
diam-audio decode --input stream.dopus --out recovered.wav --simulate-loss-pct 5.0

# Record processed loopback audio to WAV (also works for microphone self-noise capture)
diam-audio live --loopback --duration-secs 10 --record-out mic_capture.wav
```

---

## Documentation

- [**Integration Guide (`docs/INTEGRATION.md`)**](docs/INTEGRATION.md) — Production code for Rust Cargo/`#![no_std]`, Java 21+ Project Panama FFM, Android/GrapheneOS Kotlin + AAudio + QUIC, C11/C++ (`diamaudio.h`), and CLI workflows.
- [**Architecture Reference (`docs/ARCHITECTURE.md`)**](docs/ARCHITECTURE.md) — Deep dive into arena memory layout, SPSC, `JitterBuffer`, SIMD kernels, 6-stage DSP math, LBRR FEC, and verification gates.
- [**Security & Threat Model (`docs/SECURITY.md`)**](docs/SECURITY.md) — Nation-state anti-surveillance hardening, DMA scrubbing, FFI safety, and pentest verification.
- [**Neural NS Training Guide (`docs/TRAINING.md`)**](docs/TRAINING.md) — 48 kHz dataset bootstrap, custom mic self-noise & room RIR calibration, INT8 quantization, and weight baking.
- [**Contributing (`docs/CONTRIBUTING.md`)**](docs/CONTRIBUTING.md) & [**Changelog (`docs/CHANGELOG.md`)**](docs/CHANGELOG.md).