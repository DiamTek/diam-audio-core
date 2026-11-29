# Changelog

All notable changes to `diam-audio-core` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-11-29

### Added

- **Workspace & Toolchain Baseline:** Rust `1.102`, `edition = "2024"`, `LGPL-3.0` licensing across all 5 workspace crates (`diam-audio-core`, `diam-audio-codec`, `diam-audio-ffi`, `diam-audio-io`, `diam-audio-cli`) with zero C/C++ build dependencies and `#![deny(unsafe_code)]` isolation.
- **Core Memory & Concurrency (`diam-audio-core`):**
  - `#![no_std]` + `alloc` `DiamPipeline` (`PipelineConfig`, `PipelineState`, `Error`) executing internal processing at `48,000 Hz` in `10 ms` (`480`-sample) quanta with zero real-time heap allocations, locks, syscalls, or panics.
  - `ArenaPool` (`crates/diam-audio-core/src/arena.rs`): `256 KiB` (`262,144`-byte), 64-byte-aligned pool with `mlock` / `VirtualLock` page locking (`STATUS_MLOCK_DEGRADED` fallback) and `core::ptr::write_volatile` scrubbing on drop.
  - `SpscRingBuffer` (`crates/diam-audio-core/src/spsc.rs`): wait-free, cache-line-padded `4096`-sample ring buffer with EMA fill-level drift telemetry and `loom` concurrency verification (`loom_spsc_concurrency`).
  - `FtzGuard` (`crates/diam-audio-core/src/dsp/ftz.rs`): RAII hardware Flush-to-Zero (FTZ) and Denormals-Are-Zero (DAZ) guard.
  - Runtime-dispatched SIMD kernels (`crates/diam-audio-core/src/simd/`): `AVX2` + FMA (`x86_64`), `NEON` (`aarch64`), and portable `Scalar` fallback.
- **DSP Pipeline Stages (`crates/diam-audio-core/src/dsp/`):**
  - Stage 1 (`biquad.rs`, `dither.rs`): 2nd-order `20 Hz` Butterworth HPF, 8th-order `20 kHz` Butterworth LPF (and 8th-order Elliptic/Cauer brickwall LPF in `privacy_strict` mode), plus `Xoshiro256**` `-126 dBFS` TPDF anti-fingerprinting micro-dither.
  - Stage 2 (`aec.rs`): 16-partition (`160 ms` tail), 1024-point FFT Partitioned-Block Frequency-Domain NLMS Acoustic Echo Canceller with coherence double-talk detector and Wiener residual echo suppressor.
  - Stage 3 (`ns.rs`, `weights/diam_ns_gru_int8.bin`): 32-band Bark spectral + quantized INT8 GRU neural noise suppressor.
  - Stage 4 (`agc.rs`): VAD-gated RMS AGC (`[-12 dB, +24 dB]`) and `2 ms` (`96`-sample) lookahead brickwall limiter (`-1.0 dBFS` ceiling).
  - Stage 5 (`resampler.rs`): 256-phase, 64-tap Kaiser-windowed polyphase resampler supporting `8000`, `16000`, `24000`, `32000`, `44100`, and `48000 Hz` with `±500 ppm` PI clock-drift trim.
- **Pure-Rust Opus Codec (`diam-audio-codec`):**
  - RFC 6716 / RFC 8251 Fullband `48 kHz` CELT/Hybrid `Encoder` and `Decoder` (`range_coder.rs`, `mdct.rs`, `celt.rs`, `silk_bridge.rs`, `framing.rs`) with PLC support and `ConstantSizePadder` (RFC 6716 Section 3.2.1 zero-padding, CBR, `DTX` disabled in `privacy_strict`).
- **C11 ABI & Java 21+ Binding (`diam-audio-ffi`, `include/diamaudio.h`, `bindings/java/com/diamtek/audio/DiamAudioFFM.java`):**
  - `cdylib` / `staticlib` / `rlib` exports (`ABI_VERSION = 0x00010000`) wrapped in `std::panic::catch_unwind`: `diam_abi_version`, `diam_pipeline_create`, `diam_pipeline_diag_flags`, `diam_pipeline_process_encode`, `diam_pipeline_process_decode`, `diam_pipeline_report_buffer_fill`, `diam_pipeline_reset`, and `diam_pipeline_destroy`.
  - Zero-copy Java 21+ Project Panama `DiamAudioFFM` downcall wrapper (`Linker.Option.critical(true)`) and optional `android-jni` feature with `bindings/kotlin/com/diamtek/audio/DiamAudio.kt` (direct `ByteBuffer` zero-copy ART JNI via raw `JNIEnv` function pointers).
- **OS Audio Backends (`diam-audio-io`):**
  - Feature-gated backends: `io-aaudio` (Android/GrapheneOS `libaaudio.so` via `dlsym` + error/disconnect recovery), `io-wasapi` (Windows `IAudioClient3` / MMCSS + `IMMNotificationClient` / `AUDCLNT_E_DEVICE_INVALIDATED` hot-swap recovery), and `io-pipewire` (Linux PipeWire / ALSA).
- **CLI, Conformance, Fuzzing, Training, & Packaging (`diam-audio-cli`, `fuzz`, `tools`):**
  - `diam-audio` subcommands: `process`, `decode`, `verify-privacy`, `bench`, `inspect`, and `live` (`--loopback` and `--udp-peer` duplex streaming).
  - RFC 6716 conformance test suite (`crates/diam-audio-codec/tests/rfc6716_conformance.rs`), standalone `cargo-fuzz` harness (`fuzz/fuzz_targets/fuzz_decode_packet.rs`), and offline PyTorch INT8 NS weight trainer (`tools/train_ns_weights.py`).
  - Criterion jitter benchmark (`benches/rt_jitter_bench.rs`), Scoop manifest (`scoop/diam-audio.json`), and multi-target CI workflow (`.github/workflows/ci.yml` covering Linux, Windows, `aarch64-linux-android`, and `wasm32-unknown-unknown`).