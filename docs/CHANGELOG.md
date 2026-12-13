# Changelog

All notable changes to `diam-audio-core` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.3] - 2026-12-13

### Changed
- Pinned `actions/checkout` to `v7.0.1` (`3d3c42e5aac5ba805825da76410c181273ba90b1`) across `.github/workflows/ci.yml` and `.github/workflows/release.yml`.
- Updated `.github/workflows/release.yml` default and fallback version to `0.1.2`.

## [0.1.2] - 2026-12-13

### Fixed
- `diam-audio-codec`: Prevent integer underflow panic in `decode_planar_parts` when `silk_budget == 0` on malformed hybrid packets.
- `diam-audio-cli`: Align internal workspace dependency versions (`diam-audio-core`, `diam-audio-codec`, `diam-audio-io`) with the workspace release version (`0.1.2`).

### Changed
- Added `documentation = "https://docs.rs/<crate-name>"` metadata to `diam-audio-core`, `diam-audio-codec`, `diam-audio-io`, and `diam-audio-cli`.

## [0.1.1] - 2026-12-07

### Changed
- Updated `windows-sys` dependency to `0.101.0` and bumped workspace crate versions (`diam-audio-codec`, `diam-audio-core`, `diam-audio-io`, `diam-audio-cli`) to `0.1.1`.
- Added `.github/workflows/release.yml` for automated GitHub Releases with SLSA build provenance attestations (`actions/attest-build-provenance@v2`).

## [0.1.0] - 2026-12-07

### Added

- **Toolchain & Packaging Readiness:**
  - Root `rust-toolchain.toml` (`nightly`, `rustfmt`, `clippy`, `rust-src`, `miri`) alongside Rust `edition = "2024"`, `resolver = "3"`, `LGPL-3.0`, and stable Edition 2024 compatibility (`unsafe extern "C"`, `#[unsafe(no_mangle)]`).
  - Crates.io isolation metadata, per-crate `README.md` / `LICENSE`, relocated `crates/diam-audio-core/weights/diam_ns_gru_int8.bin` and `crates/diam-audio-core/benches/rt_jitter_bench.rs`, and `publish = false` on `diam-audio-ffi`.
  - `.cargo/config.toml` static Windows CRT linking (`+crt-static`) with `scripts/package_release.ps1` release bundler (`< 3.5 MB` check, PE import audit, zip + SHA256, Scoop manifest sync) and multi-OS CI matrix (`.github/workflows/ci.yml` covering Linux x86_64 Nightly+Stable, Windows MSVC, macOS Apple Silicon NEON, Android ARM64/ARMv7 ELF audit, Wasm32/Cortex-M7 `no_std`, and Miri/ASan).
- **DSP, SIMD & Vocal Conditioning (`diam-audio-core`):**
  - Replaced the 8th-order Elliptic IIR LPF with a 127-tap linear-phase symmetric Kaiser ultrasonic brickwall FIR (`< 0.05 dB` ripple `<= 19.5 kHz`, flat `63.0`-sample FIR group delay, `> 65 dB` stopband attenuation at `>= 21.5 kHz`), backed by `ArenaPool` via `ArenaF32Slice` and `simd::fir_convolve_64`.
  - Integrated 5-band broadcast `f64` DF2T vocal EQ (80 Hz HPF, +2.5 dB @ 140 Hz, -3.5 dB @ 320 Hz, +3.0 dB @ 4.5 kHz, +2.0 dB @ 10 kHz), split-band 7.2 kHz (`Q = 3.2`, `-18 dBFS`, `-4.5 dB` max) de-esser, and 3.5:1 soft-knee vocal compressor (`-18 dBFS`, `+1.0 dB` makeup) with `PipelineConfig::bypass_vocal_eq` toggle.
  - Tightened `VoiceAgc` (`AGC_MAX_GAIN = +6.0 dB`, `VAD_RMS_THRESHOLD = -42.0 dBFS`, `150 ms` hangover timer) and strengthened Stage 3 (`ns.rs`) with Ephraim-Malah MMSE-LSA + soft SPP, `8 ms`/`45 ms` Bark-band smoothing, `> 5 kHz` fricative/air bypass, and `>= 15 dB` suppression of PC fan, HVAC, and mic hiss on default weights.
  - Vectorized `sub_slices` and `complex_mag_sq_acc` across Scalar, AVX2+FMA, and NEON (`max_delta < 1e-5`).
- **Opus Codec, Bit-Budget Validation & LBRR FEC (`diam-audio-codec`):**
  - Enforced `fixed_packet_bytes >= (bitrate_bps * frame_ms / 8_000) + 4` in `PipelineConfig::validate()` and `OpusConfig::validate()`.
  - Fixed 20 ms MDCT/OLA normalization (`sqrt(2 / N)`), short-block transient switching, PVQ bit-pool scaling (`k = 8` splitting + surplus redistribution), and strict `[-1.0, 1.0]` output clamping.
  - Implemented RFC 6716 Section 2.1.5 in-band LBRR FEC encoding and `Decoder::decode_fec` / `decode_fec_planar` / `packet_has_fec`.
- **Arena QUIC Jitter Buffer & OS Audio Hardening (`diam-audio-core`, `diam-audio-io`, `diam-audio-ffi`, `diam-audio-cli`):**
  - Added 16-slot arena-backed `JitterBuffer` (`crates/diam-audio-core/src/jitter.rs`) with `u32` wraparound handling, duplicate suppression, adaptive `20–80 ms` playout watermarks, automatic LBRR FEC -> PLC recovery, Stage 5 clock-drift feedback, and immediate volatile zeroization.
  - Exposed `diam_pipeline_push_jitter_packet`, `diam_pipeline_pop_jitter_frame`, `diam_pipeline_set_audio_route_device_ids`, and `diam_pipeline_get_audio_route_device_ids` across C11 (`diamaudio.h`), FFI, `android-jni`, `DiamAudioFFM.java`, and `DiamAudio.kt`.
  - Added Android AAudio `capture_device_id` / `render_device_id` routing (`AAudioStreamBuilder_setDeviceId`) and exclusive-mode hardware streams (`AUDCLNT_SHAREMODE_EXCLUSIVE` / `AAUDIO_SHARING_MODE_EXCLUSIVE`), plus comprehensive DMA capture byte scrubbing across WASAPI, AAudio, PipeWire, and ALSA mmap.
  - Added zero-alloc WASAPI shared-mode `GetMixFormat` channel downmix/upmix (`2ch <-> 1ch`) and 4-point cubic Hermite sample-rate bridging (`16/44.1/96 kHz <-> 48 kHz`).
  - Added `diam-audio live --record-out <path.wav>` and bypassed loopback AEC self-cancellation.
- **Security & Documentation:**
  - Added FFI live-handle double-destroy / concurrent destroy-race protection and `crates/diam-audio-ffi/tests/security_pentest.rs`.
  - Added `docs/INTEGRATION.md`, crate-level `README.md` files, and updated `docs/ARCHITECTURE.md`, `docs/SECURITY.md`, `docs/CONTRIBUTING.md`, and `docs/TRAINING.md`.