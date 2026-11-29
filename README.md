# diam-audio-core

> **Demand Precision, Deliver Excellence**

Pure-Rust, `#![no_std]` + `alloc` real-time voice DSP and privacy engine with a pure-Rust Opus Fullband codec, C11 ABI, Java 21+ Project Panama FFM binding, optional OS audio backends, and standalone verification CLI. Licensed under **LGPL-3.0**.

## Core Invariants

- **Zero C/C++ Build Dependencies:** Compiles with `cargo build --release` without C compilers, CMake, `bindgen`, `pkg-config`, OpenSSL, or `libopus`. Only `libc` and `windows-sys` bindings are used for page locking (`mlock` / `VirtualLock`) and OS audio drivers (`AAudio`, `WASAPI`, `PipeWire`).
- **Strict `unsafe` Isolation:** `#![deny(unsafe_code)]` across workspace crates; `unsafe` is confined to `crates/diam-audio-core/src/simd/`, `crates/diam-audio-core/src/arena.rs`, `crates/diam-audio-ffi/src/lib.rs`, and `crates/diam-audio-io/src/`.
- **Zero Real-Time Allocations, Locks, Syscalls, or Panics:** After `DiamPipeline::new()` returns, `process_encode` and `process_decode` perform zero heap allocations, zero mutex/rwlock operations, zero syscalls, and zero panics (all `extern "C"` entrypoints are wrapped in `std::panic::catch_unwind`).
- **Constant-Size RFC 6716 Wire Packets:** When `privacy_strict` is enabled, VBR and DTX are disabled and every Opus frame is padded per RFC 6716 Section 3.2.1 (`ConstantSizePadder`) to an exact `fixed_packet_bytes` length (e.g., `80` bytes for `10 ms`, `120` bytes for `20 ms`).
- **Immediate Volatile Zeroization:** Input PCM buffers, ring-buffer slots, intermediate scratchpads, and the `256 KiB` (`262,144`-byte) page-locked `ArenaPool` are scrubbed with `zeroize` (`core::ptr::write_volatile`) on frame completion and teardown.
- **Anti-Fingerprinting Filtering & Micro-Dither:** Sub-20 Hz Butterworth high-pass filtering and >20 kHz brickwall low-pass filtering (8th-order Elliptic/Cauer in `privacy_strict` mode) strip rumble and ultrasonic beacons, paired with `Xoshiro256**` TPDF micro-dither at `-126 dBFS`.
- **100% Offline Execution:** Zero network sockets, zero telemetry, and statically embedded quantized INT8 neural noise-suppression weights (`weights/diam_ns_gru_int8.bin`).

## Workspace Layout

| Path | Role |
| --- | --- |
| `crates/diam-audio-core/` | `#![no_std]` + `alloc` DSP graph (`ArenaPool`, `SpscRingBuffer`, `FtzGuard`, SIMD `AVX2`/`NEON`/`Scalar`, biquads, TPDF dither, PBFDAF AEC, Bark+INT8 GRU NS, VAD-gated AGC/limiter, Kaiser polyphase resampler) |
| `crates/diam-audio-codec/` | `#![no_std]` + `alloc` pure-Rust RFC 6716 / RFC 8251 Opus Fullband (48 kHz CELT/Hybrid) encoder, decoder, range coder, MDCT, and `ConstantSizePadder` |
| `crates/diam-audio-ffi/` | C11 ABI library (`diamaudio`: `cdylib`, `staticlib`, `rlib`) with `catch_unwind` boundary and optional `android-jni`/`io-aaudio` features |
| `crates/diam-audio-io/` | Optional low-latency OS audio backends (`io-aaudio`, `io-wasapi`, `io-pipewire`) with hot-swap device recovery |
| `crates/diam-audio-cli/` | Standalone `diam-audio` binary (`process`, `decode`, `verify-privacy`, `bench`, `inspect`, `live`) |
| `include/diamaudio.h` | Complete C11 ABI header (`DIAM_AUDIO_ABI_VERSION = 0x00010000u`) |
| `bindings/java/com/diamtek/audio/DiamAudioFFM.java` | Zero-copy Java 21+ Project Panama FFM binding using `Linker.Option.critical(true)` |
| `bindings/kotlin/com/diamtek/audio/DiamAudio.kt` | Zero-copy Android ART / GrapheneOS Kotlin JNI binding using direct `ByteBuffer`s (`android-jni`) |
| `weights/diam_ns_gru_int8.bin` | Statically embedded INT8 GRU weights for Stage 3 noise suppression |
| `tools/train_ns_weights.py` | Offline PyTorch/NumPy trainer & `DIAMNS01` INT8 weight exporter |
| `fuzz/` | Standalone `cargo-fuzz` harness (`fuzz_decode_packet`) targeting `process_decode` & C11 FFI |
| `benches/rt_jitter_bench.rs` | Criterion real-time frame latency and jitter benchmark |
| `scoop/diam-audio.json` | Scoop package manifest for `DiamTek/scoop-bucket` |
| `docs/` | Detailed [architecture](docs/ARCHITECTURE.md), [contributing guide](docs/CONTRIBUTING.md), [security model](docs/SECURITY.md), and [changelog](docs/CHANGELOG.md) |
| `.github/workflows/ci.yml` | Automated Ubuntu, Windows, `aarch64-linux-android`, and `wasm32-unknown-unknown` CI |

Additional documentation: [ARCHITECTURE.md](docs/ARCHITECTURE.md) | [CONTRIBUTING.md](docs/CONTRIBUTING.md) | [SECURITY.md](docs/SECURITY.md) | [CHANGELOG.md](docs/CHANGELOG.md)

## Signal Flow

```mermaid
flowchart LR
    PCM["near_end_pcm"] --> RES["Resampler (48 kHz + Drift Trim)"]
    FAR["far_end_ref"] --> RES
    RES --> FILT["Brickwall HPF/LPF + TPDF Dither"]
    FILT --> AEC["PBFDAF AEC + DTD"]
    AEC --> NS["Bark + INT8 GRU NS"]
    NS --> AGC["VAD-AGC + Lookahead Limiter"]
    AGC --> OPUS["Opus CELT/Hybrid + Constant-Size Padder"]
    OPUS --> OUT["Fixed-Size Packet"]
    OPUS --> SCRUB["volatile zeroize(PCM)"]
```

## Quickstart

### Toolchain

- Rust `1.102` or newer (`edition = "2024"` in workspace `Cargo.toml`)

### Build & Test

```bash
cargo build --release --workspace
cargo test --workspace --release
cargo test -p diam-audio-ffi --features android-jni --release
cargo test -p diam-audio-io --all-features --release
RUSTFLAGS="--cfg loom" cargo test -p diam-audio-core --release loom_spsc_concurrency
```

### CLI Usage (`diam-audio`)

```bash
# Process WAV through DSP graph + constant-size Opus container (.dopus)
diam-audio process --input mic.wav --ref speaker.wav --out stream.dopus \
  --frame-ms 10 --bitrate 48000 --pad-bytes 80 --privacy-strict

# Decode .dopus container back to 32-bit float WAV (with simulated packet-loss PLC)
diam-audio decode --input stream.dopus --out recovered.wav --simulate-loss-pct 5.0

# Verify packet-length constancy (stddev == 0) and ultrasonic suppression (< -65 dB above 20.5 kHz)
diam-audio verify-privacy --input stream.dopus --expected-packet-bytes 80

# Run real-time single-frame latency & jitter benchmark (< 2.0 ms P99.99 budget)
diam-audio bench --sample-rate 48000 --frame-ms 10 --iterations 50000

# Inspect ABI version, active SIMD ISA, arena mlock status, and privacy_strict support
diam-audio inspect

# Run live hardware full-duplex loopback or UDP peer streaming (with AEC + hot-swap recovery)
diam-audio live --loopback --sample-rate 48000 --frame-ms 10 --pad-bytes 80
diam-audio live --udp-peer 192.168.1.20:5005 --bind 0.0.0.0:5004 --pad-bytes 80
```

### Rust API

```rust
use diam_audio_core::{DiamPipeline, PipelineConfig};

fn run_frame() -> Result<(), diam_audio_core::Error> {
    let config = PipelineConfig {
        input_sample_rate: 48_000,
        channels: 1,
        frame_ms: 10,
        bitrate_bps: 48_000,
        fixed_packet_bytes: 80,
        privacy_strict: true,
    };
    let mut pipeline = DiamPipeline::new(config)?;
    let mut near_pcm = [0.0_f32; 480];
    let mut out_packet = [0_u8; 80];
    let written = pipeline.process_encode(&mut near_pcm, None, &mut out_packet)?;

    let mut decoded_pcm = [0.0_f32; 480];
    let _samples = pipeline.process_decode(Some(&mut out_packet[..written]), true, &mut decoded_pcm)?;
    Ok(())
}
```

### Java 21+ Project Panama FFM

```java
import com.diamtek.audio.DiamAudioFFM;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;

try (var ffm = new DiamAudioFFM(Path.of("diamaudio.dll"), 48_000, 1, 10, 48_000, 80, true);
     var arena = Arena.ofConfined()) {
    MemorySegment nearPcm = arena.allocate(ValueLayout.JAVA_FLOAT, 480);
    MemorySegment packet = arena.allocate(80);
    long written = ffm.encodeFrame(nearPcm, MemorySegment.NULL, 480, packet);

    MemorySegment decodedPcm = arena.allocate(ValueLayout.JAVA_FLOAT, 480);
    long samples = ffm.decodeFrame(packet, true, decodedPcm);
}
```

### Android / GrapheneOS Kotlin JNI (`android-jni`)

```kotlin
import com.diamtek.audio.DiamAudio

DiamAudio(sampleRate = 48_000, channels = 1, frameMs = 10, bitrateBps = 48_000, fixedPacketBytes = 80).use { audio ->
    val nearPcm = DiamAudio.allocateDirectPcmBuffer(480)
    val packet = DiamAudio.allocateDirectPacketBuffer(80)
    val written = audio.encodeFrame(nearPcm, null, 480, packet)

    val decodedPcm = DiamAudio.allocateDirectPcmBuffer(480)
    val samples = audio.decodeFrame(packet, written, true, decodedPcm)
}
```

### Scoop Packaging

Windows release packaging metadata for `diam-audio.exe` (`v0.1.0`) is defined in `scoop/diam-audio.json` for `DiamTek/scoop-bucket` (with `diam-audio` registered as the Scoop `bin` entry).

## Approved Dependencies

All external crates are pinned in the root `Cargo.toml` allowlist:

| Crate | Version | Scope & Purpose |
| --- | --- | --- |
| `zeroize` | `1.9.2` | Volatile memory scrubbing (`default-features = false`) |
| `libm` | `0.2.16` | `#![no_std]` math primitives (`default-features = false`) |
| `rustfft` | `6.4.1` | Core/codec complex FFT (`default-features = false`) |
| `realfft` | `3.5.1` | Real-valued FFT for AEC/NS (`default-features = false`) |
| `bytemuck` | `1.25.2` | Zero-copy POD casting in verification tests (`default-features = false`, `derive`) |
| `thiserror` | `2.0.21` | Error derive macros (`diam-audio-io`, `diam-audio-cli`) |
| `libc` | `0.2.191` | Unix/Android `mlock`, `munlock`, `dlsym`, audio syscalls |
| `windows-sys` | `0.61.2` | Windows `VirtualLock`/`VirtualUnlock` and WASAPI COM |
| `clap` | `4.6.10` | CLI argument parser (`derive`) |
| `hound` | `3.5.1` | WAV I/O in CLI and integration tests |
| `criterion` | `0.8.2` | Real-time jitter benchmarking (`benches/rt_jitter_bench.rs`) |
| `loom` | `0.7.3` | Exhaustive SPSC concurrency verification (`--cfg loom`) |
| `libfuzzer-sys` | `0.4.13` | Standalone `fuzz/` packet-decoder harness (`fuzz/Cargo.toml`, outside workspace) |