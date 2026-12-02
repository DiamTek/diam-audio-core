# `diam-audio-core` Architecture Specification

Zero-dependency, memory-safe real-time voice DSP and Constant-Size Opus engine in pure Rust (`v0.1.0`, `LGPL-3.0`). Designed for hostile network and endpoint environments with constant-size wire framing, page-locked volatile-zeroized memory, linear-phase ultrasonic suppression, and zero hot-path allocations, locks, syscalls, or panics.

---

## 1. System Overview & Crate Dependency Graph

```mermaid
flowchart TB
    CODEC["diam-audio-codec (no_std, deny unsafe): Range Coder, MDCT/OLA, CELT, SILK Bridge, LBRR FEC, ConstantSizePadder"]
    WEIGHTS["crates/diam-audio-core/weights/diam_ns_gru_int8.bin (29,972 B)"]
    CORE["diam-audio-core (no_std, isolated unsafe): ArenaPool, SpscRingBuffer, JitterBuffer, SIMD, FTZ, 6-Stage DSP"]
    FFI["diam-audio-ffi (cdylib/staticlib, publish=false): C11 ABI + LIVE_PIPELINE_HANDLES + android-jni"]
    IO["diam-audio-io (feature-gated): AAudio / WASAPI / PipeWire (DeviceID, Exclusive Mode, DMA Scrub)"]
    CLI["diam-audio-cli: process / decode / verify-privacy / bench / inspect / live"]
    HEADER["include/diamaudio.h"]
    JAVA["DiamAudioFFM.java (Java 21+ Panama)"]
    KOTLIN["DiamAudio.kt (Android ART JNI)"]

    WEIGHTS --> CORE
    CODEC --> CORE
    CORE --> FFI
    CORE --> IO
    CORE --> CLI
    CODEC --> CLI
    IO --> CLI
    HEADER -.-> FFI
    FFI -->|"Linker.Option.critical(true)"| JAVA
    FFI -->|"GetDirectBufferAddress (android-jni)"| KOTLIN
```

### Workspace Build & Isolation Invariants

* **Toolchain & Profile (`Cargo.toml` / `rust-toolchain.toml`):** Rust `edition = "2024"`, `resolver = "3"`, `rust-version = "1.102"`, `license = "LGPL-3.0"`. Root `rust-toolchain.toml` selects `channel = "nightly"` with `rustfmt`, `clippy`, `rust-src`, and `miri` without requiring `#![feature(...)]` gates so downstream stable Edition 2024 crates compile cleanly. Windows MSVC builds statically link the CRT (`.cargo/config.toml` `-C target-feature=+crt-static`) so `diamaudio.dll` imports only core Windows OS DLLs (`KERNEL32.dll`, `ntdll.dll`, `bcryptprimitives.dll`, `api-ms-win-core-synch-l1-2-0.dll`) with zero external MSVC/UCRT dependencies. Release profile uses `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`, and `panic = "unwind"`.
* **Zero C/C++ Build Dependencies:** Compiles cleanly with zero C compilers, `build.rs` scripts, CMake, `bindgen`, `pkg-config`, OpenSSL, or `libopus`. Only `libc` and `windows-sys` bindings are used.
* **`#![no_std]` Boundaries:** `diam-audio-core` and `diam-audio-codec` are `#![no_std]` + `extern crate alloc`.
* **`#![deny(unsafe_code)]` Isolation:** Enforced on all crate roots. `unsafe` is confined exclusively to:
  * `crates/diam-audio-core/src/arena.rs`
  * `crates/diam-audio-core/src/simd/{mod,avx2,neon}.rs`
  * `crates/diam-audio-ffi/src/lib.rs`
  * `crates/diam-audio-io/src/{aaudio,wasapi,pipewire}.rs`

---

## 2. Memory, Jitter & Concurrency Architecture

### 2.1 `ArenaPool` (`crates/diam-audio-core/src/arena.rs`)

* **Layout:** Single contiguous `alloc::alloc::alloc_zeroed` allocation of `ARENA_BYTES = 262_144` bytes (`256 KiB`) aligned to `CACHE_LINE_SIZE = 64` bytes, sized below typical Linux/Android `RLIMIT_MEMLOCK` quotas.
* **Page Locking:** `libc::mlock` (Unix/Android) / `VirtualLock` (Windows), bypassed safely under `#[cfg(miri)]`. Lock failures set `STATUS_MLOCK_DEGRADED` (`1 << 1`) without failing pipeline construction.
* **Arena Handles for Safe (`#![deny(unsafe_code)]`) Modules:**
  * `ScratchSlot<'a>` (`alloc_f32_slot`) — zeroizes on drop.
  * `RingStorage` (`alloc_ring_storage`) — backs `SpscRingBuffer` and scrubs read samples immediately via `ptr::write_volatile`.
  * `ArenaF32Slice` (`alloc_f32_region`) — backs each channel's double-buffered `256`-float circular history for the 127-tap FIR ultrasonic brickwall.
  * `ArenaByteSlots` (`alloc_byte_slots`) — backs `JitterBuffer`'s `16` cache-line-aligned packet slots (`JITTER_SLOTS * 1500` bytes). `volatile_zeroize_slot` scrubs each slot immediately upon consumption or eviction via `ptr::write_volatile` + `compiler_fence(Ordering::SeqCst)`.
* **Drop Order Safety:** `DiamPipeline` places `arena: ArenaPool` as its **last** struct field so all arena-backed handles (`ch0`, `ch1`, `jitter`) drop cleanly before `ArenaPool::drop` volatile-zeroizes all `262,144` bytes, unlocks pages, and deallocates.

### 2.2 Wait-Free `SpscRingBuffer` (`crates/diam-audio-core/src/spsc.rs`)

* **Capacity & Splitting:** `SPSC_CAPACITY = 4096` samples (`85.33 ms` @ `48 kHz`), splitting into cache-line-padded `(SpscProducer, SpscConsumer)` (`head`, `cached_tail`, `tail`, `cached_head` aligned to 64 bytes) verified exhaustively under `RUSTFLAGS="--cfg loom"`.

### 2.3 Zero-Allocation Arena `JitterBuffer` (`crates/diam-audio-core/src/jitter.rs`)

* **Storage:** `JITTER_SLOTS = 16` slots of `MAX_PACKET_BYTES = 1500` carved from `ArenaPool` at init.
* **Ordering & Replay Hardening:** Wraparound-safe `u32::wrapping_sub` sequence delta handles `u32::MAX -> 0` rollovers cleanly; out-of-order packets within `[0..16)` insert directly by masked index `(seq & 15)`; duplicates (`meta.seq == seq`), stale packets (`delta < 0`), and far-ahead packets are suppressed with zero overwrites; full-ring wraparound evicts and volatile-zeroizes the oldest slot.
* **Adaptive Play-Out Watermark (`20–80 ms`):** Tracks inter-arrival jitter variance via RFC 3550 EMA (`J += (|D| - J) / 16` in Q4 microseconds) to scale target fill dynamically (`2–8` 10 ms frames or `1–4` 20 ms frames).
* **LBRR FEC -> PLC Decision & Drift Feedback:** `pop_frame_with` inspects slot `N` (decodes and volatile-zeroizes `N`); if `N` is missing, inspects `N + 1` for in-band LBRR FEC without consuming or zeroizing `N + 1`; falls back to PLC only when both `N` and `N + 1` are absent. Current and target fill depths (`48 kHz` samples) feed Stage 5's PI clock-drift controller on every push and pop.

---

## 3. SIMD Dispatch & Hardware FTZ/DAZ (`crates/diam-audio-core/src/simd/`, `dsp/ftz.rs`)

* **`SimdIsa`:** Runtime CPUID + OS `xgetbv` XMM/YMM verification selects `Avx2` (`AVX2 + FMA`, `STATUS_SIMD_AVX2`) on `x86_64`, `Neon` (`STATUS_SIMD_NEON`) on `aarch64`, and portable `Scalar` fallback otherwise.
* **Vectorized Kernels (`max_delta < 1e-5` vs scalar across unaligned pointers):**
  `dot_product`, `fir_convolve_64`, `sum_sq`, `max_abs`, `scale`, `add_into`, `sub_slices`, `mul_into`, `mul_add`, `complex_mac`, `complex_conj_mac_scale`, `complex_mag_sq_acc`, and `matvec_i8_f32`.
* **`FtzGuard`:** Sets `MXCSR` `0x8040` (`FTZ | DAZ`) on `x86_64` and `FPCR` bit `24` (`FZ`) on `aarch64`, restoring prior control state on `Drop`.

---

## 4. 6-Stage Real-Time DSP & Codec Pipeline

DSP executes internally at `48,000 Hz` in `10 ms` (`480`-sample) quanta (`20 ms` frames process two sequential 480-sample subframes). Stage 5 polyphase resamplers convert external rates (`8 / 16 / 24 / 32 / 44.1 / 48 kHz`) and trim clock drift before Stage 1 and after Stage 6.

### Stage 1: Anti-Fingerprinting Linear-Phase FIR, Broadcast Vocal EQ & TPDF Dither (`dsp/biquad.rs`, `dsp/dither.rs`)

* **Sub-Audible 20 Hz HPF:** 2nd-order `f64` DF2T Butterworth HPF (`fc = 20.0 Hz`, `Q = 1/sqrt(2)`, `> 12 dB` attenuation at `10 Hz`).
* **Linear-Phase 127-Tap Kaiser Ultrasonic Brickwall (`privacy_strict = true`):** Symmetric 127-tap Kaiser FIR (`beta = 7.2`, `fc = 20.5 kHz`, zero-padded to 128 taps) executed via two `simd::fir_convolve_64` calls over a 256-sample double-buffered `ArenaF32Slice` circular history. Eliminates Elliptic IIR group-delay phase ringing near 19.5–20 kHz while delivering `< 0.05 dB` passband ripple (`100 Hz..19.5 kHz`), exact `63.0`-sample constant FIR group delay, `> 65.0 dB` attenuation at `>= 21.5 kHz`, and `< 0.005%` 1 kHz THD+N. (`privacy_strict = false` uses the 8th-order Butterworth LPF).
* **5-Band Broadcast Vocal EQ (`VocalEqChain`, active unless `PipelineConfig::bypass_vocal_eq == true`):**
  1. `80 Hz` 2nd-order Butterworth HPF (`Q = 0.707`, desk rumble / plosive removal)
  2. `+2.5 dB` low-shelf at `140 Hz` (`Q = 0.707`, vocal body)
  3. `-3.5 dB` peaking cut at `320 Hz` (`Q = 1.4`, small-room boxiness reduction)
  4. `+3.0 dB` presence peak at `4.5 kHz` (`Q = 1.2`, consonant intelligibility)
  5. `+2.0 dB` high-shelf at `10 kHz` (`Q = 0.707`, studio air)
* **TPDF Micro-Dither:** `-126.0 dBFS` `Xoshiro256**` TPDF dither applied when `privacy_strict == true`.

### Stage 2: PBFDAF AEC & Double-Talk Detector (`dsp/aec.rs`)

* `16` partitions (`160 ms` tail), `1024`-pt real FFT overlap-save NLMS (`MU_BASE = 0.45`), vectorized via `simd::complex_mac`, `simd::complex_mag_sq_acc`, `simd::sub_slices`, and `simd::complex_conj_mac_scale`. Coherence DTD (`gamma^2 < 0.55`, near-end `> -48 dBFS`) freezes adaptation within 10 ms; Wiener RES (`RES_BETA = 1.2`, `RES_MIN_GAIN = 0.05`) suppresses residual tail echo.

### Stage 3: Hybrid Spectral MMSE-LSA + Quantized INT8 Neural NS (`dsp/ns.rs`)

* `960`-sample sqrt-Hann STFT (`FFT_SIZE = 1024`, `32` Bark/ERB bands `20 Hz..20 kHz`), minimum-statistics (`30` frames / `300 ms`) noise tracker with valley tonal rejection, Ephraim-Malah MMSE-LSA spectral gain estimator (`exp_int_e1`, soft SPP weighting, `alpha_dd_bin = 0.94`), and INT8 `GRU(64 -> 64) -> Linear(64 -> 32)` neural mask (`weights/diam_ns_gru_int8.bin`, `29,972` bytes). Suppresses steady PC fan, HVAC, and mic hiss by `>= 15 dB` and 5 dB pink noise by `> 14 dB` out-of-the-box without musical noise or speech clipping.

### Stage 4: Broadcast Dynamics, Tightened VAD-AGC & Lookahead Limiter (`dsp/agc.rs`)

* **Split-Band De-Esser (`DeEsser`):** `7.2 kHz` (`Q = 3.2`) `f64` DF2T bandpass sidechain, `1.5 ms` attack, `25 ms` release, `-18.0 dBFS` threshold, up to `-4.5 dB` sibilance attenuation (bypassed when `bypass_vocal_eq == true`).
* **3.5:1 Soft-Knee Vocal Compressor (`VocalCompressor`):** `-18.0 dBFS` threshold, `6.0 dB` knee width, `10 ms` attack, `60 ms` release, `+1.0 dB` makeup gain (bypassed when `bypass_vocal_eq == true`).
* **Tightened VAD-AGC (`VoiceAgc`):** Tracks `-18.0 dBFS` target RMS bounded within `[-12.0 dB, +6.0 dB]` (`AGC_MAX_GAIN = 1.9952623`), gated by `mean(band_gains) > 0.35` and `frame_rms > -42.0 dBFS` (`0.007943282`) with a `150 ms` (`7200`-sample) hangover timer before smooth release toward unity so room noise is never pumped during silent pauses.
* **Lookahead Brickwall Limiter (`LookaheadLimiter`):** `96`-sample (`2.0 ms`) delay line clamping peaks strictly `<= -1.0 dBFS` (`0.89125`).

### Stage 5: SIMD Polyphase Resampler (`dsp/resampler.rs`)

* `256` phases x `64` taps (`KAISER_BETA = 8.5`), `FtzGuard` guarded, `±500 ppm` PI clock-drift controller (`DRIFT_KP = 1.5e-7`, `DRIFT_KI = 2.0e-10`).

### Stage 6: Pure-Rust Opus Codec, LBRR FEC & Bit-Budget Validation (`crates/diam-audio-codec/`)

* **Container Bit-Budget Enforcement:** `PipelineConfig::validate()` and `OpusConfig::validate()` enforce `fixed_packet_bytes >= (bitrate_bps * frame_ms / 8_000) + 4` whenever `fixed_packet_bytes > 0` (`10 ms @ 48 kbps -> >= 64 B`, `20 ms @ 48 kbps -> >= 124 B`, `20 ms @ 96 kbps -> >= 244 B`).
* **20 ms MDCT/OLA Parity & Transients:** Orthonormal MDCT/IMDCT (`sqrt(2 / N)`) with `240`-sample Vorbis transition overlap and short-block switching (`M = 2` for 10 ms, `M = 4` for 20 ms), perceptual PVQ masking cutoff, and `4 + 4` `k=8` vector splitting.
* **RFC 6716 Section 2.1.5 In-Band LBRR FEC:** `Encoder` reserves bit budget inside the fixed packet container when `fec = true` to embed frame `N-1`'s compact replica inside frame `N` while maintaining `stddev(packet_len) == 0.0`. `Decoder::decode_fec` / `decode_fec_planar` extracts frame `N-1` when `N-1` is dropped cleanly before `N` is decoded. All decoded outputs are sanitized and clamped to `[-1.0, 1.0]`.

---

## 5. C11 FFI, Panama FFM, Android JNI & OS Backends

* **C11 Exports (`include/diamaudio.h`, `crates/diam-audio-ffi/src/lib.rs`, `DIAM_AUDIO_ABI_VERSION = 0x00010000`):**
  `diam_abi_version`, `diam_pipeline_create`, `diam_pipeline_diag_flags`, `diam_pipeline_process_encode`, `diam_pipeline_process_decode`, `diam_pipeline_report_buffer_fill`, `diam_pipeline_push_jitter_packet`, `diam_pipeline_pop_jitter_frame`, `diam_pipeline_set_audio_route_device_ids`, `diam_pipeline_get_audio_route_device_ids`, `diam_pipeline_reset`, `diam_pipeline_destroy`.
* **Pointer & Lifecycle Hardening:** All exports wrap execution in `std::panic::catch_unwind`, validate pointer alignment, nullability, bounds, and pairwise non-overlap before mutating out-pointers, and track live handles in `LIVE_PIPELINE_HANDLES` to render double-destroy and multi-threaded destroy races harmless.
* **OS Backends (`crates/diam-audio-io/src/`):** `AudioStreamConfig` supports `capture_device_id`, `render_device_id`, and `exclusive_mode` (`AUDCLNT_SHAREMODE_EXCLUSIVE` on WASAPI, `AAUDIO_SHARING_MODE_EXCLUSIVE` + `AAudioStreamBuilder_setDeviceId` on AAudio, `"node.exclusive"` on PipeWire). All OS capture paths volatile-zeroize raw DMA/mmap slices before returning buffers to the audio server.

---

## 6. Verification Gates

| Gate | Command |
| --- | --- |
| Workspace & FFI Tests | `cargo test --workspace --release` / `cargo test -p diam-audio-ffi --features android-jni --release` / `cargo test -p diam-audio-io --all-features --release` |
| DSP Frequency, FIR & Dynamics | `cargo test -p diam-audio-core --release --test dsp_frequency_and_snr` |
| AEC ERLE & NS >= 15 dB | `cargo test -p diam-audio-core --release --test aec_and_ns_metrics` |
| Zero-Alloc & Privacy Invariants | `cargo test -p diam-audio-core --release --test zero_alloc_and_privacy_invariants` |
| Adversarial Security Pentest | `cargo test --workspace --test security_pentest --release` & `--features android-jni` |
| Loom SPSC Concurrency | `RUSTFLAGS="--cfg loom" cargo test -p diam-audio-core --release loom_spsc_concurrency` |
| RT Latency Budget | `cargo run --release -p diam-audio-cli -- bench --sample-rate 48000 --frame-ms 10 --iterations 50000` (`P99.99 = 0.1646 ms < 2.0 ms`) |
| Cargo Packaging Isolation | `cargo package --workspace --no-verify --allow-dirty` (`all .crate < 120 KiB`) |