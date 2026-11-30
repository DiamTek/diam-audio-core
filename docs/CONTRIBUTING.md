# Contributing to `diam-audio-core`

All contributions must preserve the real-time determinism, `unsafe` isolation, zero-C-dependency, and privacy invariants defined in `AGENTS.md` and `ARCHITECTURE.md`.

## Toolchain & Build Requirements

- **Toolchain & Build Requirements:** `rust-toolchain.toml` (`nightly`, with `rustfmt`, `clippy`, `rust-src`, `miri`), `rust-version = "1.102"`, `edition = "2024"`, `resolver = "3"`. Keep all crate code free of `#![feature(...)]` gates so downstream stable Edition 2024 builds work cleanly.
- **Zero C/C++ Compilers:** The entire workspace must compile cleanly via `cargo build --release --workspace` without C/C++ compilers, CMake, `bindgen`, `pkg-config`, OpenSSL, `libopus`, or `build.rs` C compilation. On Windows MSVC, `.cargo/config.toml` applies `+crt-static` for zero external MSVC/UCRT DLL imports.
- **Panic Strategy:** `[profile.release]` requires `panic = "unwind"` so `diam-audio-ffi` can enforce `std::panic::catch_unwind` across C11 ABI boundaries.

## Non-Negotiable Repository Rules

### 1. Strict External Crate Allowlist

Only the 12 workspace dependencies declared in `Cargo.toml` (plus `libfuzzer-sys` in the standalone `fuzz/` crate) are permitted:

| Scope | Approved Crates |
| --- | --- |
| Core, Codec & Core Tests (`#![no_std]` core) | `zeroize` (`1.9.2`), `libm` (`0.2.16`), `rustfft` (`6.4.1`), `realfft` (`3.5.1`), `bytemuck` (`1.25.2`) |
| OS / Syscall Bindings (`diam-audio-core`, `diam-audio-io`) | `libc` (`0.2.191`), `windows-sys` (`0.61.2`) |
| Error Handling (`diam-audio-io`, `diam-audio-cli`) | `thiserror` (`2.0.21`) |
| CLI, Tests, Benchmarks & Fuzz | `clap` (`4.6.10`), `hound` (`3.5.1`), `criterion` (`0.8.2`), `loom` (`0.7.3`), `libfuzzer-sys` (`0.4.13`, `fuzz/` only) |

Do not add any unapproved crate or `build.rs` native build script. Implement needed utilities in pure Rust inside the workspace.

### 2. Strict `unsafe` Isolation

Crate roots enforce `#![deny(unsafe_code)]` (`crates/diam-audio-core/src/lib.rs`, `crates/diam-audio-codec/src/lib.rs`, `crates/diam-audio-ffi/src/lib.rs`, `crates/diam-audio-io/src/lib.rs`, `crates/diam-audio-cli/src/main.rs`). `unsafe` is permitted **only** inside:

- `crates/diam-audio-core/src/simd/` (architecture intrinsics: `avx2.rs`, `neon.rs`, CPUID dispatch in `mod.rs`)
- `crates/diam-audio-core/src/arena.rs` (`mlock`/`VirtualLock`, `alloc_zeroed`/`dealloc`, `core::ptr::write_volatile`, ring storage primitives)
- `crates/diam-audio-ffi/src/lib.rs` (`extern "C"` ABI boundary with per-function `#[allow(unsafe_code)]` and `// SAFETY:` comments)
- `crates/diam-audio-io/src/` (`aaudio.rs`, `wasapi.rs`, `pipewire.rs` OS audio driver bindings and callbacks)

### 3. Real-Time Path Determinism

After `DiamPipeline::new()` returns, the real-time audio paths (`DiamPipeline::process_encode`, `DiamPipeline::process_decode`, `DiamPipeline::report_buffer_fill`, `DiamPipeline::reset`, and OS audio callbacks in `diam-audio-io`) must execute with:

- **Zero heap allocations** (`alloc`, `realloc`, `Box::new`, `Vec::push`, `format!`)
- **Zero locks** (`Mutex`, `RwLock`, blocking atomics)
- **Zero syscalls** and **zero I/O**
- **Zero panics**

### 4. Text File Formatting

- Every text file in the repository must **NOT** end with a trailing newline (no empty line / `\n` / `\r\n` at EOF).
- Never use emojis anywhere in code, comments, CLI output, or documentation.
- Keep documentation concise, dense, and technical.

## Workspace Crate Responsibilities

| Crate / Artifact | Responsibility |
| --- | --- |
| `crates/diam-audio-core` | `#![no_std]` + `alloc` DSP graph (`ArenaPool`, `SpscRingBuffer`, `FtzGuard`, `AVX2`/`NEON`/`Scalar` SIMD, biquad anti-fingerprinting filters, `TpdfDither`, PBFDAF AEC, Bark + INT8 GRU noise suppressor, VAD-gated AGC/limiter, 64-tap Kaiser polyphase resampler) |
| `crates/diam-audio-codec` | `#![no_std]` + `alloc` pure-Rust RFC 6716 / RFC 8251 Opus Fullband (`48 kHz` CELT/Hybrid) encoder, decoder, range coder, MDCT, and `ConstantSizePadder` |
| `crates/diam-audio-ffi` | C11 ABI library (`diamaudio`: `cdylib`, `staticlib`, `rlib`) exporting `diam_*` functions wrapped in `std::panic::catch_unwind` |
| `crates/diam-audio-io` | Optional OS low-latency audio drivers behind `io-aaudio`, `io-wasapi`, and `io-pipewire` Cargo features |
| `crates/diam-audio-cli` | Standalone `diam-audio` binary (`process`, `decode`, `verify-privacy`, `bench`, `inspect`) |
| `include/diamaudio.h` | Canonical C11 ABI header (`DIAM_AUDIO_ABI_VERSION = 0x00010000u`) |
| `bindings/java/com/diamtek/audio/DiamAudioFFM.java` | Zero-copy Java 21+ Project Panama FFM downcall binding using `Linker.Option.critical(true)` |
| `bindings/kotlin/com/diamtek/audio/DiamAudio.kt` | Zero-copy Android ART / GrapheneOS Kotlin JNI binding using direct `ByteBuffer`s (`android-jni`) |

## Testing & Verification Gates

Every verification gate in `ARCHITECTURE.md` must exit with status `0`. Run the full verification suite before submitting a pull request:

```bash
# 1. Lint all workspace targets and optional OS I/O features
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p diam-audio-io --all-features --all-targets -- -D warnings

# 2. Workspace unit & integration tests (release mode)
cargo test --workspace --release

# 3. ArenaPool, SpscRingBuffer, and FtzGuard unit tests
cargo test -p diam-audio-core --lib arena spsc ftz

# 4. Biquad filterbank, TPDF dither, resampler, AGC/limiter, and SIMD delta
cargo test -p diam-audio-core --release --test dsp_frequency_and_snr

# 5. PBFDAF AEC (ERLE/double-talk) and Bark + INT8 GRU NS metrics
cargo test -p diam-audio-core --release --test aec_and_ns_metrics

# 6. 100k-frame CountingAlloc zero-alloc proof & privacy invariants
cargo test -p diam-audio-core --release --test zero_alloc_and_privacy_invariants

# 7. Exhaustive Loom SPSC concurrency verification
RUSTFLAGS="--cfg loom" cargo test -p diam-audio-core --release loom_spsc_concurrency

# 8. Optional OS audio driver backends & Android JNI feature
cargo test -p diam-audio-ffi --features android-jni --release
cargo test -p diam-audio-io --all-features --release

# 9. Security pentest, Cargo isolation, real-time jitter benchmark (< 2.0 ms P99.99) & Criterion compile check
cargo test --workspace --test security_pentest --release
cargo test -p diam-audio-ffi --features android-jni --test security_pentest --release
cargo package --workspace --no-verify --allow-dirty
cargo run --release -p diam-audio-cli -- bench --sample-rate 48000 --frame-ms 10 --iterations 50000
cargo bench -p diam-audio-core --no-run

# 10. RFC 6716 conformance, fuzz target compile, offline trainer check & multi-target CI
cargo test -p diam-audio-codec --test rfc6716_conformance --release --locked
cargo check --manifest-path fuzz/Cargo.toml --all-targets
python tools/train_ns_weights.py --verify-format crates/diam-audio-core/weights/diam_ns_gru_int8.bin
cargo build --release --workspace
cargo check -p diam-audio-ffi --features "android-jni,io-aaudio" --target aarch64-linux-android
cargo check -p diam-audio-core -p diam-audio-codec --no-default-features --target wasm32-unknown-unknown
cargo check -p diam-audio-core -p diam-audio-codec --no-default-features --target thumbv7em-none-eabihf
cargo check -p diam-audio-io --all-features --target x86_64-unknown-linux-gnu
```

## Pull Request Checklist

- [ ] All crates and headers preserve the `LGPL-3.0` license (`Cargo.toml`, `LICENSE`).
- [ ] Zero unapproved crates, zero C/C++ build dependencies, and zero `build.rs` C compilation scripts added.
- [ ] Any C11 ABI change updates `crates/diam-audio-ffi/src/lib.rs`, `include/diamaudio.h`, and `bindings/java/com/diamtek/audio/DiamAudioFFM.java` in lockstep, with `DIAM_AUDIO_ABI_VERSION` bumped if breaking.
- [ ] Every `extern "C"` export in `crates/diam-audio-ffi/src/lib.rs` is wrapped in `std::panic::catch_unwind` and validates pointer alignment, nullness, and slice overlap.
- [ ] `clippy`, `--workspace --release` tests, `zero_alloc_and_privacy_invariants`, `loom_spsc_concurrency`, `diam-audio-io --all-features`, `diam-audio bench`, and `cargo bench --no-run` all exit `0`.
- [ ] Modified text files contain zero emojis and zero trailing EOF newlines.