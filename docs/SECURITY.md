# Security & Privacy Policy

`diam-audio-core` is engineered for hostile network and endpoint environments where adversaries may inspect network metadata, capture endpoint RAM, inject ultrasonic tracking beacons, or exploit FFI boundaries.

## Threat Model

| Threat Vector | Attack Surface | Mitigation Layer |
| --- | --- | --- |
| Traffic analysis over encrypted transport | Variable-length QUIC/SRTP packet sizes leaking voice activity, syllable cadence, or silence | RFC 6716 constant-size CBR packet padding (`ConstantSizePadder`) |
| Endpoint memory inspection | Swap files, core dumps, heap reuse, or unzeroed PCM/packet buffers after frame processing | `ArenaPool` page-locking (`mlock`/`VirtualLock`) + immediate `zeroize` / `write_volatile` scrubbing |
| Cross-device ultrasonic tracking | Inaudible `> 20 kHz` audio beacons embedded in captured or played-back streams | 8th-order Elliptic (Cauer) ultrasonic brickwall LPF (`> 65 dB` attenuation at `>= 21.5 kHz`) |
| ADC hardware fingerprinting | Analog noise-floor signatures unique to physical microphone/ADC silicon | Sub-20 Hz HPF + `-126.0 dBFS` `Xoshiro256**` TPDF micro-dither |
| Network/model exfiltration | Telemetry sockets, remote model fetches, or external runtime dependencies | 100% offline execution + compile-time statically embedded INT8 weights |
| FFI boundary Undefined Behavior | Null, misaligned, or aliasing pointers; Rust panics unwinding across `extern "C"` into JVM/C callers | `catch_unwind` on all exports, strict pointer/overlap validation, and `#![deny(unsafe_code)]` isolation |

## Implemented Security & Privacy Controls

### 1. Constant-Size RFC 6716 Wire Packets

When `PipelineConfig::privacy_strict` is `true`:

- Discontinuous Transmission (`OpusConfig::dtx`) is hard-disabled (`false`) and Variable Bitrate (VBR) is disabled (`CBR` mode only).
- `ConstantSizePadder` (`crates/diam-audio-codec/src/framing.rs`) pads every encoded Opus frame per RFC 6716 Section 3.2.1 (`c = 3`, `p = 1`) to the exact configured `fixed_packet_bytes` (`80` bytes for `10 ms`, `120` bytes for `20 ms`).
- Every output packet has identical wire length across active speech and digital silence (`stddev(packet_len) == 0.0`).

### 2. Memory Protection & Volatile Scrubbing

- **Page Locking (`ArenaPool`):** `crates/diam-audio-core/src/arena.rs` allocates a single contiguous `262,144`-byte (`256 KiB`), `64`-byte-aligned block (`ARENA_BYTES`, sized below default Linux/Android `RLIMIT_MEMLOCK` quotas) and locks it into physical RAM via `libc::mlock` (Unix/Android) or `VirtualLock` (Windows). If the OS/container denies page locking, `mlock_degraded` is recorded and surfaced via `STATUS_MLOCK_DEGRADED` / `DIAM_FLAG_MLOCK_DEGRADED` without aborting initialization.
- **Scratchpad & Ring Scrubbing:** `ScratchSlot<'a>` calls `zeroize::Zeroize::zeroize` on drop. `ring_read_f32` and `ring_read_slice` immediately overwrite consumed `SpscRingBuffer` slots via `core::ptr::write_volatile(..., 0.0_f32)`.
- **Caller Buffer Scrubbing:** `DiamPipeline::process_encode` calls `near_end_pcm.zeroize()` in-place whenever `privacy_strict == true` (including on `InvalidArg` and `BufferTooSmall` error paths) and scrubs internal planar/work buffers (`scrub_work_buffers`). `DiamPipeline::process_decode` calls `pkt.zeroize()` on `in_packet` when `scrub_input_packet == true` (including on `BufferTooSmall`) and scrubs internal work buffers.
- **Teardown Scrubbing:** `ArenaPool::drop()` executes `volatile_zeroize_all()` using `core::ptr::write_volatile` across every word of the `256 KiB` arena followed by `compiler_fence(Ordering::SeqCst)` before calling `munlock`/`VirtualUnlock` and `dealloc`.
- **OS Capture Callback Scrubbing:** Backends in `crates/diam-audio-io/src/` (`aaudio.rs`, `wasapi.rs`, `pipewire.rs`) volatile-zeroize hardware capture buffers immediately after transferring samples into `SpscRingBuffer`.

### 3. Signal Anti-Fingerprinting

- **Ultrasonic & Sub-Audible Filtering:** In `privacy_strict = true` mode, `ChannelDsp::new` selects `AntiFingerprintFilterChain::new_brickwall_elliptic()` (`crates/diam-audio-core/src/dsp/biquad.rs`), combining a 2nd-order `20.0 Hz` Butterworth HPF (`Q = 1 / sqrt(2)`) with an 8th-order Elliptic (Cauer) ultrasonic LPF (`< 0.05 dB` passband ripple up to `19.5 kHz`, `> 65 dB` stopband attenuation at `>= 21.5 kHz`).
- **TPDF Micro-Dither:** `TpdfDither` (`crates/diam-audio-core/src/dsp/dither.rs`) adds Triangular PDF dither at `-126.0 dBFS` (`TPDF_DITHER_SCALE = 5.011_87e-7_f32`) using `Xoshiro256**` (whose state is `zeroize`d on drop) when `privacy_strict == true` to mask ADC analog noise-floor signatures.

### 4. Offline Core Execution & Statically Baked INT8 Weights

- `diam-audio-core`, `diam-audio-codec`, `diam-audio-ffi`, and `diam-audio-io` contain zero network sockets, zero DNS lookups, and zero telemetry endpoints. Network transport in the repository exists only in the explicit developer CLI diagnostic command `diam-audio live --udp-peer` (`crates/diam-audio-cli`).
- Stage 3 neural noise-suppression weights (`weights/diam_ns_gru_int8.bin`, `29,972` bytes) are statically embedded at compile time via `include_bytes!("../../../../weights/diam_ns_gru_int8.bin")` in `crates/diam-audio-core/src/dsp/ns.rs`.

### 5. FFI Safety & `unsafe` Isolation

- **Panic Isolation:** All 8 `extern "C"` symbols exported by `crates/diam-audio-ffi/src/lib.rs` (`diam_abi_version`, `diam_pipeline_create`, `diam_pipeline_diag_flags`, `diam_pipeline_process_encode`, `diam_pipeline_process_decode`, `diam_pipeline_report_buffer_fill`, `diam_pipeline_reset`, `diam_pipeline_destroy`) and all `android-jni` `extern "system"` JNI exports (`Java_com_diamtek_audio_DiamAudio_*`) are wrapped in `std::panic::catch_unwind(AssertUnwindSafe(...))` (`[profile.release] panic = "unwind"`), returning `DiamStatus::DIAM_ERR_INTERNAL_PANIC` (`-99`) rather than unwinding across C, Java 21+ Project Panama FFM, or Android ART JNI boundaries.
- **Pointer & ABI Validation:** `diam-audio-ffi` verifies `abi_version == DIAM_AUDIO_ABI_VERSION` (`0x0001_0000`), validates non-null pointers and type alignment (`is_aligned_for`), rejects overlapping input/output buffers (`ranges_overlap`), and enforces `isize::MAX` slice bounds before constructing Rust slices.
- **`unsafe` Inventory:** `#![deny(unsafe_code)]` is enforced at crate roots. `unsafe` blocks are confined strictly to:
  - `crates/diam-audio-core/src/simd/` (`mod.rs`, `avx2.rs`, `neon.rs`)
  - `crates/diam-audio-core/src/arena.rs`
  - `crates/diam-audio-ffi/src/lib.rs`
  - `crates/diam-audio-io/src/` (`aaudio.rs`, `wasapi.rs`, `pipewire.rs`)

## Automated Security & Privacy Verification

```bash
# Zero-allocation (100k frames), PCM/packet volatile zeroization, stddev(packet_len) == 0.0, >65 dB @ 21.5 kHz
cargo test -p diam-audio-core --release --test zero_alloc_and_privacy_invariants

# Verify captured .dopus stream packet constancy and ultrasonic suppression (< -65 dB above 20.5 kHz)
cargo run --release -p diam-audio-cli -- verify-privacy --input stream.dopus --expected-packet-bytes 80

# Exhaustive SPSC ring-buffer concurrency & memory ordering verification
RUSTFLAGS="--cfg loom" cargo test -p diam-audio-core --release loom_spsc_concurrency

# RFC 6716 framing/codec conformance & 10,000-packet malformed input torture test
cargo test -p diam-audio-codec --test rfc6716_conformance --release --locked

# Verify libFuzzer decode target compiles cleanly (runs continuously under cargo-fuzz)
cargo check --manifest-path fuzz/Cargo.toml --all-targets
```

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes |

## Vulnerability Disclosure

Report suspected security vulnerabilities or privacy invariant bypasses privately rather than opening a public issue:

- **GitHub Security Advisories:** `https://github.com/DiamTek/diam-audio-core/security/advisories`
- **Maintainer Contact:** `salexey09@gmail.com`

Include affected crate/version, reproduction steps (or `.dopus`/input parameters), target architecture/OS, and observed vs. expected behavior.