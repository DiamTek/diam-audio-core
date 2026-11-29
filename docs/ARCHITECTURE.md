# `diam-audio-core` Architecture Specification

Zero-dependency, `#![no_std]`-core, memory-safe real-time voice DSP and pure-Rust Opus engine (`v0.1.0`, `LGPL-3.0`). Designed for hostile network and endpoint environments with constant-size wire framing, page-locked zeroized memory, and zero hot-path allocations, locks, syscalls, or panics.

---

## 1. System Overview & Crate Dependency Graph

```mermaid
flowchart TB
    CODEC["diam-audio-codec (no_std, deny unsafe): Range Coder, MDCT, CELT, SILK Bridge, Padder"]
    WEIGHTS["weights/diam_ns_gru_int8.bin (29,972 B)"]
    CORE["diam-audio-core (no_std, isolated unsafe): ArenaPool, SpscRingBuffer, SIMD, FTZ, 6-Stage DSP"]
    FFI["diam-audio-ffi (cdylib/staticlib): C11 ABI + optional android-jni"]
    IO["diam-audio-io (feature-gated): AAudio / WASAPI / PipeWire"]
    CLI["diam-audio-cli: process / decode / verify-privacy / bench / inspect"]
    HEADER["include/diamaudio.h"]
    JAVA["DiamAudioFFM.java (Java 21+ Panama)"]
    KOTLIN["DiamAudio.kt (Android ART JNI)"]

    WEIGHTS --> CORE
    CODEC --> CORE
    CORE --> FFI
    CORE --> IO
    CORE --> CLI
    FFI --> CLI
    HEADER -.-> FFI
    FFI -->|"Linker.Option.critical(true)"| JAVA
    FFI -->|"GetDirectBufferAddress (android-jni)"| KOTLIN
```

### Workspace Build & Isolation Invariants

* **Toolchain & Profile (`Cargo.toml`):** Rust edition `2024`, `rust-version = "1.102"`, `license = "LGPL-3.0"`. Release profile uses `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`, and `panic = "unwind"` (required so `diam-audio-ffi` can catch panics across the C ABI).
* **Zero C/C++ Build Dependencies:** Compiles cleanly with zero C compilers, `build.rs` C compilation, CMake, `bindgen`, `pkg-config`, OpenSSL, or `libopus`. Only `libc` (Unix/Android) and `windows-sys` (Windows) syscall/COM declarations are permitted.
* **Approved External Dependencies:**
  * Core/Codec/Tests: `zeroize`, `libm`, `rustfft`, `realfft`, `bytemuck` (all `default-features = false`).
  * FFI / OS I/O / CLI / Tests: `libc`, `windows-sys`, `thiserror`, `clap`, `hound`, `criterion`, `loom`.
* **`#![no_std]` Boundaries:** `diam-audio-core` and `diam-audio-codec` are `#![no_std]` + `extern crate alloc`. `diam-audio-ffi`, `diam-audio-io`, and `diam-audio-cli` use `std`.
* **`#![deny(unsafe_code)]` Isolation:** Crate-root `#![deny(unsafe_code)]` is enforced on all five crates. `unsafe` is strictly isolated via module/function `allow(unsafe_code)` to:
  * `crates/diam-audio-core/src/arena.rs` (`alloc_zeroed`/`dealloc`, `mlock`/`VirtualLock`, `write_volatile` scrubbing, `RingStorage`, `SpscLocalCell`)
  * `crates/diam-audio-core/src/simd/{mod,avx2,neon}.rs` (CPUID/`xgetbv`, `MXCSR`/`FPCR` inline asm, `AVX2+FMA`/`NEON` intrinsics)
  * `crates/diam-audio-ffi/src/lib.rs` (`extern "C"` ABI exports)
  * `crates/diam-audio-io/src/{aaudio,wasapi,pipewire}.rs` (dynamic `dlopen`/`dlsym`, COM vtables, `SCHED_FIFO`)

---

## 2. Memory & Concurrency Architecture

### 2.1 `ArenaPool` (`crates/diam-audio-core/src/arena.rs`)

* **Layout:** Single contiguous `alloc::alloc::alloc_zeroed` allocation of `ARENA_BYTES = 262_144` bytes (`256 KiB`) aligned to `CACHE_LINE_SIZE = 64` bytes, sized below typical Linux/Android `RLIMIT_MEMLOCK` quotas.
* **Page Locking:**
  * Unix/Android: `libc::mlock(ptr, 262_144)` (`munlock` on drop).
  * Windows: `VirtualLock(ptr, 262_144)` (`VirtualUnlock` on drop).
  * Non-zero / `0` (Win32) failure sets `mlock_degraded = true` -> `STATUS_MLOCK_DEGRADED` (`1 << 1`) without failing pipeline creation; success sets `STATUS_MLOCK_ACTIVE` (`1 << 0`).
* **Sub-Allocation & Scrubbing:**
  * `alloc_f32_slot(&mut self, len)` returns a 64-byte-aligned `ScratchSlot<'a>` from the unallocated tail; `ScratchSlot::drop` executes `self.slice.zeroize()`.
  * `alloc_ring_region(&mut self, capacity)` and `alloc_ring_storage(&mut self, capacity)` permanently advance the 64-byte-aligned bump cursor and return `RingStorage` (backed by `*mut f32` in production or `loom::cell::UnsafeCell<f32>` under `--cfg loom`). `ring_read_f32` and `ring_read_slice` immediately scrub consumed ring slots with `core::ptr::write_volatile(..., 0.0_f32)`.
  * `ArenaPool::drop` calls `volatile_zeroize_all()` (`core::ptr::write_volatile` across all `usize` words + `compiler_fence(Ordering::SeqCst)`) prior to `munlock`/`VirtualUnlock` and `dealloc`.

### 2.2 Wait-Free `SpscRingBuffer` (`crates/diam-audio-core/src/spsc.rs`)

* **Capacity & Splitting:** Default `SPSC_CAPACITY = 4096` samples (`85.33 ms` @ `48 kHz`), `SPSC_MASK = 4095`. `split(self)` yields statically disjoint `(SpscProducer, SpscConsumer)` (`Send`, `!Sync` via `PhantomData<Cell<()>>`).
* **Cache-Line Padding (Zero False Sharing):**
  * `head: CachePaddedAtomicUsize` (`#[repr(align(64))]`) — written by producer (`Release`).
  * `cached_tail: CachePaddedUsize` (`#[repr(align(64))]`, `SpscLocalCell`) — producer-local cached consumer index.
  * `tail: CachePaddedAtomicUsize` (`#[repr(align(64))]`) — written by consumer (`Release`).
  * `cached_head: CachePaddedUsize` (`#[repr(align(64))]`, `SpscLocalCell`) — consumer-local cached producer index.
* **Drift Telemetry:** `record_popped` samples `(head - new_tail)` every `DRIFT_SAMPLE_INTERVAL = 480` samples (`10 ms`) and updates `fill_ema_bits: AtomicU32` using `DRIFT_EMA_ALPHA = 0.002` toward `TARGET_FILL_SAMPLES = 960.0` (`20 ms`). `fill_deviation() = fill_ema - 960.0` drives the Stage 5 PI controller.

### 2.3 Stack-Frame Safety & Hot-Path Heap Discipline (`crates/diam-audio-core/src/lib.rs`)

* `DiamPipeline::new()` heap-allocates and boxes all large state once during setup: `ch0: Box<ChannelDsp>`, `ch1: Option<Box<ChannelDsp>>` (each holding `[f32; 2048]` resampling FIFOs and `NoiseSuppressor` with `Box<GruWeights>`), `encoder: Box<Encoder>`, `decoder: Box<Decoder>`, and planar scratch arrays `io_planar`, `far_io_planar`, `work_48k`, `far_48k` (`Box<[[f32; 960]; 2]>`).
* `diam-audio-ffi::create_boxed_pipeline` isolates stack usage via `#[inline(never)]` and returns `Box<DiamPipeline>`.
* `process_encode`, `process_decode`, `report_buffer_fill`, and `reset` execute with zero heap allocations, zero locks, zero syscalls, and zero panics.

---

## 3. SIMD Dispatch & Hardware FTZ/DAZ

### 3.1 Runtime Dispatch (`crates/diam-audio-core/src/simd/mod.rs`)

* `SimdIsa` variants: `Avx2`, `Neon`, `Scalar`.
* **`x86_64` Detection (`detect_x86_64_isa`):** Verifies `__cpuid(0).eax >= 7`, `__cpuid(1).ecx` has `FMA` (`1 << 12`) | `OSXSAVE` (`1 << 27`) | `AVX` (`1 << 28`), `xgetbv(0)` has XMM/YMM OS state `(xcr0 & 0x6) == 0x6`, and `__cpuid_count(7, 0).ebx` has `AVX2` (`1 << 5`). Result is memoized in `CACHED_ISA: AtomicU8` (bypassed when compiled with `+avx2,+fma`). Sets `STATUS_SIMD_AVX2` (`1 << 2`).
* **`aarch64`:** Always selects `SimdIsa::Neon` (`STATUS_SIMD_NEON = 1 << 3`). Other targets select `SimdIsa::Scalar` (`0`).
* **Kernel Inventory (`simd/{scalar,avx2,neon}.rs`):**
  * `dot_product(a, b) -> f32`
  * `fir_convolve_64(history: &[f32; 64], coeffs: &[f32; 64]) -> f32`
  * `sum_sq(x) -> f32`
  * `max_abs(x) -> f32`
  * `scale(dst, gain)`
  * `add_into(dst, src)`
  * `mul_into(dst, src)`
  * `mul_add(dst, src, scale)`
  * `complex_mac(acc_re, acc_im, a_re, a_im, b_re, b_im)`
  * `complex_conj_mac_scale(acc_re, acc_im, a_re, a_im, b_re, b_im, scale_inv, mu)`
  * `matvec_i8_f32(weights_i8, row_scales, input, output)`

### 3.2 Hardware FTZ/DAZ & Anti-Denormal Guard (`crates/diam-audio-core/src/dsp/ftz.rs`)

* `FtzGuard::enter()` is an RAII `!Send + !Sync` guard invoked at entry to `process_encode`, `process_decode`, `AcousticEchoCanceller::process_frame`, and `NoiseSuppressor::process_frame`.
* **`x86_64`:** Reads `MXCSR` via `stmxcsr`, sets `0x8040` (`FTZ` bit 15 | `DAZ` bit 6) via `ldmxcsr`, and restores the exact prior `MXCSR` on `Drop`.
* **`aarch64`:** Reads `FPCR` via `mrs`, sets bit `24` (`FZ`) via `msr`, and restores bit `24` on `Drop` without perturbing unrelated upper `FPCR` bits.
* **Software Offset:** `ANTI_DENORMAL_OFFSET = 1.0e-24_f32` is injected in `NoiseSuppressor` STFT analysis frames.

---

## 4. 6-Stage Real-Time DSP & Codec Pipeline

```mermaid
flowchart LR
    IN["near_end_pcm"] --> RES_IN["Stage 5: Polyphase Resampler (to 48 kHz + PI Drift)"]
    FAR["far_end_ref (optional)"] --> RES_FAR["Polyphase Resampler (to 48 kHz)"]
    RES_IN --> S1["Stage 1: 20 Hz HPF + 20 kHz Elliptic LPF + -126 dBFS TPDF Dither"]
    S1 --> S2["Stage 2: 16-Part PBFDAF AEC + Coherence DTD + Wiener RES"]
    RES_FAR --> S2
    S2 --> S3["Stage 3: 32-Band Bark + INT8 GRU NS"]
    S3 -->|"band gains"| S4["Stage 4: VAD-Gated RMS AGC + 2 ms Lookahead Limiter"]
    S3 --> S4
    S4 --> S6["Stage 6: Opus CELT/Hybrid + RFC 6716 Constant-Size Padder"]
    S6 --> PKT["Fixed-Length Packet (out_packet)"]
    S6 -->|"on return"| ZERO["zeroize(near_end_pcm + scratchpads)"]
```

Internal DSP executes on planar `f32` buffers at `INTERNAL_SAMPLE_RATE = 48_000 Hz` in `10 ms` quanta (`FRAME_SAMPLES_10MS = 480`; `20 ms` frames run two sequential 480-sample subframes through Stages 1–4). When `input_sample_rate != 48_000` or `current_drift_trim() != 0.0`, Stage 5 `PolyphaseResampler` converts near-end/far-end inputs to 48 kHz before Stage 1 (encode) and converts decoded 48 kHz PCM back to `input_sample_rate` after Stage 6 (decode).

### Stage 1: Anti-Fingerprinting Brickwall Filters & TPDF Micro-Dither (`dsp/biquad.rs`, `dsp/dither.rs`)

* **Sub-Audible 20 Hz HPF (`BiquadSection::butterworth_hpf`):** 2nd-order Butterworth Direct Form II Transposed (DF2T) biquad at `fc = 20.0 Hz`, `fs = 48,000 Hz`, `Q = 1/sqrt(2)`. Coefficients and delay states (`z1`, `z2`) are computed and stored in `f64` to avoid `20 Hz / 48 kHz` pole-zero quantization error (`> 12.0 dB` attenuation at `10 Hz`; theoretical `-12.30 dB`).
* **Ultrasonic 20 kHz 8th-Order LPF (`AntiFingerprintFilterChain`):** 4 cascaded DF2T biquad sections (`f64` internal state):
  * `AntiFingerprintFilterChain::new()` (`privacy_strict = false`): 8th-order Butterworth at `fc = 20,000 Hz` with `BUTTERWORTH_8TH_Q = [0.50979558, 0.60134489, 0.89997622, 2.56291545]`.
  * `AntiFingerprintFilterChain::new_brickwall_elliptic()` (`privacy_strict = true`): 8th-order Elliptic (Cauer) LPF (`design_elliptic_8th_lpf(19_500.0, 21_500.0, 48_000.0)`, `0.01 dB` passband ripple) synthesized via Orfanidis' Landen elliptic recurrence.
  * **Mathematical Selection Rationale:** An 8th-order Butterworth LPF at `fc = 20 kHz` has `-3.01 dB` gain at `20 kHz` and an asymptotic `-48 dB/octave` rolloff, yielding only `-33.65 dB` attenuation at `21.5 kHz` and crossing `> 65 dB` only above `22.34 kHz`. Placing finite stopband transmission zeros on the unit circle via the 8th-order Elliptic design narrows the transition band (`19.5 kHz` to `21.5 kHz`) to achieve `< 0.05 dB` passband ripple up to `19.5 kHz` and `> 65 dB` attenuation at `>= 21.5 kHz`.
* **TPDF Micro-Dither (`TpdfDither`, active when `privacy_strict = true`):** `Xoshiro256StarStar` PRNG (expanded via `splitmix64` from a unique per-instance/channel seed) draws two uniform `f32` samples `u1, u2 in [-0.5, 0.5)` and adds `d[n] = (u1 + u2) * 5.01187e-7_f32` (`-126.0 dBFS`) to mask analog ADC noise-floor fingerprints.

### Stage 2: PBFDAF Acoustic Echo Canceller & Double-Talk Detector (`dsp/aec.rs`)

* **Overlap-Save PBFDAF (`AcousticEchoCanceller`):** `FRAME_SIZE = 480`, `FFT_SIZE = 1024` (960-sample 50%-overlapped block zero-padded to 1024), `NUM_BINS = 513`, `PARTITIONS = 16` (`160 ms` echo tail).
* **NLMS Weight Update:**
  * Far-end spectrum ring `X_p[k]` (`p in 0..16`), echo estimate `Y_hat[k] = sum_p W_p[k] * X_p[k]` via `simd::complex_mac`.
  * Valid linear-convolution window `[480..960]` extracted after `IFFT(Y_hat)`, transformed back to `Y_hat_valid[k]`, yielding error `E[k] = D[k] - Y_hat_valid[k]`.
  * Bin power normalization: `p_new = 0.9 * p_est[k] + 0.1 * sum_p |X_p[k]|^2 + 1e-6`, `denom = max(p_new, p_cur + 1e-6)` (cold-start/onset overshoot guard).
  * Weight update: `W_p[k] += (mu_eff / denom) * conj(X_p[k]) * E[k]` via `simd::complex_conj_mac_scale` with `MU_BASE = 0.45`, followed by time-domain gradient constraint zeroing `[480..1024]`.
* **Double-Talk Detector (DTD):** Computes normalized coherence `gamma^2 = |sum_k D[k] * conj(Y_hat[k])|^2 / (sum|D|^2 * sum|Y_hat|^2 + 1e-9)`. Cold-start guard sets `echo_modeled = true` once `y_energy > 1e-6 && gamma^2 >= 0.55`. If `echo_modeled && y_energy > 1e-8 && gamma^2 < 0.55 && near_end_rms > 0.00398107 (-48 dBFS)`, sets `mu_eff = 0.0` immediately (10 ms freeze).
* **Wiener Residual Echo Suppressor (RES):** `G_res[k] = max(0.05, 1.0 - 1.2 * |Y_hat[k]|^2 / (|D[k]|^2 + 1e-9))` (`RES_BETA = 1.2`, `RES_MIN_GAIN = 0.05`). Scrubs all temporary frame buffers before returning.

### Stage 3: Hybrid Spectral + Quantized INT8 Neural Noise Suppressor (`dsp/ns.rs`)

* **STFT & Filterbank (`NoiseSuppressor`):** 50%-overlapped `960`-sample periodic sqrt-Hann window (`sin(pi * n / 960)`, `WINDOW_ENERGY_NORM = 480.0`) zero-padded to `FFT_SIZE = 1024` (`513` bins), mapped onto `NUM_BANDS = 32` triangular Bark/ERB bands (`20 Hz` to `20,000 Hz`).
* **Noise PSD & Spectral Gain:** Per-bin high-DOF temporal smoothing + `30`-frame (`300 ms`) minimum statistics (`MIN_STAT_WINDOW_FRAMES = 30`) with asymmetric inter-harmonic valley tonal-peak rejection, clean-bypass floor adaptation above `20 dB` global SNR, and Decision-Directed spectral gain (`oversub = 2.40`).
* **Quantized INT8 Neural Core:**
  * Input (`INPUT_DIM = 64`): `32` calibrated log-SNR band features + `32` first-order temporal deltas.
  * Layers: `GRU(64 -> 64)` (`fast_sigmoid` / `fast_tanh`) + `Linear(64 -> 32)` + `Sigmoid`, executed via `simd::matvec_i8_f32` with per-row `f32` dequantization scales. Output clamped to `[MIN_GAIN, 1.0]` (`MIN_GAIN = 0.031622776`, `-30.0 dB` floor).
  * Weights: `weights/diam_ns_gru_int8.bin` (`29,972` bytes < `160 KB` limit, magic `b"DIAMNS01"`), statically embedded via `include_bytes!`; `generate_default_weights_bytes()` provides deterministic out-of-box calibrated initialization.
* **Synthesis:** Combines spectral and neural band gains (`sqrt(g_spec * g_gru)`), maps back to 513 bins via `BinToBandInterp` refined with bin-level Decision-Directed Wiener suppression (`w_harm` harmonic preservation), and reconstructs via 1024-pt IFFT + 50% OLA.

### Stage 4: VAD-Gated RMS AGC & Lookahead Brickwall Limiter (`dsp/agc.rs`)

* **Voice Activity Gate (`VoiceAgc`):** Active iff `mean(band_gains) > 0.35 && frame_rms > 0.0025118864 (-52.0 dBFS)`. When inactive, AGC gain is frozen to prevent amplifying room noise.
* **AGC Envelope:** Tracks `AGC_TARGET_RMS = 0.12589254` (`-18.0 dBFS`), clamped to `[0.25118864, 15.848932]` (`[-12.0 dB, +24.0 dB]`), with `AGC_ALPHA_ATTACK = 0.0041580066` (`5.0 ms`) and `AGC_ALPHA_RELEASE = 0.000173596` (`120.0 ms`).
* **Lookahead Brickwall Limiter (`LookaheadLimiter`):** Circular delay line of `LIMITER_LOOKAHEAD_SAMPLES = 96` (`2.0 ms` @ `48 kHz`), ceiling `LIMITER_CEILING = 0.89125` (`-1.0 dBFS`), lookahead peak via `simd::max_abs`, `LIMITER_ALPHA_ATTACK = 0.05074729`, and `LIMITER_RELEASE_COEFF = 0.99948` (`40.0 ms`).

### Stage 5: SIMD Polyphase Resampler with PI Clock-Drift Trim (`dsp/resampler.rs`)

* **Filter Bank (`PolyphaseResampler`):** `NUM_PHASES = 256` phases, `TAPS_PER_PHASE = 64` taps/phase, Kaiser window (`KAISER_BETA = 8.5`, `BASE_CUTOFF_NORM = 0.45`). Upsampling and 1:1 paths share the compile-time `64 KiB` static `UPSAMPLE_COEFF_TABLE`; downsampling pre-computes a scaled-cutoff `Box<[[f32; 64]]>` table at construction. Uses a mirrored `128`-sample delay line with `simd::fir_convolve_64` and linear inter-phase interpolation.
* **Supported Rates:** `8000`, `16000`, `24000`, `32000`, `44100`, `48000` Hz.
* **PI Drift Controller:** From fill error `e_n = fill_samples - target_fill_samples` (`fill_ema - 960.0` via SPSC telemetry), updates `drift_integral` (clamped to `±MAX_DRIFT_TRIM / DRIFT_KI`) and `drift_trim = clamp(Kp * e_n + Ki * sum(e_n), -0.0005, +0.0005)` with `DRIFT_KP = 1.5e-7`, `DRIFT_KI = 2.0e-10` (`±500 ppm` max trim), modulating `current_step() = (in_rate / out_rate) * (1.0 + drift_trim)`.

### Stage 6: Pure-Rust Opus Fullband Codec & Constant-Size Padder (`crates/diam-audio-codec/src/`)

* **Modules:** `range_coder.rs` (`RangeEncoder`/`RangeDecoder`, RFC 6716 Section 4.1), `mdct.rs` (`MdctProcessor` using `N/2`-pt complex FFT Type-IV DCT rotation + Vorbis window + 50% OLA), `celt.rs` (`CeltEncoder`/`CeltDecoder`, `21` Fullband eBands `EBAND5MS`, Mid/Side stereo, coarse/fine energy, `pvq_search`/`cwrsi`/`icwrs` with `PVQ_V`, and `decode_plc` applying `-3.0 dB`/frame decay muting after 20 lost frames), `silk_bridge.rs` (`SilkBridgeEncoder`/`SilkBridgeDecoder`, 10-order Levinson-Durbin 0–8 kHz LP bridge selected when `bitrate_bps <= 32_000`), `framing.rs` (`TocByte`, `ConstantSizePadder`).
* **TOC & Mode Configuration:** `OPUS_SAMPLE_RATE = 48_000`, `DTX = false`, `FEC = true`, CBR. `TocByte::for_config` emits config `30` (CELT FB 10 ms), `31` (CELT FB 20 ms), `14` (Hybrid FB 10 ms), `15` (Hybrid FB 20 ms); decoder also accepts config `29` as 10 ms CELT FB.
* **RFC 6716 Section 3.2.1 / 3.2.5 Constant-Size Zero-Padding (`ConstantSizePadder::frame_and_pad`):**
  * `fixed_packet_bytes == 0`: unpadded `c = 0`.
  * `1 + payload.len() == target`: `c = 0`.
  * `2 + payload.len() == target`: `c = 3`, count byte `0x01` (`v=0, p=0, M=1`).
  * `payload.len() + 3 <= target`: sets `c = 3` in TOC byte, writes `0x41` (`v=0, p=1` bit 6, `M=1`), computes `rem_total = target - 2 - payload.len() - 1`, writes `255` repeated `rem_total / 255` times followed by `rem_total % 255`, copies compressed payload, and fills exact trailing bytes with `0x00` so output length is invariant (`80` bytes for 10 ms or `120` bytes for 20 ms defaults).
* **Immediate Scrubbing:** `process_encode` calls `scrub_work_buffers()` and `near_end_pcm.zeroize()` (when `privacy_strict = true`, `near_end_pcm` is zeroized even on argument/buffer errors).

---

## 5. FFI, Java Panama, OS Backends, CLI & `.dopus` Container Format

### 5.1 C11 ABI (`include/diamaudio.h`, `crates/diam-audio-ffi/src/lib.rs`)

* **`DIAM_AUDIO_ABI_VERSION`:** `0x00010000` (`v0.1.0`).
* **`DiamStatus`:** `DIAM_OK = 0`, `DIAM_ERR_INVALID_ARG = -1`, `DIAM_ERR_ALLOC_FAILED = -2`, `DIAM_ERR_BUFFER_TOO_SMALL = -3`, `DIAM_ERR_UNSUPPORTED_RATE = -4`, `DIAM_ERR_CORRUPT_PACKET = -5`, `DIAM_ERR_ABI_MISMATCH = -6`, `DIAM_ERR_INTERNAL_PANIC = -99`.
* **`DiamDiagFlags`:** `DIAM_FLAG_MLOCK_ACTIVE = 1 << 0`, `DIAM_FLAG_MLOCK_DEGRADED = 1 << 1`, `DIAM_FLAG_SIMD_AVX2 = 1 << 2`, `DIAM_FLAG_SIMD_NEON = 1 << 3`, `DIAM_FLAG_PRIVACY_STRICT = 1 << 4`.
* **Panic & Pointer Isolation:** Every exported `extern "C"` symbol (`diam_abi_version`, `diam_pipeline_create`, `diam_pipeline_diag_flags`, `diam_pipeline_process_encode`, `diam_pipeline_process_decode`, `diam_pipeline_report_buffer_fill`, `diam_pipeline_reset`, `diam_pipeline_destroy`) wraps its body in `std::panic::catch_unwind(AssertUnwindSafe(...))` and validates pointer nullability, alignment (`is_aligned_for`), and non-overlap (`ranges_overlap`).

### 5.2 Java 21+ Project Panama FFM & Android ART Kotlin JNI

* **Desktop JVM (`bindings/java/com/diamtek/audio/DiamAudioFFM.java`):** `DiamAudioFFM` implements `AutoCloseable` over an `Arena.ofShared()` session, binding `libdiamaudio` via `SymbolLookup.libraryLookup` and verifying `diam_abi_version() == 0x00010000`. Hot-path downcalls `diam_pipeline_process_encode` and `diam_pipeline_process_decode` use `Linker.Option.critical(true)` with pre-allocated `JAVA_LONG` length segments for zero-GC-allocation execution.
* **Android / GrapheneOS ART (`bindings/kotlin/com/diamtek/audio/DiamAudio.kt`, `android-jni` feature):** Pure-Rust `Java_com_diamtek_audio_DiamAudio_*` `extern "system"` entrypoints inside `crates/diam-audio-ffi/src/lib.rs` resolve off-heap `java.nio.ByteBuffer` pointers directly via raw `JNIEnv` vtable slots (`GetDirectBufferAddress` at slot `230`, `GetDirectBufferCapacity` at slot `231`) with zero external JNI crates, zero C/C++ glue, full `catch_unwind` isolation, and direct delegation to `diam_pipeline_*`.

### 5.3 Low-Latency OS Audio Backends (`crates/diam-audio-io/src/`)

Compiled behind `io-aaudio`, `io-wasapi`, and `io-pipewire` features, sharing the `AudioDevice` trait and lock-free `SpscBridge` (capture pushes to `SpscProducer` and immediately zeroizes the OS buffer; render pops from `SpscConsumer` and zero-fills underruns):

* **Android / GrapheneOS (`aaudio.rs`):** Dynamically loads `libaaudio.so` via `dlopen`/`dlsym` (zero compile-time NDK `.so` linkage), opens `AAUDIO_SHARING_MODE_EXCLUSIVE` + `AAUDIO_PERFORMANCE_MODE_LOW_LATENCY` + `AAUDIO_FORMAT_PCM_FLOAT` at `48000 Hz` / `480` frames per burst, and wraps `aaudio_data_callback` and `aaudio_error_callback` in `catch_unwind`. Disconnects (`AAUDIO_ERROR_DISCONNECTED`) trigger `needs_recovery()`/`recover()` to reopen the stream while preserving the `SpscBridge` and `DiamPipeline`.
* **Windows (`wasapi.rs`):** Uses `windows-sys` COM vtables (`IMMDeviceEnumerator`, `IAudioClient3`, `IAudioCaptureClient`, `IAudioRenderClient`, and a pure-Rust `IMMNotificationClient` registered via `RegisterEndpointNotificationCallback`) with `AUDCLNT_STREAMOPTIONS_RAW` and `IAudioClient3::InitializeSharedAudioStream` (`choose_wasapi_period` targeting `480` frames), falling back to shared `AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM`. Event-driven `WaitForSingleObject` loop runs on an `MMCSS` `"Pro Audio"` thread (`AvSetMmThreadCharacteristicsW`), zeroizes capture packets before `ReleaseBuffer`, and transparently rebinds on `OnDefaultDeviceChanged` or `AUDCLNT_E_DEVICE_INVALIDATED` without resetting `DiamPipeline`.
* **Linux (`pipewire.rs`):** Dynamically loads `libpipewire-0.3.so.0` (`pw_main_loop_*`, `pw_stream_*`, stack-built `SpaAudioFormatPod`, `PW_STREAM_FLAG_RT_PROCESS`) with `LinuxBackendKind::Auto` fallback to `libasound.so.2` (`snd_pcm_mmap_begin` / `snd_pcm_mmap_commit` in `SND_PCM_ACCESS_MMAP_INTERLEAVED` float mode), requesting `SCHED_FIFO` priority `50` via `libc::sched_setscheduler`.

### 5.4 Standalone CLI, Live Duplex & `.dopus` Container (`crates/diam-audio-cli/src/main.rs`)

* Binary `diam-audio` provides 6 `clap` subcommands: `process`, `decode` (`--simulate-loss-pct` PLC testing), `verify-privacy` (asserts packet length `stddev == 0` and ultrasonic energy `< -65.0 dB` above `20.5 kHz`), `bench` (enforces `P99.99 < 2.0 ms`), `inspect`, and `live` (`--loopback` and `--udp-peer` full-duplex streaming over `diam-audio-io` with hot-swap recovery and PLC).
* **`.dopus` Wire Format (CLI & test vectors only):**
  * 18-byte header: `b"DIAMOPUS"` (8 bytes) + `version: u16 LE` (`1`) + `sample_rate: u32 LE` + `channels: u8` + `frame_ms: u8` + `fixed_packet_bytes: u16 LE`.
  * Repeated frames: `[packet_len: u16 LE][packet_bytes: u8[packet_len]]`.

---

## 6. Engineering Hazards & Verification Gates

### 6.1 Known Engineering Hazards & Mandatory Defenses

| # | Hazard | Root Cause | Implemented Defense |
| --- | --- | --- | --- |
| 1 | Subnormal float CPU spikes | Silent audio decays IIR/AEC state toward `10^-38`, causing microcode traps | `FtzGuard::enter()` sets `MXCSR` `0x8040` (`x86_64`) / `FPCR` bit 24 (`aarch64`) + `ANTI_DENORMAL_OFFSET = 1.0e-24_f32` |
| 2 | Heap allocation on RT thread | `vec![]`/`Box::new()` inside `process_encode`/`process_decode` causes dropouts | `CountingAlloc` `#[global_allocator]` in `zero_alloc_and_privacy_invariants.rs` panics on any alloc across `100,000` RT frames |
| 3 | Panic unwinding across C ABI | Rust unwind crossing into JVM Panama FFM or NDK causes UB / crash | Every `extern "C"` export in `diam-audio-ffi` wraps body in `std::panic::catch_unwind(AssertUnwindSafe(...))` |
| 4 | AEC divergence on double-talk | Simultaneous near/far speech corrupts NLMS weights | Coherence/RMS DTD in `dsp/aec.rs` freezes `mu_eff = 0.0` within 10 ms when `gamma^2 < 0.55` and near-end RMS `> -48 dBFS` |
| 5 | ADC / DAC crystal clock drift | Independent oscillators (`50-200 ppm`) cause ring overrun/underrun | PI controller in `dsp/resampler.rs` trims step ratio within `±500 ppm` from SPSC fill EMA (`target = 960`) |
| 6 | Packet-size traffic analysis | Variable-size encrypted QUIC datagrams leak phoneme/VAD metadata | `framing.rs` enforces CBR, disables DTX, and pads every frame via RFC 6716 zero-padding (`stddev == 0.0`) |
| 7 | `mlock` quota failures | Restricted container `RLIMIT_MEMLOCK` (e.g. `64 KB`) rejects locking `256 KiB` | `ArenaPool::new` caps arena at `256 KiB` and sets `STATUS_MLOCK_DEGRADED` instead of failing creation |

### 6.2 Verification Gates & Acceptance Criteria

* **Memory, Concurrency & FTZ (`arena`, `spsc`, `ftz`):**
  * `cargo test -p diam-audio-core --lib arena spsc ftz`
  * `RUSTFLAGS="--cfg loom" cargo test -p diam-audio-core --release loom_spsc_concurrency`
  * Criteria: `0` data races under Loom; `ArenaPool` drop volatile-zeroizes all `262,144` bytes to `0x00`.
* **DSP Frequency, Dither, Resampler & AGC/Limiter:**
  * `cargo test -p diam-audio-core --test dsp_frequency_and_snr`
  * Criteria: `1 kHz` THD+N `< 0.005%`; `21.5 kHz` elliptic brickwall attenuation `> 65.0 dB` (`< 0.05 dB` passband ripple up to `19.5 kHz`); `10 Hz` attenuation `> 12.0 dB`; `+12 dBFS` limiter peak `<= -1.0 dBFS` (`0.89125`); SIMD vs scalar max delta `< 1.0e-5`.
* **AEC & Neural Noise Suppression:**
  * `cargo test -p diam-audio-core --test aec_and_ns_metrics`
  * Criteria: `120 ms` RIR (`RT60 = 250 ms`) ERLE `> 25.0 dB`; double-talk near-end correlation `> 0.92` without divergence; `5 dB` SNR stationary pink noise improved by `> 14.0 dB` SNR.
* **Zero-Allocation & Privacy Invariants:**
  * `cargo test -p diam-audio-core --release --test zero_alloc_and_privacy_invariants`
  * Criteria: `0` heap allocations over `100,000` consecutive encode+decode frames; `near_end_pcm` 100% `0x00` bytes on return; `1,000` mixed speech/silence packets have identical byte length (`stddev == 0.0`); end-to-end `21.5 kHz` suppression `> 65 dB`.
* **Full Workspace Build & Real-Time Jitter Benchmark:**
  * `cargo test --workspace --release`
  * `cargo build --release --workspace`
  * `cargo run --release -p diam-audio-cli -- bench --sample-rate 48000 --frame-ms 10 --iterations 50000`
  * Criteria: stripped shared library (`libdiamaudio.so` / `diamaudio.dll`) `< 3.5 MB` with zero external C/C++ runtime deps; P99.99 single-frame (`480` samples) latency `< 2.0 ms`.