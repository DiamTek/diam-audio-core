# Security & Privacy Policy

`diam-audio-core` is engineered for hostile network and endpoint environments where passive network observers, privileged OS audio daemons, co-located applications, or corrupted FFI/network inputs attempt to extract plaintext speech, infer voice activity, fingerprint hardware, or trigger memory corruption.

## Threat Model & Defenses

| Threat Vector | Attack Surface | Implemented Mitigation |
| --- | --- | --- |
| Traffic analysis over encrypted transport | Variable-length QUIC/SRTP packet sizes leaking VAD, phonemes, or speech cadence | RFC 6716 constant-size CBR packet padding (`ConstantSizePadder`, `DTX = false`, `stddev(packet_len) == 0.0`) |
| Co-located app / audio daemon snooping | Stale microphone PCM lingering in OS DMA/mmap/AAudio shared buffers | Immediate `core::ptr::write_volatile` scrubbing of raw OS capture slices before `ReleaseBuffer` / `pw_stream_queue_buffer` / `snd_pcm_mmap_commit` / callback return |
| OS software mixer eavesdropping | System-wide audio mixing/APO taps on shared audio streams | Optional `exclusive_mode` (`AUDCLNT_SHAREMODE_EXCLUSIVE` in WASAPI, `AAUDIO_SHARING_MODE_EXCLUSIVE` in AAudio, `"node.exclusive"` in PipeWire) |
| Endpoint RAM dumps & swap capture | Plaintext voice PCM or Opus packets in swap files, arenas, or jitter slots | `ArenaPool` `256 KiB` `mlock`/`VirtualLock` page locking + volatile `0x00` scrubbing on `ScratchSlot`, `SpscRingBuffer` pop, `JitterBuffer` pop/eviction, caller `near_end_pcm`/`in_packet`, and `Drop` |
| Ultrasonic cross-device beacons | Inaudible `>= 20 kHz` tracking tones in capture/playback | Linear-phase 127-tap symmetric Kaiser ultrasonic brickwall FIR (`> 65.0 dB` attenuation at `>= 21.5 kHz`, `< 0.05 dB` passband ripple `<= 19.5 kHz`, constant group delay) |
| Hardware ADC / clock-skew fingerprinting | Analog noise-floor signatures and sub-audible DC/rumble patterns | `20 Hz` + `80 Hz` high-pass filters and per-session `Xoshiro256**` `-126.0 dBFS` TPDF micro-dither |
| Network / model exfiltration | Runtime network calls, external model downloads, or hidden C/C++ deps | 100% offline execution, statically baked `29,972`-byte INT8 GRU weights, zero C/C++ deps, `diamaudio.dll` statically CRT-linked (`+crt-static`) with OS-only DLL imports |
| FFI UB, UAF & bitstream exploits | Null/unaligned/overlapping pointers, integer overflows, double-free races, mutated Opus packets | `catch_unwind` on all `extern "C"` / JNI exports, pairwise overlap & bounds validation, `LIVE_PIPELINE_HANDLES` double-destroy guard, `[-1.0, 1.0]` clamped decoder output |

## Security Controls in Detail

### 1. Constant-Size RFC 6716 Wire Framing & Side-Channel Prevention

* When `privacy_strict = true`, `OpusConfig::dtx` is hard-disabled (`false`) and CBR padding (`ConstantSizePadder`) produces identical packet sizes across digital silence, whispered speech, plosive bursts, and white noise (`stddev == 0.0`).
* Hot-path methods execute with zero heap allocations, zero locks, and zero syscalls so memory allocator and OS scheduling side-channels cannot leak speech activity.

### 2. Immediate Hardware DMA & Arena Scrubbing

* **OS Capture Callbacks (`crates/diam-audio-io/src/`):** Both `wasapi.rs`, `aaudio.rs`, and `pipewire.rs` (PipeWire SPA buffers and ALSA mmap areas, including unaligned and partial trailing-byte fallback paths) overwrite every captured byte via `Zeroize` / `core::ptr::write_volatile` before releasing buffers back to the OS audio engine.
* **`ArenaPool` & `JitterBuffer`:** All `262,144` bytes of `ArenaPool` are aligned to 64-byte cache lines, locked into RAM (`mlock`/`VirtualLock`), and volatile-scrubbed word-by-word with a `SeqCst` compiler fence on teardown (`DiamPipeline` places `arena` last so all handles drop cleanly first). Consumed `JitterBuffer` packet slots are volatile-zeroized immediately in `pop_frame_with`.

### 3. FFI & JNI Abuse Resistance

* `crates/diam-audio-ffi/src/lib.rs` enforces `#![deny(unsafe_code)]` at crate root and wraps every `extern "C"` and `extern "system"` function in `std::panic::catch_unwind(AssertUnwindSafe(...))`.
* Every pointer parameter (including optional output pointers `out_bytes_written`, `out_samples_written`, `out_accepted`, `out_outcome`, `out_meta`, `out_capture_device_id`, `out_render_device_id`) is checked for nullability, type alignment (`is_aligned_for`), integer bounds (`isize::MAX`), and pairwise non-overlap (`ranges_overlap`) **before** any memory write occurs.
* `LIVE_PIPELINE_HANDLES` (`Mutex<BTreeSet<usize>>`) validates `diam_pipeline_destroy` exclusively on lifecycle teardown, preventing double-free and concurrent multi-threaded destroy races without touching hot-path audio calls.

### 4. Adversarial Security Verification (`security_pentest`)

Run the full adversarial security and side-channel test suite:

```bash
cargo test --workspace --test security_pentest --release
cargo test -p diam-audio-ffi --features android-jni --test security_pentest --release
cargo test -p diam-audio-core --release --test zero_alloc_and_privacy_invariants
RUSTFLAGS="--cfg loom" cargo test -p diam-audio-core --release loom_spsc_concurrency
cargo check --manifest-path fuzz/Cargo.toml --all-targets
```

`crates/diam-audio-ffi/tests/security_pentest.rs` validates:
1. OS DMA capture scrubbing and exclusive-mode/device-ID configuration invariants.
2. Simultaneous `> 65 dB` ultrasonic (`21.5 / 22.8 kHz`), `> 12 dB` sub-audible (`15 / 30 Hz`), and `-126 dBFS` TPDF session decorrelation.
3. `5,000`-frame strict CBR (`stddev == 0.0`) with `CountingAlloc` asserting `0` real-time heap allocations across encode, decode, jitter push, and jitter pop.
4. Full FFI & JNI pointer/alignment/overlap/`usize::MAX`/`i32::MIN`/double-destroy/8-thread destroy race abuse.
5. `50,000`-packet mutated/truncated Opus decoder & `JitterBuffer` wraparound/replay torture (`< 2.0 ms` max latency, `|sample| <= 1.0`, zero NaN/Inf).
6. Forensic RAM zeroization check proving `0` residual non-zero bytes in caller slices, consumed jitter slots, and all `262,144` bytes of `ArenaPool` on drop.

## Supported Versions & Responsible Disclosure

* Supported release line: `0.1.x` (`LGPL-3.0`).
* Report vulnerabilities privately via GitHub Security Advisories (`https://github.com/DiamTek/diam-audio-core/security/advisories`) or contact `salexey09@gmail.com`.