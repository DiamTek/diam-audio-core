# diam-audio-core

Zero-dependency, memory-safe real-time voice DSP & constant-size Opus engine in pure Rust.

## Features

- Pure `#![no_std]` + `alloc` DSP graph (`ArenaPool` 256 KiB page-locked memory, `SpscRingBuffer`, `JitterBuffer` with LBRR FEC + PLC, `FtzGuard`, `AVX2`/`NEON`/`Scalar` SIMD).
- Linear-phase 127-tap Kaiser ultrasonic brickwall FIR (`> 65 dB` attenuation at `>= 21.5 kHz`, `< 0.05 dB` passband ripple) and `-126 dBFS` TPDF dither.
- Broadcast vocal conditioning (5-band DF2T `f64` EQ, 7.2 kHz de-esser, 3.5:1 soft-knee compressor, VAD-gated AGC, 2 ms lookahead limiter).
- PBFDAF acoustic echo cancellation with DTD + Wiener post-filter and hybrid Bark + INT8 GRU neural noise suppression.
- Zero real-time allocations, mutexes, syscalls, or C/C++ dependencies.

## License

Licensed under `LGPL-3.0`. See [LICENSE](LICENSE).