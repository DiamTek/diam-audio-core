# diam-audio-codec

Zero-dependency, memory-safe real-time voice DSP & constant-size Opus engine in pure Rust — pure-Rust `#![no_std]` + `alloc` RFC 6716 / RFC 8251 Fullband (`48 kHz`) Opus encoder, decoder, in-band LBRR FEC, range coder, MDCT, PLC, and constant-size wire framing.

## Features

- Pure `#![no_std]` + `alloc` and `#![deny(unsafe_code)]`.
- RFC 6716 constant-size packet padding (`ConstantSizePadder`, `stddev(packet_len) == 0.0`).
- RFC 6716 Section 2.1.5 in-band LBRR forward error correction (`Decoder::decode_fec`) and phase-continuous PLC.
- Zero real-time heap allocations, locks, or C/C++ build dependencies.

## License

Licensed under `LGPL-3.0`. See [LICENSE](LICENSE).