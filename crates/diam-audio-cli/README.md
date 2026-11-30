# diam-audio-cli

Zero-dependency, memory-safe real-time voice DSP & constant-size Opus engine in pure Rust — standalone verification, benchmark, offline WAV processing, and live UDP duplex CLI (`diam-audio`).

## Commands

- `diam-audio process` — Encode WAV through full privacy DSP + constant-size `.dopus` container.
- `diam-audio decode` — Decode `.dopus` back to 32-bit float WAV with optional simulated packet loss.
- `diam-audio verify-privacy` — Verify `stddev(packet_len) == 0.0` and `> 65 dB` ultrasonic rejection.
- `diam-audio bench` — Measure real-time per-frame latency (`P99.99 < 2.0 ms`).
- `diam-audio inspect` — Print ABI version, active SIMD ISA, arena `mlock` status, and privacy support.
- `diam-audio live` — Full-duplex loopback or UDP peer testing with optional `--record-out` WAV capture.

## License

Licensed under `LGPL-3.0`. See [LICENSE](LICENSE).