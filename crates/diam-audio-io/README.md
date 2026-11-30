# diam-audio-io

Zero-dependency, memory-safe real-time voice DSP & constant-size Opus engine in pure Rust — low-latency OS audio I/O backends for Windows (`io-wasapi`), Android / GrapheneOS (`io-aaudio`), and Linux (`io-pipewire`).

## Features

- Runtime dynamic loading (`windows-sys` / `libc::dlopen`) with zero C/C++ build dependencies.
- Lock-free `SpscBridge` transfers and immediate volatile scrubbing (`ptr::write_volatile` / `Zeroize`) of hardware DMA capture buffers before returning to OS audio servers.
- Optional exclusive hardware stream mode (`exclusive_mode`) and Android AAudio `capture_device_id` / `render_device_id` hot-swap routing.

## License

Licensed under `LGPL-3.0`. See [LICENSE](LICENSE).