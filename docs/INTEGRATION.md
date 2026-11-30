# Developer & Integration Guide (`diam-audio-core`)

Zero-dependency, memory-safe real-time voice DSP & constant-size Opus engine in pure Rust.

This guide provides copy-pasteable integration patterns for all five supported consumption targets:
1. Rust Cargo Workspace (`diam-audio-core`, `diam-audio-io`, `#![no_std]` bare-metal/RTOS)
2. Java 21+ Project Panama FFM (`DiamAudioFFM.java`, `horizon-core` / Desktop JVM)
3. Android / GrapheneOS Kotlin (`DiamAudio.kt` + AAudio + QUIC datagrams)
4. C11 / C++ Native Integration (`include/diamaudio.h`, CMake/Meson)
5. CLI & Automated Privacy Verification (`diam-audio`)

---

## End-to-End Integration Topology

```mermaid
flowchart TB
    subgraph Capture["1. Capture Endpoint"]
        MIC["OS Audio Input (WASAPI Exclusive / AAudio DeviceID / PipeWire)"]
        DMA_SCRUB["Immediate volatile_zeroize(DMA)"]
        SPSC_CAP["Lock-free SpscProducer (ArenaPool)"]
    end

    subgraph CoreTX["2. DiamPipeline Encode + Constant-Size Framing"]
        DSP["Resampler -> Linear-Phase 127-Tap FIR -> 5-Band Vocal EQ -> PBFDAF AEC -> MMSE-LSA + INT8 GRU NS -> De-Esser/Comp/AGC/Limiter"]
        ENC["Opus Encoder + In-Band LBRR FEC + ConstantSizePadder (stddev == 0.0)"]
    end

    subgraph Transport["3. Encrypted QUIC Datagram Transport"]
        QUIC["QUIC DATAGRAM / UDP"]
    end

    subgraph CoreRX["4. JitterBuffer + Decode"]
        JB["16-Slot Arena JitterBuffer (20-80 ms watermark)"]
        DEC["Slot N Decode -> LBRR FEC (N+1) -> PLC -> Resampler"]
        DRIFT["Stage 5 PI Clock-Drift Trim"]
    end

    MIC --> DMA_SCRUB --> SPSC_CAP --> DSP --> ENC --> QUIC --> JB --> DEC
    JB -->|"current / target fill"| DRIFT --> DEC
```

---

## 1. Rust Cargo Workspace & `#![no_std]` Integration

### 1.1 Adding Dependencies

```bash
cargo add diam-audio-core
cargo add diam-audio-io --features io-wasapi   # or io-aaudio / io-pipewire
```

Or in `Cargo.toml`:

```toml
[dependencies]
diam-audio-core = "0.1.0"
# Enable only the target platform audio driver you need:
diam-audio-io = { version = "0.1.0", features = ["io-wasapi", "io-pipewire"] }
```

### 1.2 Wiring `DiamPipeline`, `JitterBuffer`, and `quinn` / `tokio` QUIC Datagrams

Note: Configure `fixed_packet_bytes >= (bitrate_bps * frame_ms / 8000) + 4` (for example `80` bytes for 10 ms @ 48 kbps, or `160` bytes for 20 ms @ 48 kbps).

```rust
use std::time::Instant;
use diam_audio_core::{DiamPipeline, PipelineConfig, PopOutcome};

pub struct VoiceSession {
    pipeline: DiamPipeline,
    tx_seq: u32,
    start: Instant,
    out_pkt: [u8; 80],
    out_pcm: [f32; 480],
}

impl VoiceSession {
    pub fn new() -> Result<Self, diam_audio_core::Error> {
        let cfg = PipelineConfig {
            input_sample_rate: 48_000,
            channels: 1,
            frame_ms: 10,
            bitrate_bps: 48_000,
            fixed_packet_bytes: 80,
            privacy_strict: true,
            bypass_vocal_eq: false,
        };
        Ok(Self {
            pipeline: DiamPipeline::new(cfg)?,
            tx_seq: 0,
            start: Instant::now(),
            out_pkt: [0_u8; 80],
            out_pcm: [0.0_f32; 480],
        })
    }

    /// Encodes one 10 ms capture frame (volatile-zeroizes `near_pcm` in-place)
    /// and transmits a constant 80-byte QUIC datagram via a `quinn::Connection`.
    pub fn encode_and_send_quic(
        &mut self,
        conn: &quinn::Connection,
        near_pcm: &mut [f32; 480],
        far_ref: Option<&[f32; 480]>,
    ) -> Result<(), diam_audio_core::Error> {
        let n = self
            .pipeline
            .process_encode(near_pcm, far_ref.map(|s| &s[..]), &mut self.out_pkt)?;

        // Prefix 8-byte header: seq (u32 BE) + timestamp_48k (u32 BE)
        let ts48k = self.tx_seq.wrapping_mul(480);
        let mut wire = [0_u8; 88];
        wire[0..4].copy_from_slice(&self.tx_seq.to_be_bytes());
        wire[4..8].copy_from_slice(&ts48k.to_be_bytes());
        wire[8..8 + n].copy_from_slice(&self.out_pkt[..n]);
        self.tx_seq = self.tx_seq.wrapping_add(1);

        let _ = conn.send_datagram(bytes::Bytes::copy_from_slice(&wire[..8 + n]));
        Ok(())
    }

    /// Enqueues a received QUIC datagram into the 16-slot arena JitterBuffer.
    pub fn on_quic_datagram(&mut self, wire: &[u8]) -> Result<bool, diam_audio_core::Error> {
        if wire.len() <= 8 {
            return Err(diam_audio_core::Error::InvalidArg);
        }
        let seq = u32::from_be_bytes([wire[0], wire[1], wire[2], wire[3]]);
        let ts48k = u32::from_be_bytes([wire[4], wire[5], wire[6], wire[7]]);
        let arrival_us = self.start.elapsed().as_micros() as u64;
        self.pipeline.push_jitter_packet(seq, ts48k, arrival_us, &wire[8..])
    }

    /// Pops and decodes the next 10 ms playout frame (LBRR FEC -> PLC automatic fallback)
    /// and feeds jitter queue depth into Stage 5 clock-drift compensation.
    pub fn pop_playout_frame(&mut self) -> Result<&[f32], diam_audio_core::Error> {
        let _outcome: PopOutcome = self.pipeline.pop_jitter_frame(&mut self.out_pcm)?;
        Ok(&self.out_pcm)
    }
}
```

### 1.3 Bridging Hardware SPSC Rings (`diam-audio-io`)

```rust
use diam_audio_core::arena::ArenaPool;
use diam_audio_core::spsc::SpscRingBuffer;
use diam_audio_io::{AudioDevice, AudioStreamConfig, SpscBridge};

#[cfg(target_os = "windows")]
use diam_audio_io::wasapi::WasapiDevice as PlatformAudioDevice;
#[cfg(target_os = "linux")]
use diam_audio_io::pipewire::PipeWireDevice as PlatformAudioDevice;

pub fn open_hardware_duplex() -> Result<(), Box<dyn std::error::Error>> {
    let mut cap_arena = ArenaPool::new()?;
    let (cap_prod, mut cap_cons) = SpscRingBuffer::new_in_arena(&mut cap_arena)?.split();
    let mut ren_arena = ArenaPool::new()?;
    let (mut ren_prod, ren_cons) = SpscRingBuffer::new_in_arena(&mut ren_arena)?.split();

    let cfg = AudioStreamConfig {
        sample_rate: 48_000,
        channels: 1,
        frames_per_burst: 480,
        capture_device_id: 0,
        render_device_id: 0,
        exclusive_mode: true, // Bypass OS mixer where hardware supports exclusive mode
    };

    let mut cap = PlatformAudioDevice::open(cfg, SpscBridge::capture(cap_prod))?;
    let mut ren = PlatformAudioDevice::open(cfg, SpscBridge::render(ren_cons))?;
    cap.start()?;
    ren.start()?;

    // Dedicated RT loop consumes from `cap_cons` and writes to `ren_prod`...
    let mut tmp = [0.0_f32; 480];
    let _read = cap_cons.pop_slice(&mut tmp);
    let _written = ren_prod.push_slice(&tmp);

    cap.stop()?;
    ren.stop()?;
    Ok(())
}
```

### 1.4 Bare-Metal / RTOS `#![no_std]` Integration

`diam-audio-core` and `diam-audio-codec` require zero OS threads or `std`. Pair `extern crate alloc` with an RTOS static allocator (`embedded-alloc` or fixed heap), pre-allocate `DiamPipeline::new(config)` during boot, and run `process_encode` / `process_decode` inside your DMA ISR / high-priority audio task:

```rust
#![no_std]
extern crate alloc;

use diam_audio_core::{DiamPipeline, PipelineConfig};

pub fn rtos_audio_tick(
    pipeline: &mut DiamPipeline,
    mic_frame_48k: &mut [f32; 480],
    out_pkt: &mut [u8; 80],
) -> usize {
    pipeline.process_encode(mic_frame_48k, None, out_pkt).unwrap_or(0)
}
```

---

## 2. Java 21+ Project Panama FFM (`horizon-core` / Desktop JVM)

[`DiamAudioFFM.java`](../bindings/java/com/diamtek/audio/DiamAudioFFM.java) binds `diamaudio.dll` / `libdiamaudio.so` / `libdiamaudio.dylib` via `SymbolLookup` and uses `Linker.Option.critical(true)` on `encodeFrame`, `decodeFrame`, `pushJitterPacket`, and `popJitterFrame` for zero-GC-pause execution on dedicated real-time threads.

```java
import com.diamtek.audio.DiamAudioFFM;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;

public final class VoiceCallEngine {
    public static void runLoop() throws Throwable {
        Path libPath = Path.of(System.mapLibraryName("diamaudio")); // diamaudio.dll / libdiamaudio.so

        try (var dsp = new DiamAudioFFM(libPath, 48_000, 1, 10, 48_000, 80, true);
             var rtArena = Arena.ofShared()) {

            int flags = dsp.diagFlags();
            boolean mlockActive = (flags & DiamAudioFFM.DIAM_FLAG_MLOCK_ACTIVE) != 0;
            boolean strict = (flags & DiamAudioFFM.DIAM_FLAG_PRIVACY_STRICT) != 0;

            // Pre-allocate all off-heap buffers once outside the RT audio loop
            MemorySegment nearPcm = rtArena.allocate(ValueLayout.JAVA_FLOAT, 480);
            MemorySegment farRef = rtArena.allocate(ValueLayout.JAVA_FLOAT, 480);
            MemorySegment txPacket = rtArena.allocate(80);
            MemorySegment rxPacket = rtArena.allocate(80);
            MemorySegment outPcm = rtArena.allocate(ValueLayout.JAVA_FLOAT, 480);

            int seq = 0;
            long startNs = System.nanoTime();

            // Inside dedicated high-priority audio thread (zero heap allocations):
            long writtenBytes = dsp.encodeFrame(nearPcm, farRef, 480, txPacket);
            // Send txPacket[0..writtenBytes] over QUIC datagram socket...

            // When remote datagram arrives into rxPacket:
            long arrivalUs = (System.nanoTime() - startNs) / 1_000L;
            boolean accepted = dsp.pushJitterPacket(seq, seq * 480, arrivalUs, rxPacket, 80);
            seq++;

            // Pop playout frame (zero allocations; outcome stored in pre-allocated field)
            long samplesOut = dsp.popJitterFrame(outPcm);
            int outcome = dsp.lastJitterOutcome(); // BUFFERING / DECODED / FEC / PLC
            if (samplesOut == 480 && outcome != DiamAudioFFM.DIAM_JITTER_BUFFERING) {
                // Feed outPcm to JVM audio line / OpenAL / WASAPI output...
            }

            // Clock-drift telemetry update if bridging external SPSC buffer
            dsp.reportBufferFill(960, 960);
        }
    }
}
```

---

## 3. Android / GrapheneOS Kotlin (`DiamAudio.kt` + AAudio + QUIC)

Compile `libdiamaudio.so` with `--features android-jni,io-aaudio` for `aarch64-linux-android` and package into `jniLibs/arm64-v8a/libdiamaudio.so`. [`DiamAudio.kt`](../bindings/kotlin/com/diamtek/audio/DiamAudio.kt) maps `ByteBuffer.allocateDirect` pointers straight into Rust's `ArenaPool` without copying.

```kotlin
package com.example.voice

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioDeviceCallback
import android.media.AudioDeviceInfo
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.os.Process
import com.diamtek.audio.DiamAudio
import java.nio.ByteBuffer
import java.nio.ByteOrder

class GrapheneVoiceController(private val context: Context) {
    private val audioManager = context.getSystemService(AudioManager::class.java)

    // Pre-allocate direct ByteBuffers once for zero-copy ART JNI
    private val nearPcm = DiamAudio.allocateDirectPcmBuffer(480)
    private val farRef = DiamAudio.allocateDirectPcmBuffer(480)
    private val txPacket = DiamAudio.allocateDirectPacketBuffer(80)
    private val rxPacket = DiamAudio.allocateDirectPacketBuffer(80)
    private val playoutPcm = DiamAudio.allocateDirectPcmBuffer(480)
    private val jitterMeta = ByteBuffer.allocateDirect(8).order(ByteOrder.nativeOrder())

    private var diam: DiamAudio? = null
    private var focusRequest: AudioFocusRequest? = null

    private val deviceCallback = object : AudioDeviceCallback() {
        override fun onAudioDevicesAdded(addedDevices: Array<out AudioDeviceInfo>) = updateRoutes()
        override fun onAudioDevicesRemoved(removedDevices: Array<out AudioDeviceInfo>) = updateRoutes()

        private fun updateRoutes() {
            val d = diam ?: return
            val capId = audioManager.getDevices(AudioManager.GET_DEVICES_INPUTS)
                .firstOrNull {
                    it.type == AudioDeviceInfo.TYPE_BLE_HEADSET ||
                    it.type == AudioDeviceInfo.TYPE_USB_HEADSET ||
                    it.type == AudioDeviceInfo.TYPE_WIRED_HEADSET
                }?.id ?: 0 // 0 = AAUDIO_UNSPECIFIED

            val renId = audioManager.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
                .firstOrNull {
                    it.type == AudioDeviceInfo.TYPE_BLE_HEADSET ||
                    it.type == AudioDeviceInfo.TYPE_USB_HEADSET ||
                    it.type == AudioDeviceInfo.TYPE_BUILTIN_EARPIECE ||
                    it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER
                }?.id ?: 0

            // Hot-swaps route metadata without resetting DSP/AEC/NS/crypto state
            d.setAudioRouteDeviceIds(capId, renId)
        }
    }

    fun startInForegroundCallService() {
        val attrs = AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION)
            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
            .build()
        val req = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT)
            .setAudioAttributes(attrs)
            .build()
        audioManager.requestAudioFocus(req)
        focusRequest = req

        audioManager.mode = AudioManager.MODE_IN_COMMUNICATION
        diam = DiamAudio(
            sampleRate = 48_000,
            channels = 1,
            frameMs = 10,
            bitrateBps = 48_000,
            fixedPacketBytes = 80,
            privacyStrict = true,
        )
        audioManager.registerAudioDeviceCallback(deviceCallback, null)
    }

    fun audioThreadIteration(seq: Int, arrivalUs: Long, sendQuic: (ByteBuffer, Int) -> Unit) {
        Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
        val d = diam ?: return

        // 1. Capture -> DSP -> Constant 80-byte packet (nearPcm volatile-zeroized on return)
        val written = d.encodeFrame(nearPcm, farRef, 480, txPacket)
        sendQuic(txPacket, written)

        // 2. Receive QUIC packet -> Arena JitterBuffer -> LBRR FEC / PLC decode
        d.pushJitterPacket(seq, seq * 480, arrivalUs, rxPacket, 80)
        val decodedSamples = d.popJitterFrame(playoutPcm, jitterMeta)
        val outcome = jitterMeta.getInt(0)
        if (decodedSamples == 480 && outcome != DiamAudio.JITTER_BUFFERING) {
            // Write playoutPcm to AAudio (AAUDIO_PERFORMANCE_MODE_LOW_LATENCY) or AudioTrack
        }
    }

    fun stop() {
        audioManager.unregisterAudioDeviceCallback(deviceCallback)
        focusRequest?.let { audioManager.abandonAudioFocusRequest(it) }
        audioManager.mode = AudioManager.MODE_NORMAL
        diam?.close()
        diam = null
    }
}
```

---

## 4. C11 / C++ Native Integration (`include/diamaudio.h`)

### 4.1 CMake Linking

```cmake
add_library(diamaudio SHARED IMPORTED)
set_target_properties(diamaudio PROPERTIES
    IMPORTED_LOCATION "${CMAKE_SOURCE_DIR}/lib/diamaudio.dll"       # or libdiamaudio.so
    IMPORTED_IMPLIB   "${CMAKE_SOURCE_DIR}/lib/diamaudio.dll.lib"   # Windows MSVC
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/include"
)

add_executable(voice_app main.c)
target_link_libraries(voice_app PRIVATE diamaudio)
```

### 4.2 C11 Pipeline Lifecycle, Jitter Buffer & Real-Time Thread Setup

```c
#include "diamaudio.h"
#include <stdio.h>
#include <stdlib.h>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
static void set_rt_audio_priority(void) {
    struct sched_param sp = { .sched_priority = 50 };
    pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
}
#endif

int main(void) {
    if (diam_abi_version() != DIAM_AUDIO_ABI_VERSION) {
        fprintf(stderr, "ABI mismatch: 0x%08x\n", diam_abi_version());
        return 1;
    }

    DiamPipeline* pipeline = NULL;
    DiamStatus st = diam_pipeline_create(
        DIAM_AUDIO_ABI_VERSION, 48000, 1, 10, 48000, 80, 1, &pipeline
    );
    if (st != DIAM_OK || !pipeline) {
        fprintf(stderr, "diam_pipeline_create failed: %d\n", (int)st);
        return 1;
    }

    uint32_t flags = diam_pipeline_diag_flags(pipeline);
    printf("diag_flags=0x%08x strict=%d\n", flags, (flags & DIAM_FLAG_PRIVACY_STRICT) != 0);

    float near_pcm[480] = {0};
    float far_ref[480] = {0};
    uint8_t packet[80] = {0};
    size_t written = 0;

    st = diam_pipeline_process_encode(pipeline, near_pcm, far_ref, 480, packet, sizeof(packet), &written);
    if (st == DIAM_OK) {
        uint8_t accepted = 0;
        diam_pipeline_push_jitter_packet(pipeline, 0, 0, 10000, packet, written, &accepted);

        float out_pcm[480] = {0};
        size_t samples = 0;
        uint32_t outcome = DIAM_JITTER_BUFFERING;
        diam_pipeline_pop_jitter_frame(pipeline, out_pcm, 480, &samples, &outcome);
    }

    diam_pipeline_set_audio_route_device_ids(pipeline, 0, 0);
    diam_pipeline_destroy(pipeline);
    return 0;
}
```

---

## 5. CLI & Automated Privacy Verification (`diam-audio`)

```bash
# 1. Inspect SIMD ISA, arena mlock status, and ABI version
diam-audio inspect

# 2. Record WAV locally or test full-duplex microphone loopback (with --record-out)
diam-audio live --loopback --sample-rate 48000 --frame-ms 10 --pad-bytes 80 --duration-secs 10 --record-out loopback_test.wav

# 3. Encode WAV to fixed-packet .dopus stream
diam-audio process --input loopback_test.wav --out stream.dopus --frame-ms 10 --bitrate 48000 --pad-bytes 80 --privacy-strict

# 4. CI Privacy Gate (exits non-zero if stddev(packet_len) != 0 or >= -65 dB ultrasonic energy > 20.5 kHz)
diam-audio verify-privacy --input stream.dopus --expected-packet-bytes 80

# 5. Live duplex peer test over UDP
diam-audio live --udp-peer 192.168.1.20:5005 --bind 0.0.0.0:5004 --pad-bytes 80
```