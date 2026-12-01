#![deny(unsafe_code)]

//! Optional low-latency OS audio backends for `diam-audio-core`.
//!
//! All real-time audio callbacks operate without heap allocations or locks,
//! transferring `f32` PCM samples directly into [`diam_audio_core::spsc`]
//! ring buffers and immediately volatile-zeroizing capture buffers after
//! consumption.

use diam_audio_core::spsc::{SpscConsumer, SpscProducer};
use diam_audio_core::{Error as CoreError, SUPPORTED_SAMPLE_RATES};
use thiserror::Error;
use zeroize::Zeroize;

#[cfg(feature = "io-aaudio")]
pub mod aaudio;

#[cfg(feature = "io-wasapi")]
pub mod wasapi;

#[cfg(feature = "io-pipewire")]
pub mod pipewire;

/// Default hardware sample rate (`48,000 Hz`).
pub const DEFAULT_SAMPLE_RATE: u32 = 48_000;

/// Default hardware burst size (`10 ms` @ `48,000 Hz` = `480` frames).
pub const DEFAULT_FRAMES_PER_BURST: u32 = 480;

/// Maximum supported burst frames per hardware callback.
pub const MAX_FRAMES_PER_BURST: u32 = 4096;

/// Errors returned by OS audio backend initialization and stream control.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum IoError {
    #[error("invalid audio stream configuration: {0}")]
    InvalidConfig(&'static str),
    #[error("unsupported platform for audio backend: {0}")]
    UnsupportedPlatform(&'static str),
    #[error("failed to load native audio library: {0}")]
    LibraryLoadFailed(&'static str),
    #[error("missing native audio symbol: {0}")]
    SymbolNotFound(&'static str),
    #[error("native audio device open failed (status {0})")]
    DeviceOpenFailed(i32),
    #[error("native audio stream initialization failed (status {0})")]
    StreamInitFailed(i32),
    #[error("native audio stream I/O failed (status {0})")]
    StreamIoFailed(i32),
    #[error("audio stream is already running")]
    AlreadyRunning,
    #[error("audio stream is not running")]
    NotRunning,
    #[error("core audio error: {0}")]
    CoreError(CoreError),
}

impl From<CoreError> for IoError {
    #[inline]
    fn from(err: CoreError) -> Self {
        Self::CoreError(err)
    }
}

/// Direction of an audio hardware stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioDirection {
    Capture,
    Render,
}

/// Configuration for opening a low-latency OS audio stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioStreamConfig {
    pub sample_rate: u32,
    pub channels: u32,
    pub frames_per_burst: u32,
    /// Android/AAudio or OS capture hardware device ID (`0` = system default / `AAUDIO_UNSPECIFIED`).
    pub capture_device_id: i32,
    /// Android/AAudio or OS render hardware device ID (`0` = system default / `AAUDIO_UNSPECIFIED`).
    pub render_device_id: i32,
    /// Request hardware exclusive stream mode (`AUDCLNT_SHAREMODE_EXCLUSIVE` / `AAUDIO_SHARING_MODE_EXCLUSIVE`)
    /// to bypass OS software audio mixers when available.
    pub exclusive_mode: bool,
}

impl Default for AudioStreamConfig {
    fn default() -> Self {
        Self {
            sample_rate: DEFAULT_SAMPLE_RATE,
            channels: 1,
            frames_per_burst: DEFAULT_FRAMES_PER_BURST,
            capture_device_id: 0,
            render_device_id: 0,
            exclusive_mode: false,
        }
    }
}

impl AudioStreamConfig {
    /// Validates stream configuration parameters without allocating memory.
    pub fn validate(&self) -> Result<(), IoError> {
        if !SUPPORTED_SAMPLE_RATES.contains(&self.sample_rate) {
            return Err(IoError::InvalidConfig("unsupported sample rate"));
        }
        if self.channels != 1 && self.channels != 2 {
            return Err(IoError::InvalidConfig("channels must be 1 or 2"));
        }
        if self.frames_per_burst == 0 || self.frames_per_burst > MAX_FRAMES_PER_BURST {
            return Err(IoError::InvalidConfig(
                "frames_per_burst must be in 1..=4096",
            ));
        }
        let samples = self
            .frames_per_burst
            .checked_mul(self.channels)
            .ok_or(IoError::InvalidConfig("burst sample count overflow"))?;
        if samples > MAX_FRAMES_PER_BURST {
            return Err(IoError::InvalidConfig(
                "frames_per_burst * channels must not exceed 4096",
            ));
        }
        Ok(())
    }

    /// Returns total interleaved `f32` samples per hardware burst (`frames * channels`).
    #[inline]
    pub const fn samples_per_burst(&self) -> usize {
        (self.frames_per_burst as usize) * (self.channels as usize)
    }
}

/// Common control interface implemented by all OS audio backends.
pub trait AudioDevice {
    /// Starts the real-time hardware audio stream.
    fn start(&mut self) -> Result<(), IoError>;

    /// Stops the real-time hardware audio stream.
    fn stop(&mut self) -> Result<(), IoError>;

    /// Returns `true` if the audio stream is currently active.
    fn is_running(&self) -> bool;

    /// Returns the actual hardware-negotiated sample rate in Hz.
    fn actual_sample_rate(&self) -> u32;

    /// Returns the actual hardware-negotiated frames per burst.
    fn actual_frames_per_burst(&self) -> u32;

    /// Returns `true` if the audio device has been disconnected or needs hot-swap recovery.
    fn needs_recovery(&self) -> bool {
        false
    }

    /// Rebinds the stream to a fresh hardware endpoint while preserving the `SpscBridge`.
    fn recover(&mut self) -> Result<(), IoError> {
        Ok(())
    }

    /// Returns the number of successful hot-swap recoveries performed on this device.
    fn recovery_count(&self) -> u32 {
        0
    }
}

/// Immediately overwrites `buf` with `0.0_f32` using volatile writes via [`Zeroize`].
#[inline]
pub fn zeroize_f32_slice(buf: &mut [f32]) {
    buf.zeroize();
}

/// Pushes captured hardware samples into `producer` and immediately volatile-zeroizes
/// `hw_capture` before returning. Zero allocations, zero locks.
#[inline]
pub fn push_capture_and_zeroize(producer: &mut SpscProducer, hw_capture: &mut [f32]) -> usize {
    let written = producer.push_slice(hw_capture);
    zeroize_f32_slice(hw_capture);
    written
}

/// Pops render samples from `consumer` into `hw_render` and zero-fills any remaining
/// underrun tail via [`zeroize_f32_slice`]. Zero allocations, zero locks.
#[inline]
pub fn pop_render_or_silence(consumer: &mut SpscConsumer, hw_render: &mut [f32]) -> usize {
    let read = consumer.pop_slice(hw_render);
    if read < hw_render.len() {
        zeroize_f32_slice(&mut hw_render[read..]);
    }
    read
}

/// Zero-allocation, lock-free bridge connecting an OS audio hardware callback to
/// an [`SpscProducer`] (capture) or [`SpscConsumer`] (render).
#[derive(Debug)]
pub enum SpscBridge {
    Capture {
        producer: SpscProducer,
        overrun_samples: u64,
    },
    Render {
        consumer: SpscConsumer,
        underrun_samples: u64,
    },
}

impl SpscBridge {
    /// Creates a capture bridge writing hardware samples into `producer`.
    #[inline]
    pub fn capture(producer: SpscProducer) -> Self {
        Self::Capture {
            producer,
            overrun_samples: 0,
        }
    }

    /// Creates a render bridge reading playback samples from `consumer`.
    #[inline]
    pub fn render(consumer: SpscConsumer) -> Self {
        Self::Render {
            consumer,
            underrun_samples: 0,
        }
    }

    /// Returns the stream direction of this bridge.
    #[inline]
    pub const fn direction(&self) -> AudioDirection {
        match self {
            Self::Capture { .. } => AudioDirection::Capture,
            Self::Render { .. } => AudioDirection::Render,
        }
    }

    /// Transfers captured OS DMA/hardware samples into the SPSC ring buffer and
    /// immediately volatile-zeroizes `hw_capture`.
    ///
    /// If called on a render bridge, `hw_capture` is still zeroized and `0` is returned.
    #[inline]
    pub fn on_capture_buffer(&mut self, hw_capture: &mut [f32]) -> usize {
        match self {
            Self::Capture {
                producer,
                overrun_samples,
            } => {
                let written = push_capture_and_zeroize(producer, hw_capture);
                let dropped = hw_capture.len().saturating_sub(written) as u64;
                *overrun_samples = overrun_samples.saturating_add(dropped);
                written
            }
            Self::Render { .. } => {
                zeroize_f32_slice(hw_capture);
                0
            }
        }
    }

    /// Reads playback samples from the SPSC ring buffer into `hw_render`, filling
    /// any underrun tail with `0.0_f32`.
    ///
    /// If called on a capture bridge, `hw_render` is zeroized and `0` is returned.
    #[inline]
    pub fn on_render_buffer(&mut self, hw_render: &mut [f32]) -> usize {
        match self {
            Self::Render {
                consumer,
                underrun_samples,
            } => {
                let read = pop_render_or_silence(consumer, hw_render);
                let missed = hw_render.len().saturating_sub(read) as u64;
                *underrun_samples = underrun_samples.saturating_add(missed);
                read
            }
            Self::Capture { .. } => {
                zeroize_f32_slice(hw_render);
                0
            }
        }
    }

    /// Returns total capture samples dropped due to a full SPSC ring buffer.
    #[inline]
    pub const fn overrun_samples(&self) -> u64 {
        match self {
            Self::Capture {
                overrun_samples, ..
            } => *overrun_samples,
            Self::Render { .. } => 0,
        }
    }

    /// Returns total render samples zero-filled due to an empty SPSC ring buffer.
    #[inline]
    pub const fn underrun_samples(&self) -> u64 {
        match self {
            Self::Render {
                underrun_samples, ..
            } => *underrun_samples,
            Self::Capture { .. } => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use diam_audio_core::arena::ArenaPool;
    use diam_audio_core::spsc::SpscRingBuffer;

    #[test]
    fn config_validation_accepts_defaults_and_rejects_invalid() {
        let default_cfg = AudioStreamConfig::default();
        assert_eq!(default_cfg.sample_rate, 48_000);
        assert_eq!(default_cfg.channels, 1);
        assert_eq!(default_cfg.frames_per_burst, 480);
        assert_eq!(default_cfg.samples_per_burst(), 480);
        assert_eq!(default_cfg.validate(), Ok(()));

        let stereo_cfg = AudioStreamConfig {
            sample_rate: 48_000,
            channels: 2,
            frames_per_burst: 480,
            ..Default::default()
        };
        assert_eq!(stereo_cfg.samples_per_burst(), 960);
        assert_eq!(stereo_cfg.validate(), Ok(()));

        let bad_rate = AudioStreamConfig {
            sample_rate: 44_101,
            ..default_cfg
        };
        assert!(matches!(
            bad_rate.validate(),
            Err(IoError::InvalidConfig(_))
        ));

        let bad_channels = AudioStreamConfig {
            channels: 3,
            ..default_cfg
        };
        assert!(matches!(
            bad_channels.validate(),
            Err(IoError::InvalidConfig(_))
        ));

        let zero_burst = AudioStreamConfig {
            frames_per_burst: 0,
            ..default_cfg
        };
        assert!(matches!(
            zero_burst.validate(),
            Err(IoError::InvalidConfig(_))
        ));

        let huge_burst = AudioStreamConfig {
            channels: 2,
            frames_per_burst: 2049,
            ..default_cfg
        };
        assert!(matches!(
            huge_burst.validate(),
            Err(IoError::InvalidConfig(_))
        ));
    }

    #[test]
    fn spsc_bridge_capture_pushes_and_immediately_zeroizes_hw_buffer() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (prod, mut cons) = SpscRingBuffer::new_in_arena(&mut arena)
            .expect("SpscRingBuffer failed")
            .split();

        let mut bridge = SpscBridge::capture(prod);
        assert_eq!(bridge.direction(), AudioDirection::Capture);

        let mut hw_dma = vec![0.0_f32; 480];
        for (i, s) in hw_dma.iter_mut().enumerate() {
            *s = (i as f32) * 0.001 + 0.1;
        }
        let expected = hw_dma.clone();

        let pushed = bridge.on_capture_buffer(&mut hw_dma);
        assert_eq!(pushed, 480);
        assert_eq!(bridge.overrun_samples(), 0);
        assert!(
            hw_dma.iter().all(|&s| s.to_bits() == 0),
            "hardware capture buffer must be volatile-zeroized immediately after read"
        );

        let mut read_back = vec![0.0_f32; 480];
        assert_eq!(cons.pop_slice(&mut read_back), 480);
        assert_eq!(read_back, expected);
    }

    #[test]
    fn spsc_bridge_render_pops_and_silences_underrun_tail() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (mut prod, cons) = SpscRingBuffer::new_in_arena(&mut arena)
            .expect("SpscRingBuffer failed")
            .split();

        let input = [0.25_f32, -0.5, 0.75, -0.125];
        assert_eq!(prod.push_slice(&input), 4);

        let mut bridge = SpscBridge::render(cons);
        assert_eq!(bridge.direction(), AudioDirection::Render);

        let mut hw_out = [9.9_f32; 8];
        let popped = bridge.on_render_buffer(&mut hw_out);
        assert_eq!(popped, 4);
        assert_eq!(bridge.underrun_samples(), 4);
        assert_eq!(&hw_out[..4], &input);
        assert!(hw_out[4..].iter().all(|&s| s.to_bits() == 0));
    }

    #[test]
    fn spsc_bridge_tracks_capture_overruns_and_still_zeroizes_full_slice() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (prod, _cons) = SpscRingBuffer::with_capacity_in_arena(&mut arena, 8)
            .expect("SpscRingBuffer failed")
            .split();

        let mut bridge = SpscBridge::capture(prod);
        let mut hw_dma = [0.42_f32; 12];
        let written = bridge.on_capture_buffer(&mut hw_dma);
        assert_eq!(written, 8);
        assert_eq!(bridge.overrun_samples(), 4);
        assert!(hw_dma.iter().all(|&s| s.to_bits() == 0));
    }

    #[test]
    fn zeroize_f32_slice_scrubs_non_zero_bits() {
        let mut buf = [1.0_f32, -1.0, f32::MIN_POSITIVE, 42.125];
        zeroize_f32_slice(&mut buf);
        assert!(buf.iter().all(|&x| x.to_bits() == 0));
    }
}
