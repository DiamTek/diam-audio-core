#![allow(unsafe_code)]

//! Windows WASAPI low-latency audio backend using `windows-sys`.
//!
//! Uses `IAudioClient3::InitializeSharedAudioStream` targeting the hardware's
//! fundamental periodicity (`480` frames @ `48 kHz`) with event-driven
//! `WaitForSingleObject` wakeups on an MMCSS `"Pro Audio"` thread. Capture
//! packet buffers are immediately volatile-zeroized before `ReleaseBuffer`.

use crate::{AudioDevice, AudioStreamConfig, IoError, SpscBridge};

/// WASAPI HRESULT indicating the audio endpoint device was invalidated / disconnected.
pub const AUDCLNT_E_DEVICE_INVALIDATED: i32 = -2004287484; // 0x8889_0004_u32 as i32

/// WASAPI HRESULT indicating the Windows Audio service is not running.
pub const AUDCLNT_E_SERVICE_NOT_RUNNING: i32 = -2004287472; // 0x8889_0010_u32 as i32

/// Selects the closest valid WASAPI shared-mode engine period in frames.
///
/// Rounds `target_frames` toward the nearest multiple of `fundamental_frames`
/// clamped within `[min_frames, max_frames]`.
#[inline]
pub fn choose_wasapi_period(
    target_frames: u32,
    fundamental_frames: u32,
    min_frames: u32,
    max_frames: u32,
) -> u32 {
    if min_frames == 0 || max_frames < min_frames {
        return target_frames.max(1);
    }
    if fundamental_frames == 0 {
        return target_frames.clamp(min_frames, max_frames);
    }
    let clamped = target_frames.clamp(min_frames, max_frames);
    let remainder = clamped % fundamental_frames;
    let rounded = if remainder == 0 {
        clamped
    } else if remainder * 2 >= fundamental_frames {
        clamped.saturating_add(fundamental_frames - remainder)
    } else {
        clamped.saturating_sub(remainder)
    };
    rounded.clamp(min_frames, max_frames)
}

/// WASAPI shared-mode constant (`AUDCLNT_SHAREMODE_SHARED = 0`).
pub const WASAPI_SHAREMODE_SHARED: i32 = 0;

/// WASAPI exclusive-mode constant (`AUDCLNT_SHAREMODE_EXCLUSIVE = 1`).
pub const WASAPI_SHAREMODE_EXCLUSIVE: i32 = 1;

/// Selects the WASAPI `AUDCLNT_SHAREMODE` requested by `exclusive_mode`.
#[inline]
pub const fn select_wasapi_share_mode(exclusive_mode: bool) -> i32 {
    if exclusive_mode {
        WASAPI_SHAREMODE_EXCLUSIVE
    } else {
        WASAPI_SHAREMODE_SHARED
    }
}

/// Computes the 100-nanosecond exclusive-mode period clamped to `min_period_hns`.
#[inline]
pub fn choose_wasapi_exclusive_period_hns(
    sample_rate: u32,
    frames_per_burst: u32,
    min_period_hns: i64,
) -> i64 {
    let rate = (sample_rate.max(1)) as i64;
    let requested_hns = ((frames_per_burst as i64) * 10_000_000) / rate;
    requested_hns.max(min_period_hns).max(1)
}

/// Hardware endpoint format discovered via `IAudioClient::GetMixFormat`.
#[cfg(any(target_os = "windows", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HwFormat {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub is_float: bool,
}

#[cfg(any(target_os = "windows", test))]
impl HwFormat {
    /// Returns a concise human-readable label (e.g. `48000 Hz 2ch f32`).
    pub fn label(&self) -> String {
        let fmt = if self.is_float {
            "f32"
        } else if self.bits_per_sample == 16 {
            "i16"
        } else {
            "pcm"
        };
        format!("{} Hz {}ch {}", self.sample_rate, self.channels, fmt)
    }
}

/// Zero-allocation 4-point cubic Hermite (Catmull-Rom) interpolator state for up to 2 channels.
#[cfg(any(target_os = "windows", test))]
#[derive(Debug, Clone)]
pub(crate) struct WasapiStreamAdapter {
    hw_format: HwFormat,
    cfg_rate: u32,
    cfg_channels: usize,
    /// 4-sample history ring `[ch][0..4]` for Catmull-Rom interpolation.
    hist: [[f32; 4]; 2],
    phase: f64,
    primed: bool,
    /// Inline zero-alloc scratch buffer (max 1024 stereo frames = 2048 samples).
    scratch: [f32; 2048],
}

#[cfg(any(target_os = "windows", test))]
impl WasapiStreamAdapter {
    pub(crate) fn new(hw_format: HwFormat, cfg_rate: u32, cfg_channels: u16) -> Self {
        Self {
            hw_format,
            cfg_rate: cfg_rate.max(1),
            cfg_channels: (cfg_channels as usize).clamp(1, 2),
            hist: [[0.0_f32; 4]; 2],
            phase: 0.0,
            primed: false,
            scratch: [0.0_f32; 2048],
        }
    }

    #[inline]
    fn hermite4(y0: f32, y1: f32, y2: f32, y3: f32, mu: f32) -> f32 {
        let a0 = -0.5_f32 * y0 + 1.5_f32 * y1 - 1.5_f32 * y2 + 0.5_f32 * y3;
        let a1 = y0 - 2.5_f32 * y1 + 2.0_f32 * y2 - 0.5_f32 * y3;
        let a2 = -0.5_f32 * y0 + 0.5_f32 * y2;
        let a3 = y1;
        ((a0 * mu + a1) * mu + a2) * mu + a3
    }

    #[inline]
    fn push_hist(&mut self, frame: [f32; 2]) {
        for ch in 0..self.cfg_channels {
            self.hist[ch][0] = self.hist[ch][1];
            self.hist[ch][1] = self.hist[ch][2];
            self.hist[ch][2] = self.hist[ch][3];
            self.hist[ch][3] = frame[ch];
        }
    }

    #[inline]
    fn read_hw_sample(raw: &[u8], idx: usize, bits: u16, is_float: bool) -> f32 {
        if is_float && bits == 32 {
            let off = idx * 4;
            let s = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            if s.is_finite() { s } else { 0.0 }
        } else if !is_float && bits == 16 {
            let off = idx * 2;
            let s = i16::from_le_bytes([raw[off], raw[off + 1]]);
            (s as f32) / 32768.0_f32
        } else if !is_float && bits == 32 {
            let off = idx * 4;
            let s = i32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            (s as f32) / 2_147_483_648.0_f32
        } else {
            0.0
        }
    }

    #[inline]
    fn write_hw_sample(raw: &mut [u8], idx: usize, val: f32, bits: u16, is_float: bool) {
        let clamped = val.clamp(-1.0_f32, 1.0_f32);
        if is_float && bits == 32 {
            let off = idx * 4;
            let bytes = clamped.to_le_bytes();
            raw[off..off + 4].copy_from_slice(&bytes);
        } else if !is_float && bits == 16 {
            let off = idx * 2;
            let q = (clamped * 32767.0_f32).round() as i16;
            raw[off..off + 2].copy_from_slice(&q.to_le_bytes());
        } else if !is_float && bits == 32 {
            let off = idx * 4;
            let q = (clamped as f64 * 2_147_483_647.0_f64).round() as i32;
            raw[off..off + 4].copy_from_slice(&q.to_le_bytes());
        }
    }

    #[inline]
    fn downmix_frame(&self, raw: &[u8], frame_idx: usize) -> [f32; 2] {
        let hw_ch = (self.hw_format.channels as usize).max(1);
        let base = frame_idx * hw_ch;
        let bits = self.hw_format.bits_per_sample;
        let is_float = self.hw_format.is_float;
        if self.cfg_channels == 1 {
            let mut sum = 0.0_f32;
            for c in 0..hw_ch {
                sum += Self::read_hw_sample(raw, base + c, bits, is_float);
            }
            [sum / (hw_ch as f32), 0.0]
        } else if hw_ch == 1 {
            let m = Self::read_hw_sample(raw, base, bits, is_float);
            [m, m]
        } else {
            let l = Self::read_hw_sample(raw, base, bits, is_float);
            let r = Self::read_hw_sample(raw, base + 1, bits, is_float);
            [l, r]
        }
    }

    /// Processes raw WASAPI capture DMA bytes into `bridge` (downmixing + resampling if needed)
    /// and immediately volatile-zeroizes `raw_dma` and internal scratch.
    pub(crate) fn process_capture_bytes(
        &mut self,
        bridge: &mut SpscBridge,
        raw_dma: &mut [u8],
        num_frames: usize,
        is_silent: bool,
    ) -> usize {
        if num_frames == 0 {
            return 0;
        }
        let hw_ch = (self.hw_format.channels as usize).max(1);
        let bytes_per_sample = ((self.hw_format.bits_per_sample as usize) / 8).max(1);
        let expected_bytes = num_frames
            .saturating_mul(hw_ch)
            .saturating_mul(bytes_per_sample);
        if raw_dma.len() < expected_bytes {
            return 0;
        }

        if is_silent {
            for b in raw_dma[..expected_bytes].iter_mut() {
                // SAFETY: `b` is a valid mutable byte in `raw_dma`.
                unsafe { core::ptr::write_volatile(b, 0) };
            }
        }

        let mut total_pushed = 0usize;
        let direct_rate = self.hw_format.sample_rate == self.cfg_rate;
        let mut out_len = 0usize;
        let max_out_frames = self.scratch.len() / self.cfg_channels;

        if direct_rate {
            for f in 0..num_frames {
                let down = if is_silent {
                    [0.0_f32; 2]
                } else {
                    self.downmix_frame(raw_dma, f)
                };
                for ch in 0..self.cfg_channels {
                    self.scratch[out_len * self.cfg_channels + ch] = down[ch];
                }
                out_len += 1;
                if out_len == max_out_frames {
                    total_pushed +=
                        bridge.on_capture_buffer(&mut self.scratch[..out_len * self.cfg_channels]);
                    out_len = 0;
                }
            }
        } else {
            let step = (self.hw_format.sample_rate as f64) / (self.cfg_rate as f64);
            for f in 0..num_frames {
                let down = if is_silent {
                    [0.0_f32; 2]
                } else {
                    self.downmix_frame(raw_dma, f)
                };
                self.push_hist(down);
                if !self.primed {
                    self.primed = true;
                    continue;
                }
                while self.phase < 1.0 {
                    let mu = self.phase as f32;
                    for ch in 0..self.cfg_channels {
                        let y = Self::hermite4(
                            self.hist[ch][0],
                            self.hist[ch][1],
                            self.hist[ch][2],
                            self.hist[ch][3],
                            mu,
                        );
                        self.scratch[out_len * self.cfg_channels + ch] = y;
                    }
                    out_len += 1;
                    if out_len == max_out_frames {
                        total_pushed += bridge
                            .on_capture_buffer(&mut self.scratch[..out_len * self.cfg_channels]);
                        out_len = 0;
                    }
                    self.phase += step;
                }
                self.phase -= 1.0;
            }
        }

        if out_len > 0 {
            total_pushed +=
                bridge.on_capture_buffer(&mut self.scratch[..out_len * self.cfg_channels]);
        }

        // Immediately volatile-zeroize raw DMA buffer before ReleaseBuffer.
        for b in raw_dma[..expected_bytes].iter_mut() {
            // SAFETY: `b` is a valid mutable byte in `raw_dma`.
            unsafe { core::ptr::write_volatile(b, 0) };
        }
        crate::zeroize_f32_slice(&mut self.scratch);
        total_pushed
    }

    /// Populates raw WASAPI render DMA bytes from `bridge` (resampling + upmixing if needed).
    pub(crate) fn process_render_bytes(
        &mut self,
        bridge: &mut SpscBridge,
        raw_dma: &mut [u8],
        frames_avail: usize,
    ) -> usize {
        if frames_avail == 0 {
            return 0;
        }
        let hw_ch = (self.hw_format.channels as usize).max(1);
        let bytes_per_sample = ((self.hw_format.bits_per_sample as usize) / 8).max(1);
        let expected_bytes = frames_avail
            .saturating_mul(hw_ch)
            .saturating_mul(bytes_per_sample);
        if raw_dma.len() < expected_bytes {
            return 0;
        }

        let bits = self.hw_format.bits_per_sample;
        let is_float = self.hw_format.is_float;
        let mut total_popped = 0usize;

        if self.hw_format.sample_rate == self.cfg_rate {
            let chunk_frames = frames_avail.min(self.scratch.len() / self.cfg_channels);
            let mut done = 0usize;
            while done < frames_avail {
                let take = (frames_avail - done).min(chunk_frames);
                let n_samples = take * self.cfg_channels;
                total_popped += bridge.on_render_buffer(&mut self.scratch[..n_samples]);
                for f in 0..take {
                    let out_f = done + f;
                    let base = out_f * hw_ch;
                    let l = self.scratch[f * self.cfg_channels];
                    let r = if self.cfg_channels == 2 {
                        self.scratch[f * self.cfg_channels + 1]
                    } else {
                        l
                    };
                    for c in 0..hw_ch {
                        let v = if c == 0 {
                            l
                        } else if c == 1 {
                            r
                        } else {
                            0.0
                        };
                        Self::write_hw_sample(raw_dma, base + c, v, bits, is_float);
                    }
                }
                done += take;
            }
        } else {
            let step = (self.cfg_rate as f64) / (self.hw_format.sample_rate as f64);
            for out_f in 0..frames_avail {
                while !self.primed || self.phase >= 1.0 {
                    let mut one = [0.0_f32; 2];
                    total_popped += bridge.on_render_buffer(&mut one[..self.cfg_channels]);
                    self.push_hist(one);
                    if !self.primed {
                        self.primed = true;
                    } else {
                        self.phase -= 1.0;
                    }
                }
                let mu = self.phase as f32;
                let l = Self::hermite4(
                    self.hist[0][0],
                    self.hist[0][1],
                    self.hist[0][2],
                    self.hist[0][3],
                    mu,
                );
                let r = if self.cfg_channels == 2 {
                    Self::hermite4(
                        self.hist[1][0],
                        self.hist[1][1],
                        self.hist[1][2],
                        self.hist[1][3],
                        mu,
                    )
                } else {
                    l
                };
                let base = out_f * hw_ch;
                for c in 0..hw_ch {
                    let v = if c == 0 {
                        l
                    } else if c == 1 {
                        r
                    } else {
                        0.0
                    };
                    Self::write_hw_sample(raw_dma, base + c, v, bits, is_float);
                }
                self.phase += step;
            }
        }

        crate::zeroize_f32_slice(&mut self.scratch);
        total_popped
    }
}

/// Transfers a WASAPI capture packet into `bridge` and immediately scrubs the
/// OS packet slice before `ReleaseBuffer`.
#[cfg(test)]
#[inline]
pub(crate) fn process_wasapi_capture_packet(
    bridge: &mut SpscBridge,
    packet: &mut [f32],
    is_silent: bool,
) -> usize {
    if is_silent {
        crate::zeroize_f32_slice(packet);
    }
    bridge.on_capture_buffer(packet)
}

/// Populates a WASAPI render packet from `bridge` (filling underruns with silence).
#[cfg(test)]
#[inline]
pub(crate) fn process_wasapi_render_packet(bridge: &mut SpscBridge, packet: &mut [f32]) -> usize {
    bridge.on_render_buffer(packet)
}

#[cfg(target_os = "windows")]
mod platform {
    use super::*;
    use crate::AudioDirection;
    use core::ffi::c_void;
    use core::mem::size_of;
    use core::ptr::{null, null_mut};
    use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::thread::JoinHandle;
    use windows_sys::Win32::Foundation::{
        CloseHandle, HANDLE, RPC_E_CHANGED_MODE, S_FALSE, S_OK, WAIT_OBJECT_0,
    };
    use windows_sys::Win32::Media::Audio::{
        AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE, AUDCLNT_SHAREMODE_EXCLUSIVE,
        AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM,
        AUDCLNT_STREAMFLAGS_EVENTCALLBACK, AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
        AUDCLNT_STREAMOPTIONS_RAW, AUDIO_STREAM_CATEGORY, AudioCategory_Communications,
        AudioClientProperties, EDataFlow, ERole, MMDeviceEnumerator, WAVEFORMATEX,
        WAVEFORMATEXTENSIBLE, WAVEFORMATEXTENSIBLE_0, eCapture, eCommunications, eConsole, eRender,
    };
    use windows_sys::Win32::System::Com::{
        CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
        CoUninitialize,
    };
    use windows_sys::Win32::System::Threading::{
        AvRevertMmThreadCharacteristics, AvSetMmThreadCharacteristicsW, CreateEventW, SetEvent,
        WaitForSingleObject,
    };
    use windows_sys::core::{BOOL, GUID, HRESULT};

    const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
    const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
    const AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED: HRESULT = 0x8889_0019_u32 as i32;
    const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
    const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: GUID =
        GUID::from_u128(0x00000003_0000_0010_8000_00aa00389b71);
    pub(super) const IID_IUNKNOWN: GUID = GUID::from_u128(0x00000000_0000_0000_c000_000000000046);
    pub(super) const IID_IMMNOTIFICATION_CLIENT: GUID =
        GUID::from_u128(0x7991eec9_7e89_4d85_8390_6c703cec60c0);
    const IID_IMMDEVICE_ENUMERATOR: GUID = GUID::from_u128(0xa95664d2_9614_4f35_a746_de8db63617e6);
    pub(super) const IID_IAUDIO_CLIENT3: GUID =
        GUID::from_u128(0x7ed4ee07_8e67_4cd4_8c1a_2b7a5987ad42);
    const IID_IAUDIO_CAPTURE_CLIENT: GUID = GUID::from_u128(0xc8adbd64_e71e_48a0_a4de_185c395cd317);
    const IID_IAUDIO_RENDER_CLIENT: GUID = GUID::from_u128(0xf294acfc_3146_4483_a7bf_addca7c260e2);

    #[inline]
    fn guid_eq(a: &GUID, b: &GUID) -> bool {
        a.data1 == b.data1 && a.data2 == b.data2 && a.data3 == b.data3 && a.data4 == b.data4
    }

    #[inline]
    fn is_device_lost_hr(hr: HRESULT) -> bool {
        hr == AUDCLNT_E_DEVICE_INVALIDATED || hr == AUDCLNT_E_SERVICE_NOT_RUNNING
    }

    #[repr(C)]
    pub(super) struct IUnknownVtbl {
        pub(super) query_interface:
            unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
        pub(super) add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
        pub(super) release: unsafe extern "system" fn(*mut c_void) -> u32,
    }

    #[repr(C)]
    struct IMMDeviceEnumeratorVtbl {
        base: IUnknownVtbl,
        enum_audio_endpoints:
            unsafe extern "system" fn(*mut c_void, EDataFlow, u32, *mut *mut c_void) -> HRESULT,
        get_default_audio_endpoint:
            unsafe extern "system" fn(*mut c_void, EDataFlow, ERole, *mut *mut c_void) -> HRESULT,
        get_device: unsafe extern "system" fn(*mut c_void, *const u16, *mut *mut c_void) -> HRESULT,
        register_endpoint_notification_callback:
            unsafe extern "system" fn(*mut c_void, *mut c_void) -> HRESULT,
        unregister_endpoint_notification_callback:
            unsafe extern "system" fn(*mut c_void, *mut c_void) -> HRESULT,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct PropertyKey {
        pub(super) fmtid: GUID,
        pub(super) pid: u32,
    }

    #[repr(C)]
    pub(super) struct IMMNotificationClientVtbl {
        pub(super) base: IUnknownVtbl,
        pub(super) on_device_state_changed:
            unsafe extern "system" fn(*mut c_void, *const u16, u32) -> HRESULT,
        pub(super) on_device_added: unsafe extern "system" fn(*mut c_void, *const u16) -> HRESULT,
        pub(super) on_device_removed: unsafe extern "system" fn(*mut c_void, *const u16) -> HRESULT,
        pub(super) on_default_device_changed:
            unsafe extern "system" fn(*mut c_void, EDataFlow, ERole, *const u16) -> HRESULT,
        pub(super) on_property_value_changed:
            unsafe extern "system" fn(*mut c_void, *const u16, PropertyKey) -> HRESULT,
    }

    #[repr(C)]
    pub(super) struct RustNotificationClient {
        vtbl: *const IMMNotificationClientVtbl,
        ref_count: AtomicU32,
        target_flow: EDataFlow,
        reconnect_requested: std::sync::Arc<AtomicBool>,
        wake_event: std::sync::Arc<EventHandle>,
    }

    // SAFETY: All fields are immutable or atomic / kernel-synchronized (`Arc<AtomicBool>`, `Arc<EventHandle>`).
    unsafe impl Send for RustNotificationClient {}
    // SAFETY: COM notification callbacks may execute concurrently on Windows MMDevice threads.
    unsafe impl Sync for RustNotificationClient {}

    static IMMNOTIFICATION_CLIENT_VTBL: IMMNotificationClientVtbl = IMMNotificationClientVtbl {
        base: IUnknownVtbl {
            query_interface: notification_query_interface,
            add_ref: notification_add_ref,
            release: notification_release,
        },
        on_device_state_changed: notification_on_device_state_changed,
        on_device_added: notification_on_device_added,
        on_device_removed: notification_on_device_removed,
        on_default_device_changed: notification_on_default_device_changed,
        on_property_value_changed: notification_on_property_value_changed,
    };

    impl RustNotificationClient {
        pub(super) fn new(
            target_flow: EDataFlow,
            reconnect_requested: std::sync::Arc<AtomicBool>,
            wake_event: std::sync::Arc<EventHandle>,
        ) -> *mut Self {
            Box::into_raw(Box::new(Self {
                vtbl: &IMMNOTIFICATION_CLIENT_VTBL,
                ref_count: AtomicU32::new(1),
                target_flow,
                reconnect_requested,
                wake_event,
            }))
        }
    }

    unsafe extern "system" fn notification_query_interface(
        this: *mut c_void,
        riid: *const GUID,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        if ppv.is_null() {
            return E_POINTER;
        }
        // SAFETY: `ppv` was verified non-null.
        unsafe { *ppv = null_mut() };
        if this.is_null() || riid.is_null() {
            return E_POINTER;
        }
        // SAFETY: `riid` is non-null.
        let iid = unsafe { &*riid };
        if guid_eq(iid, &IID_IUNKNOWN) || guid_eq(iid, &IID_IMMNOTIFICATION_CLIENT) {
            // SAFETY: `this` points to a live `RustNotificationClient`.
            unsafe {
                let _ = notification_add_ref(this);
                *ppv = this;
            }
            S_OK
        } else {
            E_NOINTERFACE
        }
    }

    unsafe extern "system" fn notification_add_ref(this: *mut c_void) -> u32 {
        if this.is_null() {
            return 0;
        }
        // SAFETY: `this` points to a live `RustNotificationClient`.
        let client = unsafe { &*(this as *const RustNotificationClient) };
        client
            .ref_count
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1)
    }

    unsafe extern "system" fn notification_release(this: *mut c_void) -> u32 {
        if this.is_null() {
            return 0;
        }
        // SAFETY: `this` points to a live `RustNotificationClient`.
        let client = unsafe { &*(this as *const RustNotificationClient) };
        let prev = client.ref_count.fetch_sub(1, Ordering::Release);
        if prev == 1 {
            core::sync::atomic::fence(Ordering::Acquire);
            // SAFETY: Reference count reached zero; pointer was created by `Box::into_raw`.
            unsafe {
                drop(Box::from_raw(this as *mut RustNotificationClient));
            }
            0
        } else {
            prev.saturating_sub(1)
        }
    }

    unsafe extern "system" fn notification_on_device_state_changed(
        _this: *mut c_void,
        _pwstr_device_id: *const u16,
        _dw_new_state: u32,
    ) -> HRESULT {
        S_OK
    }

    unsafe extern "system" fn notification_on_device_added(
        _this: *mut c_void,
        _pwstr_device_id: *const u16,
    ) -> HRESULT {
        S_OK
    }

    unsafe extern "system" fn notification_on_device_removed(
        _this: *mut c_void,
        _pwstr_device_id: *const u16,
    ) -> HRESULT {
        S_OK
    }

    unsafe extern "system" fn notification_on_default_device_changed(
        this: *mut c_void,
        flow: EDataFlow,
        role: ERole,
        _pwstr_default_device_id: *const u16,
    ) -> HRESULT {
        if this.is_null() {
            return S_OK;
        }
        // SAFETY: `this` points to a live `RustNotificationClient`.
        let client = unsafe { &*(this as *const RustNotificationClient) };
        if flow == client.target_flow && (role == eConsole || role == eCommunications) {
            client.reconnect_requested.store(true, Ordering::Release);
            // SAFETY: `wake_event.0` is a valid Win32 event handle kept alive by `Arc`.
            unsafe {
                let _ = SetEvent(client.wake_event.0);
            }
        }
        S_OK
    }

    unsafe extern "system" fn notification_on_property_value_changed(
        _this: *mut c_void,
        _pwstr_device_id: *const u16,
        _key: PropertyKey,
    ) -> HRESULT {
        S_OK
    }

    #[repr(C)]
    struct IMMDeviceVtbl {
        base: IUnknownVtbl,
        activate: unsafe extern "system" fn(
            *mut c_void,
            *const GUID,
            u32,
            *mut c_void,
            *mut *mut c_void,
        ) -> HRESULT,
    }

    #[repr(C)]
    struct IAudioClient3Vtbl {
        base: IUnknownVtbl,
        initialize: unsafe extern "system" fn(
            *mut c_void,
            AUDCLNT_SHAREMODE,
            u32,
            i64,
            i64,
            *const WAVEFORMATEX,
            *const GUID,
        ) -> HRESULT,
        get_buffer_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
        get_stream_latency: unsafe extern "system" fn(*mut c_void, *mut i64) -> HRESULT,
        get_current_padding: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
        is_format_supported: unsafe extern "system" fn(
            *mut c_void,
            AUDCLNT_SHAREMODE,
            *const WAVEFORMATEX,
            *mut *mut WAVEFORMATEX,
        ) -> HRESULT,
        get_mix_format: unsafe extern "system" fn(*mut c_void, *mut *mut WAVEFORMATEX) -> HRESULT,
        get_device_period: unsafe extern "system" fn(*mut c_void, *mut i64, *mut i64) -> HRESULT,
        start: unsafe extern "system" fn(*mut c_void) -> HRESULT,
        stop: unsafe extern "system" fn(*mut c_void) -> HRESULT,
        reset: unsafe extern "system" fn(*mut c_void) -> HRESULT,
        set_event_handle: unsafe extern "system" fn(*mut c_void, HANDLE) -> HRESULT,
        get_service:
            unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
        // IAudioClient2
        is_offload_capable:
            unsafe extern "system" fn(*mut c_void, AUDIO_STREAM_CATEGORY, *mut BOOL) -> HRESULT,
        set_client_properties:
            unsafe extern "system" fn(*mut c_void, *const AudioClientProperties) -> HRESULT,
        get_buffer_size_limits: unsafe extern "system" fn(
            *mut c_void,
            *const WAVEFORMATEX,
            BOOL,
            *mut i64,
            *mut i64,
        ) -> HRESULT,
        // IAudioClient3
        get_shared_mode_engine_period: unsafe extern "system" fn(
            *mut c_void,
            *const WAVEFORMATEX,
            *mut u32,
            *mut u32,
            *mut u32,
            *mut u32,
        ) -> HRESULT,
        get_current_shared_mode_engine_period:
            unsafe extern "system" fn(*mut c_void, *mut *mut WAVEFORMATEX, *mut u32) -> HRESULT,
        initialize_shared_audio_stream: unsafe extern "system" fn(
            *mut c_void,
            u32,
            u32,
            *const WAVEFORMATEX,
            *const GUID,
        ) -> HRESULT,
    }

    #[repr(C)]
    struct IAudioCaptureClientVtbl {
        base: IUnknownVtbl,
        get_buffer: unsafe extern "system" fn(
            *mut c_void,
            *mut *mut u8,
            *mut u32,
            *mut u32,
            *mut u64,
            *mut u64,
        ) -> HRESULT,
        release_buffer: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT,
        get_next_packet_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
    }

    #[repr(C)]
    struct IAudioRenderClientVtbl {
        base: IUnknownVtbl,
        get_buffer: unsafe extern "system" fn(*mut c_void, u32, *mut *mut u8) -> HRESULT,
        release_buffer: unsafe extern "system" fn(*mut c_void, u32, u32) -> HRESULT,
    }

    #[inline]
    pub(super) unsafe fn com_vtbl<V>(obj: *mut c_void) -> &'static V {
        unsafe {
            let vtbl_ptr = *(obj as *const *const V);
            &*vtbl_ptr
        }
    }

    #[inline]
    unsafe fn com_release(obj: *mut c_void) {
        if !obj.is_null() {
            unsafe {
                let vtbl = com_vtbl::<IUnknownVtbl>(obj);
                let _ = (vtbl.release)(obj);
            }
        }
    }

    pub(super) struct ComHandle(*mut c_void);

    // SAFETY: WASAPI MTA (`COINIT_MULTITHREADED`) COM interface pointers are valid across
    // threads when serialized by `WasapiDevice` ownership / thread start-join protocol.
    unsafe impl Send for ComHandle {}

    impl ComHandle {
        fn null() -> Self {
            Self(null_mut())
        }

        pub(super) fn as_ptr(&self) -> *mut c_void {
            self.0
        }
    }

    impl Drop for ComHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` holds a live COM reference count.
                unsafe { com_release(self.0) };
                self.0 = null_mut();
            }
        }
    }

    pub(super) struct EventHandle(pub(super) HANDLE);

    // SAFETY: Win32 auto-reset event `HANDLE` is kernel-synchronized and thread-safe.
    unsafe impl Send for EventHandle {}
    // SAFETY: `SetEvent` and `WaitForSingleObject` are thread-safe on Win32 event handles.
    unsafe impl Sync for EventHandle {}

    impl Drop for EventHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was created by `CreateEventW`.
                unsafe {
                    let _ = CloseHandle(self.0);
                }
                self.0 = null_mut();
            }
        }
    }

    struct NotificationRegistration {
        enumerator: ComHandle,
        client: ComHandle,
    }

    impl Drop for NotificationRegistration {
        fn drop(&mut self) {
            if !self.enumerator.as_ptr().is_null() && !self.client.as_ptr().is_null() {
                // SAFETY: `enumerator` and `client` are live COM objects registered via
                // `RegisterEndpointNotificationCallback`.
                unsafe {
                    let vtbl = com_vtbl::<IMMDeviceEnumeratorVtbl>(self.enumerator.as_ptr());
                    let _ = (vtbl.unregister_endpoint_notification_callback)(
                        self.enumerator.as_ptr(),
                        self.client.as_ptr(),
                    );
                }
            }
        }
    }

    struct ComInitGuard {
        should_uninit: bool,
    }

    impl ComInitGuard {
        fn enter_mta() -> Result<Self, IoError> {
            // SAFETY: Standard Win32 MTA COM initialization for current thread.
            let hr = unsafe { CoInitializeEx(null(), COINIT_MULTITHREADED as u32) };
            if hr == S_OK || hr == S_FALSE {
                Ok(Self {
                    should_uninit: true,
                })
            } else if hr == RPC_E_CHANGED_MODE {
                Ok(Self {
                    should_uninit: false,
                })
            } else {
                Err(IoError::StreamInitFailed(hr))
            }
        }
    }

    impl Drop for ComInitGuard {
        fn drop(&mut self) {
            if self.should_uninit {
                // SAFETY: Matches `CoInitializeEx` returning `S_OK` or `S_FALSE`.
                unsafe { CoUninitialize() };
            }
        }
    }

    fn build_pcm_float_format(config: AudioStreamConfig) -> WAVEFORMATEXTENSIBLE {
        let channels = config.channels as u16;
        let block_align = channels * 4;
        let avg_bytes_per_sec = config.sample_rate * u32::from(block_align);
        let channel_mask = if channels == 1 { 0x4 } else { 0x3 };
        WAVEFORMATEXTENSIBLE {
            Format: WAVEFORMATEX {
                wFormatTag: WAVE_FORMAT_EXTENSIBLE,
                nChannels: channels,
                nSamplesPerSec: config.sample_rate,
                nAvgBytesPerSec: avg_bytes_per_sec,
                nBlockAlign: block_align,
                wBitsPerSample: 32,
                cbSize: (size_of::<WAVEFORMATEXTENSIBLE>() - size_of::<WAVEFORMATEX>()) as u16,
            },
            Samples: WAVEFORMATEXTENSIBLE_0 {
                wValidBitsPerSample: 32,
            },
            dwChannelMask: channel_mask,
            SubFormat: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
        }
    }

    struct EndpointResources {
        audio_client: ComHandle,
        service_client: ComHandle,
        buffer_frames: u32,
        actual_sample_rate: u32,
        actual_frames_per_burst: u32,
        hw_format: HwFormat,
    }

    unsafe fn parse_waveformat(wfx: *const WAVEFORMATEX) -> HwFormat {
        // SAFETY: Caller guarantees `wfx` points to a valid `WAVEFORMATEX` (and `WAVEFORMATEXTENSIBLE`
        // when `wFormatTag == WAVE_FORMAT_EXTENSIBLE` and `cbSize >= 22`).
        let base = unsafe { &*wfx };
        let is_float = if base.wFormatTag == 3 {
            true
        } else if base.wFormatTag == WAVE_FORMAT_EXTENSIBLE && base.cbSize >= 22 {
            let ext = unsafe { &*(wfx as *const WAVEFORMATEXTENSIBLE) };
            let sub = unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(ext.SubFormat)) };
            sub.data1 == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.data1
                && sub.data2 == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.data2
                && sub.data3 == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.data3
                && sub.data4 == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.data4
        } else {
            false
        };
        HwFormat {
            sample_rate: base.nSamplesPerSec.max(1),
            channels: base.nChannels.max(1),
            bits_per_sample: base.wBitsPerSample.max(8),
            is_float,
        }
    }

    fn create_device_enumerator() -> Result<ComHandle, IoError> {
        let mut enumerator_raw: *mut c_void = null_mut();
        // SAFETY: `MMDeviceEnumerator` CLSID and `IID_IMMDEVICE_ENUMERATOR` are valid constants.
        let hr = unsafe {
            CoCreateInstance(
                &MMDeviceEnumerator,
                null_mut(),
                CLSCTX_ALL,
                &IID_IMMDEVICE_ENUMERATOR,
                &mut enumerator_raw,
            )
        };
        if hr < 0 || enumerator_raw.is_null() {
            return Err(IoError::DeviceOpenFailed(hr));
        }
        Ok(ComHandle(enumerator_raw))
    }

    #[inline]
    #[allow(dead_code)]
    unsafe fn scrub_raw_dma_bytes(ptr: *mut u8, byte_len: usize) {
        if ptr.is_null() || byte_len == 0 {
            return;
        }
        // SAFETY: Caller guarantees `ptr..ptr + byte_len` is writable DMA memory.
        unsafe {
            for i in 0..byte_len {
                core::ptr::write_volatile(ptr.add(i), 0_u8);
            }
        }
        core::sync::atomic::compiler_fence(Ordering::SeqCst);
    }

    fn activate_raw_audio_client(device: &ComHandle) -> Result<ComHandle, IoError> {
        let mut client_raw: *mut c_void = null_mut();
        // SAFETY: `device` implements `IMMDevice`.
        let hr = unsafe {
            let vtbl = com_vtbl::<IMMDeviceVtbl>(device.as_ptr());
            (vtbl.activate)(
                device.as_ptr(),
                &IID_IAUDIO_CLIENT3,
                CLSCTX_ALL,
                null_mut(),
                &mut client_raw,
            )
        };
        if hr < 0 || client_raw.is_null() {
            return Err(IoError::DeviceOpenFailed(hr));
        }
        let audio_client = ComHandle(client_raw);

        // Best-effort low-latency raw communications stream properties.
        let props = AudioClientProperties {
            cbSize: size_of::<AudioClientProperties>() as u32,
            bIsOffload: 0,
            eCategory: AudioCategory_Communications,
            Options: AUDCLNT_STREAMOPTIONS_RAW,
        };
        // SAFETY: `audio_client` implements `IAudioClient3` (inheriting `IAudioClient2`).
        unsafe {
            let vtbl = com_vtbl::<IAudioClient3Vtbl>(audio_client.as_ptr());
            let _ = (vtbl.set_client_properties)(audio_client.as_ptr(), &props);
        }
        Ok(audio_client)
    }

    fn open_endpoint_resources(
        config: AudioStreamConfig,
        direction: AudioDirection,
        event: &EventHandle,
    ) -> Result<EndpointResources, IoError> {
        let enumerator = create_device_enumerator()?;
        let flow = match direction {
            AudioDirection::Capture => eCapture,
            AudioDirection::Render => eRender,
        };

        let mut device_raw: *mut c_void = null_mut();
        // SAFETY: `enumerator` implements `IMMDeviceEnumerator`.
        let hr = unsafe {
            let vtbl = com_vtbl::<IMMDeviceEnumeratorVtbl>(enumerator.as_ptr());
            (vtbl.get_default_audio_endpoint)(enumerator.as_ptr(), flow, eConsole, &mut device_raw)
        };
        if hr < 0 || device_raw.is_null() {
            return Err(IoError::DeviceOpenFailed(hr));
        }
        let device = ComHandle(device_raw);
        let mut audio_client = activate_raw_audio_client(&device)?;

        let wfx_ext = build_pcm_float_format(config);
        let fallback_wfx_ptr = (&wfx_ext as *const WAVEFORMATEXTENSIBLE) as *const WAVEFORMATEX;

        let mut mix_wfx: *mut WAVEFORMATEX = null_mut();
        if !config.exclusive_mode {
            // SAFETY: `audio_client` is a valid `IAudioClient3`; `mix_wfx` is freed via `CoTaskMemFree`.
            let mix_hr = unsafe {
                let vtbl = com_vtbl::<IAudioClient3Vtbl>(audio_client.as_ptr());
                (vtbl.get_mix_format)(audio_client.as_ptr(), &mut mix_wfx)
            };
            if mix_hr < 0 {
                mix_wfx = null_mut();
            }
        }
        let shared_wfx_ptr: *const WAVEFORMATEX = if !mix_wfx.is_null() {
            mix_wfx as *const WAVEFORMATEX
        } else {
            fallback_wfx_ptr
        };

        let mut actual_burst = config.frames_per_burst;
        let mut actual_rate = if !mix_wfx.is_null() {
            // SAFETY: `mix_wfx` is non-null and initialized by `GetMixFormat`.
            unsafe { (*mix_wfx).nSamplesPerSec }
        } else {
            config.sample_rate
        };
        let mut initialized = false;

        if config.exclusive_mode {
            let mut default_hns = 0i64;
            let mut min_hns = 0i64;
            // SAFETY: `audio_client` is a valid `IAudioClient3`.
            let _ = unsafe {
                let vtbl = com_vtbl::<IAudioClient3Vtbl>(audio_client.as_ptr());
                (vtbl.get_device_period)(audio_client.as_ptr(), &mut default_hns, &mut min_hns)
            };
            let exclusive_hns = choose_wasapi_exclusive_period_hns(
                config.sample_rate,
                config.frames_per_burst,
                min_hns,
            );
            // SAFETY: `audio_client` and `wfx_ptr` are valid; `AUDCLNT_SHAREMODE_EXCLUSIVE`
            // bypasses the Windows software mixer with equal buffer duration and periodicity.
            let mut init_hr = unsafe {
                let vtbl = com_vtbl::<IAudioClient3Vtbl>(audio_client.as_ptr());
                (vtbl.initialize)(
                    audio_client.as_ptr(),
                    AUDCLNT_SHAREMODE_EXCLUSIVE,
                    AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                    exclusive_hns,
                    exclusive_hns,
                    fallback_wfx_ptr,
                    null(),
                )
            };
            if init_hr == AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED {
                let mut aligned_frames = 0u32;
                // SAFETY: `get_buffer_size` reports the hardware-aligned frame count.
                let aligned_hr = unsafe {
                    let vtbl = com_vtbl::<IAudioClient3Vtbl>(audio_client.as_ptr());
                    (vtbl.get_buffer_size)(audio_client.as_ptr(), &mut aligned_frames)
                };
                if aligned_hr >= 0 && aligned_frames > 0 {
                    let aligned_hns = (((aligned_frames as i64) * 10_000_000)
                        + ((config.sample_rate as i64) / 2))
                        / (config.sample_rate.max(1) as i64);
                    audio_client = activate_raw_audio_client(&device)?;
                    // SAFETY: Retry `AUDCLNT_SHAREMODE_EXCLUSIVE` with hardware-aligned period.
                    init_hr = unsafe {
                        let vtbl = com_vtbl::<IAudioClient3Vtbl>(audio_client.as_ptr());
                        (vtbl.initialize)(
                            audio_client.as_ptr(),
                            AUDCLNT_SHAREMODE_EXCLUSIVE,
                            AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                            aligned_hns,
                            aligned_hns,
                            fallback_wfx_ptr,
                            null(),
                        )
                    };
                }
            }
            if init_hr < 0 {
                return Err(IoError::StreamInitFailed(init_hr));
            }
            initialized = true;
        }

        if !initialized {
            let mut default_period = 0u32;
            let mut fundamental_period = 0u32;
            let mut min_period = 0u32;
            let mut max_period = 0u32;

            // SAFETY: `audio_client` and `shared_wfx_ptr` are valid.
            let period_hr = unsafe {
                let vtbl = com_vtbl::<IAudioClient3Vtbl>(audio_client.as_ptr());
                (vtbl.get_shared_mode_engine_period)(
                    audio_client.as_ptr(),
                    shared_wfx_ptr,
                    &mut default_period,
                    &mut fundamental_period,
                    &mut min_period,
                    &mut max_period,
                )
            };

            if period_hr >= 0 {
                let chosen_period = choose_wasapi_period(
                    config.frames_per_burst,
                    fundamental_period,
                    min_period,
                    max_period,
                );
                // SAFETY: `IAudioClient3::InitializeSharedAudioStream` in shared low-latency event mode.
                let init3_hr = unsafe {
                    let vtbl = com_vtbl::<IAudioClient3Vtbl>(audio_client.as_ptr());
                    (vtbl.initialize_shared_audio_stream)(
                        audio_client.as_ptr(),
                        AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                        chosen_period,
                        shared_wfx_ptr,
                        null(),
                    )
                };
                if init3_hr >= 0 {
                    initialized = true;
                    actual_burst = chosen_period;
                    // Query confirmed engine period/format when available.
                    let mut engine_wfx: *mut WAVEFORMATEX = null_mut();
                    let mut current_period = 0u32;
                    // SAFETY: `engine_wfx` is freed with `CoTaskMemFree` if non-null.
                    let query_hr = unsafe {
                        let vtbl = com_vtbl::<IAudioClient3Vtbl>(audio_client.as_ptr());
                        (vtbl.get_current_shared_mode_engine_period)(
                            audio_client.as_ptr(),
                            &mut engine_wfx,
                            &mut current_period,
                        )
                    };
                    if query_hr >= 0 {
                        if current_period > 0 {
                            actual_burst = current_period;
                        }
                        if !engine_wfx.is_null() {
                            // SAFETY: `engine_wfx` was allocated by COM.
                            unsafe {
                                actual_rate = (*engine_wfx).nSamplesPerSec;
                                CoTaskMemFree(engine_wfx as *const c_void);
                            }
                        }
                    }
                }
            }
        }

        if !initialized {
            // Fallback to shared event-driven mode using the device's mix format
            // (or WAVEFORMATEXTENSIBLE IEEE-float fallback) with AUTOCONVERTPCM.
            let hns_duration =
                ((config.frames_per_burst as i64) * 10_000_000) / (actual_rate.max(1) as i64);
            let flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK
                | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
            // SAFETY: `audio_client` and `shared_wfx_ptr` are valid.
            let init_hr = unsafe {
                let vtbl = com_vtbl::<IAudioClient3Vtbl>(audio_client.as_ptr());
                (vtbl.initialize)(
                    audio_client.as_ptr(),
                    AUDCLNT_SHAREMODE_SHARED,
                    flags,
                    hns_duration,
                    0,
                    shared_wfx_ptr,
                    null(),
                )
            };
            if init_hr < 0 {
                if !mix_wfx.is_null() {
                    // SAFETY: `mix_wfx` was allocated by `GetMixFormat`.
                    unsafe { CoTaskMemFree(mix_wfx as *const c_void) };
                }
                return Err(IoError::StreamInitFailed(init_hr));
            }
        }

        let hw_format = if config.exclusive_mode {
            // SAFETY: `fallback_wfx_ptr` points to `wfx_ext`.
            unsafe { parse_waveformat(fallback_wfx_ptr) }
        } else {
            // SAFETY: `shared_wfx_ptr` is valid (`mix_wfx` or `wfx_ext`).
            unsafe { parse_waveformat(shared_wfx_ptr) }
        };

        if !mix_wfx.is_null() {
            // SAFETY: `mix_wfx` was allocated by `GetMixFormat`.
            unsafe { CoTaskMemFree(mix_wfx as *const c_void) };
        }

        let mut buffer_frames = 0u32;
        // SAFETY: `audio_client` is initialized.
        let buf_hr = unsafe {
            let vtbl = com_vtbl::<IAudioClient3Vtbl>(audio_client.as_ptr());
            (vtbl.get_buffer_size)(audio_client.as_ptr(), &mut buffer_frames)
        };
        if buf_hr < 0 || buffer_frames == 0 {
            return Err(IoError::StreamInitFailed(buf_hr));
        }
        if config.exclusive_mode {
            actual_burst = buffer_frames;
        }

        // SAFETY: Registers shared `event` for event-driven WASAPI wakeup.
        let ev_hr = unsafe {
            let vtbl = com_vtbl::<IAudioClient3Vtbl>(audio_client.as_ptr());
            (vtbl.set_event_handle)(audio_client.as_ptr(), event.0)
        };
        if ev_hr < 0 {
            return Err(IoError::StreamInitFailed(ev_hr));
        }

        let service_iid = match direction {
            AudioDirection::Capture => &IID_IAUDIO_CAPTURE_CLIENT,
            AudioDirection::Render => &IID_IAUDIO_RENDER_CLIENT,
        };
        let mut service_raw: *mut c_void = null_mut();
        // SAFETY: `audio_client` is initialized and `service_iid` matches direction.
        let svc_hr = unsafe {
            let vtbl = com_vtbl::<IAudioClient3Vtbl>(audio_client.as_ptr());
            (vtbl.get_service)(audio_client.as_ptr(), service_iid, &mut service_raw)
        };
        if svc_hr < 0 || service_raw.is_null() {
            return Err(IoError::StreamInitFailed(svc_hr));
        }

        let dir_label = match direction {
            AudioDirection::Capture => "capture",
            AudioDirection::Render => "render",
        };
        eprintln!(
            "diam-audio wasapi {dir_label}: {} -> {} Hz {}ch",
            hw_format.label(),
            config.sample_rate,
            config.channels
        );

        Ok(EndpointResources {
            audio_client,
            service_client: ComHandle(service_raw),
            buffer_frames,
            actual_sample_rate: actual_rate,
            actual_frames_per_burst: actual_burst,
            hw_format,
        })
    }

    struct WorkerState {
        bridge: SpscBridge,
        audio_client: ComHandle,
        service_client: ComHandle,
        buffer_frames: u32,
    }

    /// Low-latency Windows WASAPI audio device (`IAudioClient3` + MMCSS `"Pro Audio"`).
    pub struct WasapiDevice {
        audio_client: ComHandle,
        service_client: ComHandle,
        _notification_reg: NotificationRegistration,
        event: std::sync::Arc<EventHandle>,
        running: std::sync::Arc<AtomicBool>,
        reconnect_requested: std::sync::Arc<AtomicBool>,
        worker: Option<JoinHandle<WorkerState>>,
        bridge: Option<SpscBridge>,
        config: AudioStreamConfig,
        direction: AudioDirection,
        buffer_frames: u32,
        actual_sample_rate: std::sync::Arc<AtomicU32>,
        actual_frames_per_burst: std::sync::Arc<AtomicU32>,
        recovery_count: std::sync::Arc<AtomicU32>,
        hw_format: HwFormat,
        _com_guard: ComInitGuard,
    }

    impl WasapiDevice {
        /// Opens a low-latency WASAPI capture or render stream bound to `bridge`.
        pub fn open(config: AudioStreamConfig, bridge: SpscBridge) -> Result<Self, IoError> {
            config.validate()?;
            let com_guard = ComInitGuard::enter_mta()?;

            // SAFETY: Creates an unnamed auto-reset Win32 event shared across hot-swaps.
            let event_raw = unsafe { CreateEventW(null(), 0, 0, null()) };
            if event_raw.is_null() {
                let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
                return Err(IoError::StreamInitFailed(err));
            }
            let event = std::sync::Arc::new(EventHandle(event_raw));

            let direction = bridge.direction();
            let resources = open_endpoint_resources(config, direction, &event)?;

            let reconnect_requested = std::sync::Arc::new(AtomicBool::new(false));
            let enumerator = create_device_enumerator()?;
            let flow = match direction {
                AudioDirection::Capture => eCapture,
                AudioDirection::Render => eRender,
            };
            let client = ComHandle(RustNotificationClient::new(
                flow,
                std::sync::Arc::clone(&reconnect_requested),
                std::sync::Arc::clone(&event),
            ) as *mut c_void);

            // SAFETY: `enumerator` is `IMMDeviceEnumerator` and `client` implements `IMMNotificationClient`.
            let reg_hr = unsafe {
                let vtbl = com_vtbl::<IMMDeviceEnumeratorVtbl>(enumerator.as_ptr());
                (vtbl.register_endpoint_notification_callback)(enumerator.as_ptr(), client.as_ptr())
            };
            if reg_hr < 0 {
                return Err(IoError::DeviceOpenFailed(reg_hr));
            }

            Ok(Self {
                audio_client: resources.audio_client,
                service_client: resources.service_client,
                _notification_reg: NotificationRegistration { enumerator, client },
                event,
                running: std::sync::Arc::new(AtomicBool::new(false)),
                reconnect_requested,
                worker: None,
                bridge: Some(bridge),
                config,
                direction,
                buffer_frames: resources.buffer_frames,
                actual_sample_rate: std::sync::Arc::new(AtomicU32::new(
                    resources.actual_sample_rate,
                )),
                actual_frames_per_burst: std::sync::Arc::new(AtomicU32::new(
                    resources.actual_frames_per_burst,
                )),
                recovery_count: std::sync::Arc::new(AtomicU32::new(0)),
                hw_format: resources.hw_format,
                _com_guard: com_guard,
            })
        }

        #[allow(clippy::too_many_arguments)]
        fn run_worker_loop(
            mut bridge: SpscBridge,
            mut audio_client: ComHandle,
            mut service_client: ComHandle,
            event: std::sync::Arc<EventHandle>,
            running: std::sync::Arc<AtomicBool>,
            reconnect_requested: std::sync::Arc<AtomicBool>,
            config: AudioStreamConfig,
            mut buffer_frames: u32,
            actual_sample_rate: std::sync::Arc<AtomicU32>,
            actual_frames_per_burst: std::sync::Arc<AtomicU32>,
            recovery_count: std::sync::Arc<AtomicU32>,
            hw_format: HwFormat,
        ) -> WorkerState {
            let _com_guard = ComInitGuard::enter_mta().ok();

            // Elevate thread priority via MMCSS "Pro Audio" profile.
            const PRO_AUDIO_UTF16: [u16; 10] = [
                b'P' as u16,
                b'r' as u16,
                b'o' as u16,
                b' ' as u16,
                b'A' as u16,
                b'u' as u16,
                b'd' as u16,
                b'i' as u16,
                b'o' as u16,
                0,
            ];
            let mut task_index = 0u32;
            // SAFETY: `PRO_AUDIO_UTF16` is NUL-terminated UTF-16.
            let mmcss_handle =
                unsafe { AvSetMmThreadCharacteristicsW(PRO_AUDIO_UTF16.as_ptr(), &mut task_index) };

            while running.load(Ordering::Acquire) {
                // SAFETY: `event.0` is a live Win32 event handle.
                let wait_rc = unsafe { WaitForSingleObject(event.0, 200) };
                if !running.load(Ordering::Acquire) {
                    break;
                }

                let need_reconnect = reconnect_requested.swap(false, Ordering::AcqRel)
                    || audio_client.as_ptr().is_null()
                    || service_client.as_ptr().is_null();

                if need_reconnect {
                    if !audio_client.as_ptr().is_null() {
                        // SAFETY: Best-effort stop on stale `IAudioClient3` before releasing COM refs.
                        unsafe {
                            let vtbl = com_vtbl::<IAudioClient3Vtbl>(audio_client.as_ptr());
                            let _ = (vtbl.stop)(audio_client.as_ptr());
                        }
                    }
                    service_client = ComHandle::null();
                    audio_client = ComHandle::null();

                    match open_endpoint_resources(config, bridge.direction(), &event) {
                        Ok(res) => {
                            // SAFETY: `res.audio_client` is initialized and stopped.
                            let start_hr = unsafe {
                                let vtbl = com_vtbl::<IAudioClient3Vtbl>(res.audio_client.as_ptr());
                                (vtbl.start)(res.audio_client.as_ptr())
                            };
                            if start_hr >= 0 {
                                audio_client = res.audio_client;
                                service_client = res.service_client;
                                buffer_frames = res.buffer_frames;
                                actual_sample_rate.store(res.actual_sample_rate, Ordering::Release);
                                actual_frames_per_burst
                                    .store(res.actual_frames_per_burst, Ordering::Release);
                                recovery_count.fetch_add(1, Ordering::Release);
                            } else {
                                reconnect_requested.store(true, Ordering::Release);
                            }
                        }
                        Err(_) => {
                            reconnect_requested.store(true, Ordering::Release);
                        }
                    }
                    continue;
                }

                if wait_rc != WAIT_OBJECT_0 {
                    continue;
                }

                match bridge.direction() {
                    AudioDirection::Capture => {
                        // SAFETY: `service_client` is an `IAudioCaptureClient`.
                        let cap_vtbl =
                            unsafe { com_vtbl::<IAudioCaptureClientVtbl>(service_client.as_ptr()) };
                        loop {
                            let mut packet_frames = 0u32;
                            // SAFETY: Valid COM pointer and out-param.
                            let next_hr = unsafe {
                                (cap_vtbl.get_next_packet_size)(
                                    service_client.as_ptr(),
                                    &mut packet_frames,
                                )
                            };
                            if is_device_lost_hr(next_hr) {
                                reconnect_requested.store(true, Ordering::Release);
                                unsafe {
                                    let _ = SetEvent(event.0);
                                }
                                break;
                            }
                            if next_hr < 0 || packet_frames == 0 {
                                break;
                            }

                            let mut data_ptr: *mut u8 = null_mut();
                            let mut num_frames = 0u32;
                            let mut flags = 0u32;
                            // SAFETY: Valid COM pointer and out-params.
                            let get_hr = unsafe {
                                (cap_vtbl.get_buffer)(
                                    service_client.as_ptr(),
                                    &mut data_ptr,
                                    &mut num_frames,
                                    &mut flags,
                                    null_mut(),
                                    null_mut(),
                                )
                            };
                            if is_device_lost_hr(get_hr) {
                                reconnect_requested.store(true, Ordering::Release);
                                unsafe {
                                    let _ = SetEvent(event.0);
                                }
                                break;
                            }
                            if get_hr < 0 {
                                break;
                            }

                            if !data_ptr.is_null() && num_frames > 0 {
                                let hw_ch = hw_format.channels as usize;
                                let bytes_per_sample =
                                    ((hw_format.bits_per_sample as usize) / 8).max(1);
                                let total_bytes = (num_frames as usize)
                                    .saturating_mul(hw_ch)
                                    .saturating_mul(bytes_per_sample);
                                // SAFETY: WASAPI `GetBuffer` provides `total_bytes` contiguous
                                // bytes for `num_frames * hw_ch` samples until `ReleaseBuffer`.
                                let raw_dma = unsafe {
                                    core::slice::from_raw_parts_mut(data_ptr, total_bytes)
                                };
                                let is_silent = (flags & (AUDCLNT_BUFFERFLAGS_SILENT as u32)) != 0;
                                let mut adapter = WasapiStreamAdapter::new(
                                    hw_format,
                                    config.sample_rate,
                                    config.channels as u16,
                                );
                                let _ = adapter.process_capture_bytes(
                                    &mut bridge,
                                    raw_dma,
                                    num_frames as usize,
                                    is_silent,
                                );
                            }

                            // SAFETY: Releases the exact frame count acquired from `GetBuffer`.
                            let rel_hr = unsafe {
                                (cap_vtbl.release_buffer)(service_client.as_ptr(), num_frames)
                            };
                            if is_device_lost_hr(rel_hr) {
                                reconnect_requested.store(true, Ordering::Release);
                                unsafe {
                                    let _ = SetEvent(event.0);
                                }
                                break;
                            }
                        }
                    }
                    AudioDirection::Render => {
                        let mut padding = 0u32;
                        // SAFETY: `audio_client` is an initialized `IAudioClient3`.
                        let pad_hr = unsafe {
                            let vtbl = com_vtbl::<IAudioClient3Vtbl>(audio_client.as_ptr());
                            (vtbl.get_current_padding)(audio_client.as_ptr(), &mut padding)
                        };
                        if is_device_lost_hr(pad_hr) {
                            reconnect_requested.store(true, Ordering::Release);
                            unsafe {
                                let _ = SetEvent(event.0);
                            }
                            continue;
                        }
                        if pad_hr < 0 {
                            continue;
                        }
                        let frames_avail = buffer_frames.saturating_sub(padding);
                        if frames_avail == 0 {
                            continue;
                        }
                        // SAFETY: `service_client` is an `IAudioRenderClient`.
                        let ren_vtbl =
                            unsafe { com_vtbl::<IAudioRenderClientVtbl>(service_client.as_ptr()) };
                        let mut data_ptr: *mut u8 = null_mut();
                        // SAFETY: Valid COM pointer and `frames_avail <= buffer_frames`.
                        let get_hr = unsafe {
                            (ren_vtbl.get_buffer)(
                                service_client.as_ptr(),
                                frames_avail,
                                &mut data_ptr,
                            )
                        };
                        if is_device_lost_hr(get_hr) {
                            reconnect_requested.store(true, Ordering::Release);
                            unsafe {
                                let _ = SetEvent(event.0);
                            }
                            continue;
                        }
                        if get_hr < 0 {
                            continue;
                        }
                        if !data_ptr.is_null() && frames_avail > 0 {
                            let hw_ch = hw_format.channels as usize;
                            let bytes_per_sample =
                                ((hw_format.bits_per_sample as usize) / 8).max(1);
                            let total_bytes = (frames_avail as usize)
                                .saturating_mul(hw_ch)
                                .saturating_mul(bytes_per_sample);
                            // SAFETY: WASAPI `GetBuffer` provides `total_bytes` writable bytes
                            // for `frames_avail * hw_ch` samples until `ReleaseBuffer`.
                            let raw_dma =
                                unsafe { core::slice::from_raw_parts_mut(data_ptr, total_bytes) };
                            let mut adapter = WasapiStreamAdapter::new(
                                hw_format,
                                config.sample_rate,
                                config.channels as u16,
                            );
                            let _ = adapter.process_render_bytes(
                                &mut bridge,
                                raw_dma,
                                frames_avail as usize,
                            );
                        }
                        // SAFETY: Releases the exact frame count acquired from `GetBuffer`.
                        let rel_hr = unsafe {
                            (ren_vtbl.release_buffer)(service_client.as_ptr(), frames_avail, 0)
                        };
                        if is_device_lost_hr(rel_hr) {
                            reconnect_requested.store(true, Ordering::Release);
                            unsafe {
                                let _ = SetEvent(event.0);
                            }
                            continue;
                        }
                    }
                }
            }

            if !mmcss_handle.is_null() {
                // SAFETY: Matches `AvSetMmThreadCharacteristicsW`.
                unsafe {
                    let _ = AvRevertMmThreadCharacteristics(mmcss_handle);
                }
            }

            WorkerState {
                bridge,
                audio_client,
                service_client,
                buffer_frames,
            }
        }
    }

    impl AudioDevice for WasapiDevice {
        fn start(&mut self) -> Result<(), IoError> {
            if self.running.load(Ordering::Acquire) {
                return Err(IoError::AlreadyRunning);
            }
            if self.audio_client.as_ptr().is_null() {
                return Err(IoError::DeviceOpenFailed(AUDCLNT_E_DEVICE_INVALIDATED));
            }
            let bridge = self.bridge.take().ok_or(IoError::StreamIoFailed(-1))?;

            // SAFETY: `self.audio_client` is initialized and stopped.
            let hr = unsafe {
                let vtbl = com_vtbl::<IAudioClient3Vtbl>(self.audio_client.as_ptr());
                (vtbl.start)(self.audio_client.as_ptr())
            };
            if hr < 0 {
                self.bridge = Some(bridge);
                return Err(IoError::StreamIoFailed(hr));
            }

            let audio_client = core::mem::replace(&mut self.audio_client, ComHandle::null());
            let service_client = core::mem::replace(&mut self.service_client, ComHandle::null());
            let event = std::sync::Arc::clone(&self.event);
            let running = std::sync::Arc::clone(&self.running);
            let reconnect_requested = std::sync::Arc::clone(&self.reconnect_requested);
            let actual_sample_rate = std::sync::Arc::clone(&self.actual_sample_rate);
            let actual_frames_per_burst = std::sync::Arc::clone(&self.actual_frames_per_burst);
            let recovery_count = std::sync::Arc::clone(&self.recovery_count);
            running.store(true, Ordering::Release);

            let config = self.config;
            let buffer_frames = self.buffer_frames;
            let hw_format = self.hw_format;
            let handle = std::thread::Builder::new()
                .name("diam-wasapi-rt".to_string())
                .spawn(move || {
                    Self::run_worker_loop(
                        bridge,
                        audio_client,
                        service_client,
                        event,
                        running,
                        reconnect_requested,
                        config,
                        buffer_frames,
                        actual_sample_rate,
                        actual_frames_per_burst,
                        recovery_count,
                        hw_format,
                    )
                })
                .map_err(|_| {
                    self.running.store(false, Ordering::Release);
                    IoError::StreamIoFailed(-1)
                })?;

            self.worker = Some(handle);
            Ok(())
        }

        fn stop(&mut self) -> Result<(), IoError> {
            if !self.running.load(Ordering::Acquire) {
                return Err(IoError::NotRunning);
            }
            self.running.store(false, Ordering::Release);
            // SAFETY: Wake the worker thread immediately so it exits `WaitForSingleObject`.
            unsafe {
                let _ = SetEvent(self.event.0);
            }
            let mut joined_ok = true;
            if let Some(worker) = self.worker.take() {
                match worker.join() {
                    Ok(state) => {
                        self.bridge = Some(state.bridge);
                        self.audio_client = state.audio_client;
                        self.service_client = state.service_client;
                        self.buffer_frames = state.buffer_frames;
                    }
                    Err(_) => {
                        joined_ok = false;
                    }
                }
            }
            if !self.audio_client.as_ptr().is_null() {
                // SAFETY: Worker thread has stopped; safe to stop and reset WASAPI client.
                unsafe {
                    let vtbl = com_vtbl::<IAudioClient3Vtbl>(self.audio_client.as_ptr());
                    let _ = (vtbl.stop)(self.audio_client.as_ptr());
                    let _ = (vtbl.reset)(self.audio_client.as_ptr());
                }
            }
            if joined_ok {
                Ok(())
            } else {
                Err(IoError::StreamIoFailed(-1))
            }
        }

        fn is_running(&self) -> bool {
            self.running.load(Ordering::Acquire)
        }

        fn actual_sample_rate(&self) -> u32 {
            self.actual_sample_rate.load(Ordering::Acquire)
        }

        fn actual_frames_per_burst(&self) -> u32 {
            self.actual_frames_per_burst.load(Ordering::Acquire)
        }

        fn needs_recovery(&self) -> bool {
            self.reconnect_requested.load(Ordering::Acquire)
        }

        fn recover(&mut self) -> Result<(), IoError> {
            let was_running = self.is_running();
            if was_running {
                self.stop()?;
            }
            if !self.audio_client.as_ptr().is_null() {
                // SAFETY: Worker thread is stopped; stop stale audio client before dropping.
                unsafe {
                    let vtbl = com_vtbl::<IAudioClient3Vtbl>(self.audio_client.as_ptr());
                    let _ = (vtbl.stop)(self.audio_client.as_ptr());
                }
            }
            self.service_client = ComHandle::null();
            self.audio_client = ComHandle::null();
            self.reconnect_requested.store(false, Ordering::Release);

            let res = open_endpoint_resources(self.config, self.direction, &self.event)?;
            self.audio_client = res.audio_client;
            self.service_client = res.service_client;
            self.buffer_frames = res.buffer_frames;
            self.actual_sample_rate
                .store(res.actual_sample_rate, Ordering::Release);
            self.actual_frames_per_burst
                .store(res.actual_frames_per_burst, Ordering::Release);
            self.recovery_count.fetch_add(1, Ordering::Release);

            if was_running {
                self.start()?;
            }
            Ok(())
        }

        fn recovery_count(&self) -> u32 {
            self.recovery_count.load(Ordering::Acquire)
        }
    }

    impl Drop for WasapiDevice {
        fn drop(&mut self) {
            if self.is_running() {
                let _ = self.stop();
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod platform {
    use super::*;

    /// Stub WASAPI device on non-Windows platforms.
    #[derive(Debug)]
    pub struct WasapiDevice {
        config: AudioStreamConfig,
    }

    impl WasapiDevice {
        /// Validates `config` and returns [`IoError::UnsupportedPlatform`] on non-Windows targets.
        pub fn open(config: AudioStreamConfig, _bridge: SpscBridge) -> Result<Self, IoError> {
            config.validate()?;
            Err(IoError::UnsupportedPlatform(
                "WASAPI backend is only supported on Windows",
            ))
        }
    }

    impl AudioDevice for WasapiDevice {
        fn start(&mut self) -> Result<(), IoError> {
            Err(IoError::UnsupportedPlatform(
                "WASAPI backend is only supported on Windows",
            ))
        }

        fn stop(&mut self) -> Result<(), IoError> {
            Err(IoError::UnsupportedPlatform(
                "WASAPI backend is only supported on Windows",
            ))
        }

        fn is_running(&self) -> bool {
            false
        }

        fn actual_sample_rate(&self) -> u32 {
            self.config.sample_rate
        }

        fn actual_frames_per_burst(&self) -> u32 {
            self.config.frames_per_burst
        }
    }
}

pub use platform::WasapiDevice;

#[cfg(test)]
mod tests {
    use super::*;
    use diam_audio_core::arena::ArenaPool;
    use diam_audio_core::spsc::SpscRingBuffer;

    #[test]
    fn wasapi_period_selection_targets_fundamental_multiple() {
        assert_eq!(choose_wasapi_period(480, 480, 480, 960), 480);
        assert_eq!(choose_wasapi_period(480, 128, 128, 1024), 512);
        assert_eq!(choose_wasapi_period(100, 480, 480, 960), 480);
        assert_eq!(choose_wasapi_period(2000, 480, 480, 960), 960);
    }

    #[test]
    fn wasapi_exclusive_mode_config_and_period_hns_selection() {
        let shared_cfg = AudioStreamConfig::default();
        assert!(!shared_cfg.exclusive_mode);
        assert_eq!(
            select_wasapi_share_mode(shared_cfg.exclusive_mode),
            WASAPI_SHAREMODE_SHARED
        );

        let excl_cfg = AudioStreamConfig {
            sample_rate: 48_000,
            channels: 2,
            frames_per_burst: 480,
            exclusive_mode: true,
            ..Default::default()
        };
        assert_eq!(excl_cfg.validate(), Ok(()));
        assert_eq!(
            select_wasapi_share_mode(excl_cfg.exclusive_mode),
            WASAPI_SHAREMODE_EXCLUSIVE
        );
        // 480 frames @ 48 kHz = 10 ms = 100,000 HNS; clamped above min_period_hns (e.g. 30,000).
        assert_eq!(
            choose_wasapi_exclusive_period_hns(
                excl_cfg.sample_rate,
                excl_cfg.frames_per_burst,
                30_000
            ),
            100_000
        );
        // When hardware minimum device period exceeds requested period, clamp up to min_period_hns.
        assert_eq!(
            choose_wasapi_exclusive_period_hns(48_000, 128, 50_000),
            50_000
        );
    }

    #[test]
    fn wasapi_capture_overrun_still_volatile_zeroizes_entire_dma_packet() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (prod, _cons) = SpscRingBuffer::with_capacity_in_arena(&mut arena, 16)
            .expect("SpscRingBuffer failed")
            .split();

        let mut bridge = SpscBridge::capture(prod);
        let mut dma_packet = [0.85_f32; 64];
        let pushed = process_wasapi_capture_packet(&mut bridge, &mut dma_packet, false);
        assert_eq!(pushed, 16);
        assert_eq!(bridge.overrun_samples(), 48);
        assert!(dma_packet.iter().all(|&s| s.to_bits() == 0));
    }

    #[test]
    fn wasapi_capture_packet_pushes_and_zeroizes_before_release() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (prod, mut cons) = SpscRingBuffer::new_in_arena(&mut arena)
            .expect("SpscRingBuffer failed")
            .split();

        let mut bridge = SpscBridge::capture(prod);
        let mut packet = [0.75_f32; 480];
        let pushed = process_wasapi_capture_packet(&mut bridge, &mut packet, false);
        assert_eq!(pushed, 480);
        assert!(packet.iter().all(|&s| s.to_bits() == 0));

        let mut out = [0.0_f32; 480];
        assert_eq!(cons.pop_slice(&mut out), 480);
        assert!(out.iter().all(|&s| s == 0.75_f32));
    }

    #[test]
    fn wasapi_silent_capture_packet_zeroizes_stale_dma_bytes() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (prod, mut cons) = SpscRingBuffer::new_in_arena(&mut arena)
            .expect("SpscRingBuffer failed")
            .split();

        let mut bridge = SpscBridge::capture(prod);
        let mut stale_dma = [0.99_f32; 64];
        let pushed = process_wasapi_capture_packet(&mut bridge, &mut stale_dma, true);
        assert_eq!(pushed, 64);
        assert!(stale_dma.iter().all(|&s| s.to_bits() == 0));

        let mut out = [1.0_f32; 64];
        assert_eq!(cons.pop_slice(&mut out), 64);
        assert!(out.iter().all(|&s| s.to_bits() == 0));
    }

    #[test]
    fn wasapi_render_packet_pops_and_silences_underrun_tail() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (mut prod, cons) = SpscRingBuffer::new_in_arena(&mut arena)
            .expect("SpscRingBuffer failed")
            .split();

        let input = [0.25_f32; 4];
        assert_eq!(prod.push_slice(&input), 4);

        let mut bridge = SpscBridge::render(cons);
        let mut packet = [1.0_f32; 8];
        let popped = process_wasapi_render_packet(&mut bridge, &mut packet);
        assert_eq!(popped, 4);
        assert_eq!(&packet[..4], &input);
        assert!(packet[4..].iter().all(|&s| s.to_bits() == 0));
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn wasapi_non_windows_returns_unsupported_platform() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (prod, _) = SpscRingBuffer::new_in_arena(&mut arena)
            .expect("SpscRingBuffer failed")
            .split();
        let err = WasapiDevice::open(AudioStreamConfig::default(), SpscBridge::capture(prod))
            .expect_err("expected UnsupportedPlatform on non-Windows");
        assert!(matches!(err, IoError::UnsupportedPlatform(_)));
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn wasapi_notification_client_com_refcount_and_query_interface() {
        use core::ffi::c_void;
        use core::ptr::{null, null_mut};
        use core::sync::atomic::AtomicBool;
        use windows_sys::Win32::Foundation::S_OK;
        use windows_sys::Win32::Media::Audio::eCapture;
        use windows_sys::Win32::System::Threading::CreateEventW;

        // SAFETY: Creates an unnamed auto-reset Win32 event for test notification verification.
        let event_raw = unsafe { CreateEventW(null(), 0, 0, null()) };
        assert!(!event_raw.is_null());
        let event = std::sync::Arc::new(platform::EventHandle(event_raw));
        let reconnect_requested = std::sync::Arc::new(AtomicBool::new(false));

        let client_ptr = platform::RustNotificationClient::new(
            eCapture,
            std::sync::Arc::clone(&reconnect_requested),
            std::sync::Arc::clone(&event),
        ) as *mut c_void;
        assert!(!client_ptr.is_null());
        assert_eq!(std::sync::Arc::strong_count(&reconnect_requested), 2);

        // SAFETY: `client_ptr` points to a valid `RustNotificationClient` with refcount 1.
        unsafe {
            let vtbl = platform::com_vtbl::<platform::IMMNotificationClientVtbl>(client_ptr);
            assert_eq!((vtbl.base.add_ref)(client_ptr), 2);
            assert_eq!((vtbl.base.release)(client_ptr), 1);

            let mut unknown_out: *mut c_void = null_mut();
            let hr_unk =
                (vtbl.base.query_interface)(client_ptr, &platform::IID_IUNKNOWN, &mut unknown_out);
            assert_eq!(hr_unk, S_OK);
            assert_eq!(unknown_out, client_ptr);
            assert_eq!((vtbl.base.release)(unknown_out), 1);

            let mut notif_out: *mut c_void = null_mut();
            let hr_notif = (vtbl.base.query_interface)(
                client_ptr,
                &platform::IID_IMMNOTIFICATION_CLIENT,
                &mut notif_out,
            );
            assert_eq!(hr_notif, S_OK);
            assert_eq!(notif_out, client_ptr);
            assert_eq!((vtbl.base.release)(notif_out), 1);

            let mut bogus_out: *mut c_void = client_ptr;
            let hr_bogus = (vtbl.base.query_interface)(
                client_ptr,
                &platform::IID_IAUDIO_CLIENT3,
                &mut bogus_out,
            );
            assert!(hr_bogus < 0);
            assert!(bogus_out.is_null());

            let hr_null =
                (vtbl.base.query_interface)(client_ptr, &platform::IID_IUNKNOWN, null_mut());
            assert!(hr_null < 0);

            assert_eq!((vtbl.base.release)(client_ptr), 0);
        }

        assert_eq!(std::sync::Arc::strong_count(&reconnect_requested), 1);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn wasapi_notification_client_triggers_only_on_matching_data_flow() {
        use core::ffi::c_void;
        use core::ptr::null;
        use core::sync::atomic::{AtomicBool, Ordering};
        use windows_sys::Win32::Foundation::{S_OK, WAIT_OBJECT_0};
        use windows_sys::Win32::Media::Audio::{
            eCapture, eCommunications, eConsole, eMultimedia, eRender,
        };
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        // SAFETY: Creates an unnamed auto-reset Win32 event for test notification verification.
        let event_raw = unsafe { CreateEventW(null(), 0, 0, null()) };
        assert!(!event_raw.is_null());
        let event = std::sync::Arc::new(platform::EventHandle(event_raw));
        let reconnect_requested = std::sync::Arc::new(AtomicBool::new(false));

        let client_ptr = platform::RustNotificationClient::new(
            eCapture,
            std::sync::Arc::clone(&reconnect_requested),
            std::sync::Arc::clone(&event),
        ) as *mut c_void;

        // SAFETY: `client_ptr` points to a valid `RustNotificationClient`.
        unsafe {
            let vtbl = platform::com_vtbl::<platform::IMMNotificationClientVtbl>(client_ptr);

            // Opposite flow (`eRender`) must be ignored.
            assert_eq!(
                (vtbl.on_default_device_changed)(client_ptr, eRender, eConsole, null()),
                S_OK
            );
            assert!(!reconnect_requested.load(Ordering::Acquire));
            assert_ne!(WaitForSingleObject(event.0, 0), WAIT_OBJECT_0);

            // Non-console/non-communications role (`eMultimedia`) must be ignored.
            assert_eq!(
                (vtbl.on_default_device_changed)(client_ptr, eCapture, eMultimedia, null()),
                S_OK
            );
            assert!(!reconnect_requested.load(Ordering::Acquire));
            assert_ne!(WaitForSingleObject(event.0, 0), WAIT_OBJECT_0);

            // Matching flow with `eConsole` triggers reconnect and wakes the worker event.
            assert_eq!(
                (vtbl.on_default_device_changed)(client_ptr, eCapture, eConsole, null()),
                S_OK
            );
            assert!(reconnect_requested.load(Ordering::Acquire));
            assert_eq!(WaitForSingleObject(event.0, 0), WAIT_OBJECT_0);

            reconnect_requested.store(false, Ordering::Release);

            // Matching flow with `eCommunications` also triggers reconnect and wakes event.
            assert_eq!(
                (vtbl.on_default_device_changed)(client_ptr, eCapture, eCommunications, null()),
                S_OK
            );
            assert!(reconnect_requested.load(Ordering::Acquire));
            assert_eq!(WaitForSingleObject(event.0, 0), WAIT_OBJECT_0);

            // Unrelated notification callbacks succeed cleanly without triggering reconnect.
            reconnect_requested.store(false, Ordering::Release);
            assert_eq!((vtbl.on_device_state_changed)(client_ptr, null(), 0), S_OK);
            assert_eq!((vtbl.on_device_added)(client_ptr, null()), S_OK);
            assert_eq!((vtbl.on_device_removed)(client_ptr, null()), S_OK);
            assert_eq!(
                (vtbl.on_property_value_changed)(
                    client_ptr,
                    null(),
                    platform::PropertyKey {
                        fmtid: platform::IID_IUNKNOWN,
                        pid: 0,
                    },
                ),
                S_OK
            );
            assert!(!reconnect_requested.load(Ordering::Acquire));

            assert_eq!((vtbl.base.release)(client_ptr), 0);
        }
    }

    fn estimate_freq_hz(samples: &[f32], sample_rate: u32) -> f64 {
        let mut crossings = 0usize;
        for w in samples.windows(2) {
            if w[0] <= 0.0 && w[1] > 0.0 {
                crossings += 1;
            }
        }
        (crossings as f64) * (sample_rate as f64) / (samples.len() as f64)
    }

    #[test]
    fn wasapi_stereo_48k_capture_downmixes_to_exact_48k_mono_frequency() {
        let mut arena = diam_audio_core::arena::ArenaPool::new().unwrap();
        let ring = SpscRingBuffer::with_capacity_in_arena(&mut arena, 32_768).unwrap();
        let (prod, mut cons) = ring.split();
        let mut bridge = SpscBridge::capture(prod);

        let hw = HwFormat {
            sample_rate: 48_000,
            channels: 2,
            bits_per_sample: 32,
            is_float: true,
        };
        let mut adapter = WasapiStreamAdapter::new(hw, 48_000, 1);

        let frames = 24_000usize;
        let mut raw_dma = vec![0_u8; frames * 2 * 4];
        for i in 0..frames {
            let s = 0.5_f32 * (2.0 * core::f32::consts::PI * 1_000.0 * (i as f32) / 48_000.0).sin();
            let bytes = s.to_le_bytes();
            let off = i * 8;
            raw_dma[off..off + 4].copy_from_slice(&bytes);
            raw_dma[off + 4..off + 8].copy_from_slice(&bytes);
        }

        let pushed = adapter.process_capture_bytes(&mut bridge, &mut raw_dma, frames, false);
        assert_eq!(pushed, frames);
        assert!(raw_dma.iter().all(|&b| b == 0), "raw DMA must be scrubbed");

        let mut mono = vec![0.0_f32; frames];
        assert_eq!(cons.pop_slice(&mut mono), frames);
        let freq = estimate_freq_hz(&mono[2_400..], 48_000);
        assert!(
            (freq - 1_000.0).abs() < 3.0,
            "expected ~1000 Hz, got {freq:.2} Hz"
        );
    }

    #[test]
    fn wasapi_44k1_and_96k_capture_resample_cleanly_to_48k() {
        for &(hw_rate, hw_ch) in &[(44_100_u32, 2_u16), (96_000_u32, 2_u16)] {
            let mut arena = diam_audio_core::arena::ArenaPool::new().unwrap();
            let ring = SpscRingBuffer::with_capacity_in_arena(&mut arena, 32_768).unwrap();
            let (prod, mut cons) = ring.split();
            let mut bridge = SpscBridge::capture(prod);

            let hw = HwFormat {
                sample_rate: hw_rate,
                channels: hw_ch,
                bits_per_sample: 32,
                is_float: true,
            };
            let mut adapter = WasapiStreamAdapter::new(hw, 48_000, 1);

            let hw_frames = (hw_rate as usize) / 2; // 0.5 s
            let mut raw_dma = vec![0_u8; hw_frames * (hw_ch as usize) * 4];
            for i in 0..hw_frames {
                let s = 0.5_f32
                    * (2.0 * core::f32::consts::PI * 1_000.0 * (i as f32) / (hw_rate as f32)).sin();
                let bytes = s.to_le_bytes();
                let off = i * (hw_ch as usize) * 4;
                raw_dma[off..off + 4].copy_from_slice(&bytes);
                raw_dma[off + 4..off + 8].copy_from_slice(&bytes);
            }

            let pushed = adapter.process_capture_bytes(&mut bridge, &mut raw_dma, hw_frames, false);
            assert!(
                pushed > 23_000 && pushed < 25_000,
                "unexpected resampled count {pushed}"
            );

            let mut mono = vec![0.0_f32; pushed];
            assert_eq!(cons.pop_slice(&mut mono), pushed);
            let freq = estimate_freq_hz(&mono[2_400..], 48_000);
            assert!(
                (freq - 1_000.0).abs() < 1.0,
                "rate={hw_rate}: expected 1000 Hz +/- 1 Hz, got {freq:.2} Hz"
            );
        }
    }

    #[test]
    fn wasapi_mono_render_upmixes_to_stereo_44k1_and_48k_without_clipping() {
        for &hw_rate in &[44_100_u32, 48_000_u32] {
            let mut arena = diam_audio_core::arena::ArenaPool::new().unwrap();
            let ring = SpscRingBuffer::with_capacity_in_arena(&mut arena, 32_768).unwrap();
            let (mut prod, cons) = ring.split();
            let mut bridge = SpscBridge::render(cons);

            let in_frames = 24_000usize;
            let mut mono_in = vec![0.0_f32; in_frames];
            for (i, s) in mono_in.iter_mut().enumerate() {
                *s =
                    0.4_f32 * (2.0 * core::f32::consts::PI * 1_000.0 * (i as f32) / 48_000.0).sin();
            }
            assert_eq!(prod.push_slice(&mono_in), in_frames);

            let hw = HwFormat {
                sample_rate: hw_rate,
                channels: 2,
                bits_per_sample: 32,
                is_float: true,
            };
            let mut adapter = WasapiStreamAdapter::new(hw, 48_000, 1);

            let out_frames = (hw_rate as usize) / 4; // 0.25 s
            let mut raw_dma = vec![0_u8; out_frames * 2 * 4];
            let popped = adapter.process_render_bytes(&mut bridge, &mut raw_dma, out_frames);
            assert!(popped > 0);

            for i in 0..out_frames {
                let off = i * 8;
                let l = f32::from_le_bytes(raw_dma[off..off + 4].try_into().unwrap());
                let r = f32::from_le_bytes(raw_dma[off + 4..off + 8].try_into().unwrap());
                assert!((l - r).abs() < 1.0e-6);
                assert!(l.is_finite() && l.abs() <= 1.0);
            }
        }
    }
}