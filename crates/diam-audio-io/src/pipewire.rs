#![allow(unsafe_code)]

//! Linux real-time PipeWire & ALSA mmap audio backend.
//!
//! Binds `libpipewire-0.3.so.0` (`pw_main_loop_*`, `pw_stream_*`) and
//! `libasound.so.2` (`snd_pcm_mmap_begin`, `snd_pcm_mmap_commit`) dynamically at
//! runtime via `dlopen`/`dlsym` with zero compile-time C library linkage.
//! Requests `SCHED_FIFO` real-time scheduling via `libc::sched_setscheduler`
//! and immediately volatile-zeroizes capture buffers before returning them.

use crate::{AudioDevice, AudioStreamConfig, IoError, SpscBridge};

/// Preferred Linux audio backend selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinuxBackendKind {
    /// Try PipeWire first, falling back to ALSA mmap if PipeWire is unavailable.
    Auto,
    /// Require PipeWire (`libpipewire-0.3.so.0`).
    PipeWire,
    /// Require ALSA mmap (`libasound.so.2`).
    AlsaMmap,
}

/// PipeWire stream direction (`PW_DIRECTION_INPUT = 0`, `PW_DIRECTION_OUTPUT = 1`).
pub const PW_DIRECTION_INPUT: u32 = 0;
pub const PW_DIRECTION_OUTPUT: u32 = 1;

/// PipeWire stream flags (`AUTOCONNECT | MAP_BUFFERS | RT_PROCESS`).
pub const PW_STREAM_FLAG_AUTOCONNECT: u32 = 1 << 0;
pub const PW_STREAM_FLAG_MAP_BUFFERS: u32 = 1 << 2;
pub const PW_STREAM_FLAG_RT_PROCESS: u32 = 1 << 4;

/// PipeWire events struct version (`PW_VERSION_STREAM_EVENTS = 2`).
pub const PW_VERSION_STREAM_EVENTS: u32 = 2;

/// SPA POD constants for raw IEEE `f32` audio format negotiation.
pub const SPA_TYPE_ID: u32 = 3;
pub const SPA_TYPE_INT: u32 = 4;
pub const SPA_TYPE_OBJECT: u32 = 15;
pub const SPA_TYPE_OBJECT_FORMAT: u32 = 0x40003;
pub const SPA_PARAM_ENUM_FORMAT: u32 = 3;
pub const SPA_FORMAT_MEDIA_TYPE: u32 = 1;
pub const SPA_FORMAT_MEDIA_SUBTYPE: u32 = 2;
pub const SPA_MEDIA_TYPE_AUDIO: u32 = 1;
pub const SPA_MEDIA_SUBTYPE_RAW: u32 = 1;
pub const SPA_FORMAT_AUDIO_FORMAT: u32 = 0x10001;
pub const SPA_FORMAT_AUDIO_RATE: u32 = 0x10003;
pub const SPA_FORMAT_AUDIO_CHANNELS: u32 = 0x10004;

#[cfg(target_endian = "little")]
pub const SPA_AUDIO_FORMAT_F32: u32 = 0x10b;
#[cfg(target_endian = "big")]
pub const SPA_AUDIO_FORMAT_F32: u32 = 0x10c;

/// ALSA PCM constants for interleaved `f32` mmap transfer.
pub const SND_PCM_STREAM_PLAYBACK: i32 = 0;
pub const SND_PCM_STREAM_CAPTURE: i32 = 1;
pub const SND_PCM_NONBLOCK: i32 = 0x0001;
pub const SND_PCM_ACCESS_MMAP_INTERLEAVED: i32 = 0;
pub const SND_PCM_FORMAT_FLOAT_LE: i32 = 14;

/// 8-byte aligned stack-allocated `SPA_TYPE_OBJECT_Format` pod for PipeWire.
#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaAudioFormatPod {
    pub words: [u32; 34],
}

/// Builds an 8-byte-aligned `SPA_TYPE_OBJECT_Format` POD describing native `f32`
/// interleaved PCM audio at `config.sample_rate` and `config.channels`.
pub const fn build_spa_audio_format_pod(config: AudioStreamConfig) -> SpaAudioFormatPod {
    SpaAudioFormatPod {
        words: [
            // spa_pod header: body size = 128 bytes, type = SPA_TYPE_OBJECT
            128,
            SPA_TYPE_OBJECT,
            // spa_pod_object_body: type = SPA_TYPE_OBJECT_Format, id = SPA_PARAM_ENUM_FORMAT
            SPA_TYPE_OBJECT_FORMAT,
            SPA_PARAM_ENUM_FORMAT,
            // Prop 1: mediaType = audio (Id)
            SPA_FORMAT_MEDIA_TYPE,
            0,
            4,
            SPA_TYPE_ID,
            SPA_MEDIA_TYPE_AUDIO,
            0,
            // Prop 2: mediaSubtype = raw (Id)
            SPA_FORMAT_MEDIA_SUBTYPE,
            0,
            4,
            SPA_TYPE_ID,
            SPA_MEDIA_SUBTYPE_RAW,
            0,
            // Prop 3: format = F32 (Id)
            SPA_FORMAT_AUDIO_FORMAT,
            0,
            4,
            SPA_TYPE_ID,
            SPA_AUDIO_FORMAT_F32,
            0,
            // Prop 4: rate = sample_rate (Int)
            SPA_FORMAT_AUDIO_RATE,
            0,
            4,
            SPA_TYPE_INT,
            config.sample_rate,
            0,
            // Prop 5: channels = channels (Int)
            SPA_FORMAT_AUDIO_CHANNELS,
            0,
            4,
            SPA_TYPE_INT,
            config.channels,
            0,
        ],
    }
}

/// Transfers a Linux PipeWire/ALSA float slice via [`SpscBridge`].
///
/// For capture streams, samples are pushed into [`diam_audio_core::spsc::SpscProducer`]
/// and `slice` is immediately volatile-zeroized.
#[cfg(any(target_os = "linux", test))]
#[inline]
pub(crate) fn process_linux_slice(bridge: &mut SpscBridge, slice: &mut [f32]) -> usize {
    match bridge.direction() {
        crate::AudioDirection::Capture => bridge.on_capture_buffer(slice),
        crate::AudioDirection::Render => bridge.on_render_buffer(slice),
    }
}

#[cfg(any(target_os = "linux", test))]
#[inline]
unsafe fn scrub_raw_bytes_volatile(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    // SAFETY: Caller guarantees `ptr..ptr + len` is exclusively accessible writable memory.
    unsafe {
        for i in 0..len {
            core::ptr::write_volatile(ptr.add(i), 0_u8);
        }
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

#[cfg(any(target_os = "linux", test))]
#[repr(C)]
pub(crate) struct SpaChunk {
    pub(crate) offset: u32,
    pub(crate) size: u32,
    pub(crate) stride: i32,
    pub(crate) flags: i32,
}

#[cfg(any(target_os = "linux", test))]
#[repr(C)]
pub(crate) struct SpaData {
    pub(crate) type_: u32,
    pub(crate) flags: u32,
    pub(crate) fd: i64,
    pub(crate) mapoffset: u32,
    pub(crate) maxsize: u32,
    pub(crate) data: *mut core::ffi::c_void,
    pub(crate) chunk: *mut SpaChunk,
}

#[cfg(any(target_os = "linux", test))]
#[repr(C)]
pub(crate) struct SpaBuffer {
    pub(crate) n_metas: u32,
    pub(crate) n_datas: u32,
    pub(crate) metas: *mut core::ffi::c_void,
    pub(crate) datas: *mut SpaData,
}

#[cfg(any(target_os = "linux", test))]
#[repr(C)]
pub(crate) struct PwBuffer {
    pub(crate) buffer: *mut SpaBuffer,
    pub(crate) user_data: *mut core::ffi::c_void,
    pub(crate) size: u64,
    pub(crate) requested: u64,
}

#[cfg(any(target_os = "linux", test))]
#[repr(C)]
pub(crate) struct SndPcmChannelArea {
    pub(crate) addr: *mut core::ffi::c_void,
    pub(crate) first: core::ffi::c_uint,
    pub(crate) step: core::ffi::c_uint,
}

/// Processes a dequeued PipeWire `pw_buffer` before `pw_stream_queue_buffer`.
///
/// For capture streams, every captured byte across all `spa_data` planes (including
/// trailing or unaligned bytes) is volatile-zeroized before returning to PipeWire.
#[cfg(any(target_os = "linux", test))]
pub(crate) unsafe fn process_pw_buffer(
    bridge: &mut SpscBridge,
    pw_buf: *mut PwBuffer,
    channels: usize,
    frames_per_burst: usize,
) {
    use core::mem::size_of;
    if pw_buf.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `pw_buf` points to a dequeued PipeWire buffer.
    let spa_buf = unsafe { (*pw_buf).buffer };
    if spa_buf.is_null() {
        return;
    }
    // SAFETY: `spa_buf` is valid for the duration of `pw_on_process`.
    let (n_datas, datas_ptr) = unsafe { ((*spa_buf).n_datas as usize, (*spa_buf).datas) };
    if n_datas == 0 || datas_ptr.is_null() {
        return;
    }

    match bridge.direction() {
        crate::AudioDirection::Capture => {
            for plane in 0..n_datas {
                // SAFETY: `datas_ptr` points to `n_datas` contiguous `SpaData` entries.
                let data = unsafe { &mut *datas_ptr.add(plane) };
                if data.data.is_null() {
                    continue;
                }
                if !data.chunk.is_null() {
                    // SAFETY: `data.chunk` is valid per PipeWire SPA buffer contract.
                    let chunk = unsafe { &mut *data.chunk };
                    let offset = (chunk.offset as usize).min(data.maxsize as usize);
                    let end = offset
                        .saturating_add(chunk.size as usize)
                        .min(data.maxsize as usize);
                    let valid_bytes = end.saturating_sub(offset);
                    if valid_bytes > 0 {
                        // SAFETY: `offset..end` lies within `0..data.maxsize`.
                        let ptr = unsafe { (data.data as *mut u8).add(offset) };
                        if plane == 0
                            && valid_bytes >= size_of::<f32>()
                            && (ptr as usize).is_multiple_of(core::mem::align_of::<f32>())
                        {
                            let sample_count = valid_bytes / size_of::<f32>();
                            // SAFETY: `ptr` is aligned and covers `sample_count` `f32`s.
                            let slice = unsafe {
                                core::slice::from_raw_parts_mut(ptr as *mut f32, sample_count)
                            };
                            let _ = process_linux_slice(bridge, slice);
                            let consumed_bytes = sample_count * size_of::<f32>();
                            if valid_bytes > consumed_bytes {
                                // SAFETY: Scrub any trailing partial-sample bytes.
                                unsafe {
                                    scrub_raw_bytes_volatile(
                                        ptr.add(consumed_bytes),
                                        valid_bytes - consumed_bytes,
                                    );
                                }
                            }
                        } else {
                            // SAFETY: Scrub unaligned or extra capture plane bytes before queuing back.
                            unsafe {
                                scrub_raw_bytes_volatile(ptr, valid_bytes);
                            }
                        }
                    }
                } else if data.maxsize > 0 {
                    // SAFETY: No chunk metadata; scrub mapped buffer capacity defensively.
                    unsafe {
                        scrub_raw_bytes_volatile(data.data as *mut u8, data.maxsize as usize);
                    }
                }
            }
        }
        crate::AudioDirection::Render => {
            // SAFETY: `datas_ptr` has `n_datas >= 1`.
            let data = unsafe { &mut *datas_ptr };
            if !data.data.is_null() && !data.chunk.is_null() {
                // SAFETY: `data.chunk` is valid.
                let chunk = unsafe { &mut *data.chunk };
                let stride = channels.saturating_mul(size_of::<f32>());
                let max_frames = (data.maxsize as usize).checked_div(stride).unwrap_or(0);
                // SAFETY: `pw_buf` is valid.
                let requested = unsafe { (*pw_buf).requested as usize };
                let target_frames = if requested > 0 {
                    requested.min(max_frames)
                } else {
                    frames_per_burst.min(max_frames)
                };
                let sample_count = target_frames.saturating_mul(channels);
                if sample_count > 0
                    && (data.data as usize).is_multiple_of(core::mem::align_of::<f32>())
                {
                    // SAFETY: `data.data` is `f32`-aligned and holds at least `sample_count` samples.
                    let slice = unsafe {
                        core::slice::from_raw_parts_mut(data.data as *mut f32, sample_count)
                    };
                    let _ = process_linux_slice(bridge, slice);
                    chunk.offset = 0;
                    chunk.size = (sample_count * size_of::<f32>()) as u32;
                    chunk.stride = stride as i32;
                } else {
                    if data.maxsize > 0 {
                        // SAFETY: Scrub unaligned render buffer so stale data is never played.
                        unsafe {
                            scrub_raw_bytes_volatile(data.data as *mut u8, data.maxsize as usize);
                        }
                    }
                    chunk.offset = 0;
                    chunk.size = 0;
                }
            }
        }
    }
}

/// Processes an ALSA `snd_pcm_mmap_begin` region before `snd_pcm_mmap_commit`.
///
/// For capture streams, all mapped frames are immediately volatile-zeroized before commit.
#[cfg(any(target_os = "linux", test))]
pub(crate) unsafe fn process_alsa_mmap_areas(
    bridge: &mut SpscBridge,
    areas: *const SndPcmChannelArea,
    offset: usize,
    frames: usize,
    channels: usize,
) {
    use core::mem::size_of;
    if frames == 0 || areas.is_null() {
        return;
    }
    let expected_step_bits = (channels * size_of::<f32>() * 8) as core::ffi::c_uint;
    // SAFETY: `areas[0]` describes interleaved channels for `MMAP_INTERLEAVED`.
    let area0 = unsafe { &*areas };
    if area0.addr.is_null() || !area0.first.is_multiple_of(8) {
        return;
    }
    let step_bytes = (area0.step as usize) / 8;
    let byte_offset = (area0.first as usize / 8) + offset.saturating_mul(step_bytes);
    // SAFETY: `snd_pcm_mmap_begin` grants exclusive access to `[offset..offset+frames]`.
    let ptr = unsafe { (area0.addr as *mut u8).add(byte_offset) };

    if area0.step == expected_step_bits
        && (ptr as usize).is_multiple_of(core::mem::align_of::<f32>())
    {
        let sample_count = frames.saturating_mul(channels);
        // SAFETY: `ptr` is `f32`-aligned and spans `sample_count` samples.
        let slice = unsafe { core::slice::from_raw_parts_mut(ptr as *mut f32, sample_count) };
        let _ = process_linux_slice(bridge, slice);
    } else if step_bytes > 0 {
        let total_bytes = frames.saturating_mul(step_bytes);
        // SAFETY: Scrub non-standard/unaligned mmap bytes before `snd_pcm_mmap_commit`.
        unsafe {
            scrub_raw_bytes_volatile(ptr, total_bytes);
        }
    }
}

/// Requests `SCHED_FIFO` real-time scheduling for the calling thread on Linux.
#[cfg(target_os = "linux")]
pub fn request_realtime_sched_fifo(priority: i32) -> Result<(), IoError> {
    // SAFETY: `sched_get_priority_min` / `sched_get_priority_max` take a constant policy.
    let (min_prio, max_prio) = unsafe {
        (
            libc::sched_get_priority_min(libc::SCHED_FIFO),
            libc::sched_get_priority_max(libc::SCHED_FIFO),
        )
    };
    if min_prio < 0 || max_prio < min_prio {
        return Err(IoError::StreamInitFailed(-1));
    }
    let clamped = priority.clamp(min_prio, max_prio);
    let param = libc::sched_param {
        sched_priority: clamped,
    };
    // SAFETY: `pid = 0` targets the calling thread with a valid `sched_param`.
    let rc = unsafe { libc::sched_setscheduler(0, libc::SCHED_FIFO, &param) };
    if rc != 0 {
        let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(-1);
        return Err(IoError::StreamInitFailed(errno));
    }
    Ok(())
}

/// Stub `SCHED_FIFO` helper on non-Linux platforms.
#[cfg(not(target_os = "linux"))]
pub fn request_realtime_sched_fifo(_priority: i32) -> Result<(), IoError> {
    Err(IoError::UnsupportedPlatform(
        "SCHED_FIFO scheduling is only supported on Linux",
    ))
}

#[cfg(target_os = "linux")]
mod platform {
    use super::*;
    use crate::AudioDirection;
    use core::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void};
    use core::panic::AssertUnwindSafe;
    use core::ptr::null_mut;
    use core::sync::atomic::{AtomicBool, Ordering};
    use std::ffi::CStr;
    use std::thread::JoinHandle;

    unsafe fn resolve_sym<T: Copy>(
        handle: *mut c_void,
        name: &'static CStr,
        label: &'static str,
    ) -> Result<T, IoError> {
        unsafe {
            let ptr = libc::dlsym(handle, name.as_ptr());
            if ptr.is_null() {
                return Err(IoError::SymbolNotFound(label));
            }
            Ok(core::mem::transmute_copy(&ptr))
        }
    }

    // ---- PipeWire C ABI structs & function table ----

    #[repr(C)]
    struct PwMainLoop {
        _private: [u8; 0],
    }
    #[repr(C)]
    struct PwLoop {
        _private: [u8; 0],
    }
    #[repr(C)]
    struct PwProperties {
        _private: [u8; 0],
    }
    #[repr(C)]
    struct PwStream {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct PwStreamEvents {
        version: u32,
        destroy: Option<unsafe extern "C" fn(*mut c_void)>,
        state_changed: Option<unsafe extern "C" fn(*mut c_void, i32, i32, *const c_char)>,
        control_info: Option<unsafe extern "C" fn(*mut c_void, u32, *const c_void)>,
        io_changed: Option<unsafe extern "C" fn(*mut c_void, u32, *mut c_void, u32)>,
        param_changed: Option<unsafe extern "C" fn(*mut c_void, u32, *const c_void)>,
        add_buffer: Option<unsafe extern "C" fn(*mut c_void, *mut PwBuffer)>,
        remove_buffer: Option<unsafe extern "C" fn(*mut c_void, *mut PwBuffer)>,
        process: Option<unsafe extern "C" fn(*mut c_void)>,
        drained: Option<unsafe extern "C" fn(*mut c_void)>,
        command: Option<unsafe extern "C" fn(*mut c_void, *const c_void)>,
        trigger_done: Option<unsafe extern "C" fn(*mut c_void)>,
    }

    type FnPwInit = unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char);
    type FnPwDeinit = unsafe extern "C" fn();
    type FnPwMainLoopNew = unsafe extern "C" fn(*const c_void) -> *mut PwMainLoop;
    type FnPwMainLoopGetLoop = unsafe extern "C" fn(*mut PwMainLoop) -> *mut PwLoop;
    type FnPwMainLoopRun = unsafe extern "C" fn(*mut PwMainLoop) -> c_int;
    type FnPwMainLoopQuit = unsafe extern "C" fn(*mut PwMainLoop) -> c_int;
    type FnPwMainLoopDestroy = unsafe extern "C" fn(*mut PwMainLoop);
    type FnPwPropertiesNew = unsafe extern "C" fn(*const c_char, ...) -> *mut PwProperties;
    type FnPwPropertiesSet =
        unsafe extern "C" fn(*mut PwProperties, *const c_char, *const c_char) -> c_int;
    type FnPwStreamNewSimple = unsafe extern "C" fn(
        *mut PwLoop,
        *const c_char,
        *mut PwProperties,
        *const PwStreamEvents,
        *mut c_void,
    ) -> *mut PwStream;
    type FnPwStreamConnect =
        unsafe extern "C" fn(*mut PwStream, u32, u32, u32, *mut *const c_void, u32) -> c_int;
    type FnPwStreamDisconnect = unsafe extern "C" fn(*mut PwStream) -> c_int;
    type FnPwStreamDestroy = unsafe extern "C" fn(*mut PwStream);
    type FnPwStreamDequeueBuffer = unsafe extern "C" fn(*mut PwStream) -> *mut PwBuffer;
    type FnPwStreamQueueBuffer = unsafe extern "C" fn(*mut PwStream, *mut PwBuffer) -> c_int;

    struct PipeWireSymbols {
        lib_handle: *mut c_void,
        pw_init: FnPwInit,
        pw_deinit: FnPwDeinit,
        main_loop_new: FnPwMainLoopNew,
        main_loop_get_loop: FnPwMainLoopGetLoop,
        main_loop_run: FnPwMainLoopRun,
        main_loop_quit: FnPwMainLoopQuit,
        main_loop_destroy: FnPwMainLoopDestroy,
        properties_new: FnPwPropertiesNew,
        properties_set: FnPwPropertiesSet,
        stream_new_simple: FnPwStreamNewSimple,
        stream_connect: FnPwStreamConnect,
        stream_disconnect: FnPwStreamDisconnect,
        stream_destroy: FnPwStreamDestroy,
        stream_dequeue_buffer: FnPwStreamDequeueBuffer,
        stream_queue_buffer: FnPwStreamQueueBuffer,
    }

    // SAFETY: `lib_handle` and resolved PipeWire symbols are immutable process-wide DSO pointers
    // and `lib_handle` is only closed once when the final `Arc<PipeWireSymbols>` drops.
    unsafe impl Send for PipeWireSymbols {}
    // SAFETY: All function pointers are stateless and `lib_handle` is not mutated until `Drop`.
    unsafe impl Sync for PipeWireSymbols {}

    impl PipeWireSymbols {
        fn load() -> Result<Self, IoError> {
            // SAFETY: `c"libpipewire-0.3.so.0"` is a static NUL-terminated string.
            let lib_handle = unsafe {
                libc::dlopen(
                    c"libpipewire-0.3.so.0".as_ptr(),
                    libc::RTLD_NOW | libc::RTLD_LOCAL,
                )
            };
            if lib_handle.is_null() {
                return Err(IoError::LibraryLoadFailed("libpipewire-0.3.so.0"));
            }
            let res = unsafe {
                Ok(Self {
                    lib_handle,
                    pw_init: resolve_sym(lib_handle, c"pw_init", "pw_init")?,
                    pw_deinit: resolve_sym(lib_handle, c"pw_deinit", "pw_deinit")?,
                    main_loop_new: resolve_sym(
                        lib_handle,
                        c"pw_main_loop_new",
                        "pw_main_loop_new",
                    )?,
                    main_loop_get_loop: resolve_sym(
                        lib_handle,
                        c"pw_main_loop_get_loop",
                        "pw_main_loop_get_loop",
                    )?,
                    main_loop_run: resolve_sym(
                        lib_handle,
                        c"pw_main_loop_run",
                        "pw_main_loop_run",
                    )?,
                    main_loop_quit: resolve_sym(
                        lib_handle,
                        c"pw_main_loop_quit",
                        "pw_main_loop_quit",
                    )?,
                    main_loop_destroy: resolve_sym(
                        lib_handle,
                        c"pw_main_loop_destroy",
                        "pw_main_loop_destroy",
                    )?,
                    properties_new: resolve_sym(
                        lib_handle,
                        c"pw_properties_new",
                        "pw_properties_new",
                    )?,
                    properties_set: resolve_sym(
                        lib_handle,
                        c"pw_properties_set",
                        "pw_properties_set",
                    )?,
                    stream_new_simple: resolve_sym(
                        lib_handle,
                        c"pw_stream_new_simple",
                        "pw_stream_new_simple",
                    )?,
                    stream_connect: resolve_sym(
                        lib_handle,
                        c"pw_stream_connect",
                        "pw_stream_connect",
                    )?,
                    stream_disconnect: resolve_sym(
                        lib_handle,
                        c"pw_stream_disconnect",
                        "pw_stream_disconnect",
                    )?,
                    stream_destroy: resolve_sym(
                        lib_handle,
                        c"pw_stream_destroy",
                        "pw_stream_destroy",
                    )?,
                    stream_dequeue_buffer: resolve_sym(
                        lib_handle,
                        c"pw_stream_dequeue_buffer",
                        "pw_stream_dequeue_buffer",
                    )?,
                    stream_queue_buffer: resolve_sym(
                        lib_handle,
                        c"pw_stream_queue_buffer",
                        "pw_stream_queue_buffer",
                    )?,
                })
            };
            if res.is_err() {
                // SAFETY: `lib_handle` was opened by `dlopen`.
                unsafe {
                    let _ = libc::dlclose(lib_handle);
                }
            }
            res
        }
    }

    impl Drop for PipeWireSymbols {
        fn drop(&mut self) {
            if !self.lib_handle.is_null() {
                // SAFETY: `lib_handle` owns a `dlopen` refcount.
                unsafe {
                    let _ = libc::dlclose(self.lib_handle);
                }
                self.lib_handle = null_mut();
            }
        }
    }

    struct PwCallbackContext {
        bridge: SpscBridge,
        stream: *mut PwStream,
        dequeue_buffer: FnPwStreamDequeueBuffer,
        queue_buffer: FnPwStreamQueueBuffer,
        channels: usize,
        frames_per_burst: usize,
        panicked: AtomicBool,
    }

    unsafe extern "C" fn pw_on_process(user_data: *mut c_void) {
        if user_data.is_null() {
            return;
        }
        let ctx = unsafe { &mut *(user_data as *mut PwCallbackContext) };
        let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
            if ctx.stream.is_null() {
                return;
            }
            unsafe {
                let pw_buf = (ctx.dequeue_buffer)(ctx.stream);
                if pw_buf.is_null() {
                    return;
                }
                process_pw_buffer(&mut ctx.bridge, pw_buf, ctx.channels, ctx.frames_per_burst);
                let _ = (ctx.queue_buffer)(ctx.stream, pw_buf);
            }
        }));
        if res.is_err() {
            ctx.panicked.store(true, Ordering::Release);
        }
    }

    struct PwMainLoopPtr(*mut PwMainLoop);
    impl PwMainLoopPtr {
        #[inline]
        fn as_ptr(&self) -> *mut PwMainLoop {
            self.0
        }
    }
    // SAFETY: `pw_main_loop_quit` is thread-safe in PipeWire when stopping the loop.
    unsafe impl Send for PwMainLoopPtr {}
    // SAFETY: `pw_main_loop_quit` is explicitly designed for cross-thread loop wakeup.
    unsafe impl Sync for PwMainLoopPtr {}

    struct PipeWireBackend {
        syms: std::sync::Arc<PipeWireSymbols>,
        main_loop: PwMainLoopPtr,
        stream: *mut PwStream,
        ctx_ptr: *mut PwCallbackContext,
        events: Box<PwStreamEvents>,
        worker: Option<JoinHandle<()>>,
        running: std::sync::Arc<AtomicBool>,
    }

    // SAFETY: `PipeWireBackend` exclusively owns the PipeWire loop, stream, and context.
    unsafe impl Send for PipeWireBackend {}

    impl PipeWireBackend {
        fn open(
            config: AudioStreamConfig,
            bridge: SpscBridge,
        ) -> Result<Self, (IoError, SpscBridge)> {
            let syms = match PipeWireSymbols::load() {
                Ok(s) => std::sync::Arc::new(s),
                Err(err) => return Err((err, bridge)),
            };
            // SAFETY: `pw_init` accepts null `argc`/`argv`.
            unsafe {
                (syms.pw_init)(null_mut(), null_mut());
            }

            // SAFETY: `pw_main_loop_new(NULL)` creates a default PipeWire main loop.
            let main_loop = unsafe { (syms.main_loop_new)(null_mut()) };
            if main_loop.is_null() {
                unsafe {
                    (syms.pw_deinit)();
                }
                return Err((IoError::DeviceOpenFailed(-1), bridge));
            }

            // SAFETY: `main_loop` is non-null.
            let pw_loop = unsafe { (syms.main_loop_get_loop)(main_loop) };
            // SAFETY: `pw_properties_new(NULL)` allocates an empty property dictionary.
            let props = unsafe { (syms.properties_new)(core::ptr::null()) };
            if !props.is_null() {
                // SAFETY: Static NUL-terminated keys/values.
                unsafe {
                    let _ = (syms.properties_set)(props, c"media.type".as_ptr(), c"Audio".as_ptr());
                    let category = match bridge.direction() {
                        AudioDirection::Capture => c"Capture".as_ptr(),
                        AudioDirection::Render => c"Playback".as_ptr(),
                    };
                    let _ = (syms.properties_set)(props, c"media.category".as_ptr(), category);
                    let _ = (syms.properties_set)(
                        props,
                        c"media.role".as_ptr(),
                        c"Communication".as_ptr(),
                    );
                    if config.exclusive_mode {
                        let _ = (syms.properties_set)(
                            props,
                            c"node.exclusive".as_ptr(),
                            c"true".as_ptr(),
                        );
                    }
                }
            }

            let ctx = Box::new(PwCallbackContext {
                bridge,
                stream: null_mut(),
                dequeue_buffer: syms.stream_dequeue_buffer,
                queue_buffer: syms.stream_queue_buffer,
                channels: config.channels as usize,
                frames_per_burst: config.frames_per_burst as usize,
                panicked: AtomicBool::new(false),
            });
            let ctx_ptr = Box::into_raw(ctx);

            let events = Box::new(PwStreamEvents {
                version: PW_VERSION_STREAM_EVENTS,
                destroy: None,
                state_changed: None,
                control_info: None,
                io_changed: None,
                param_changed: None,
                add_buffer: None,
                remove_buffer: None,
                process: Some(pw_on_process),
                drained: None,
                command: None,
                trigger_done: None,
            });

            // SAFETY: `pw_loop`, `events`, and `ctx_ptr` are valid. `pw_stream_new_simple`
            // takes ownership of `props`.
            let stream = unsafe {
                (syms.stream_new_simple)(
                    pw_loop,
                    c"diam-audio-rt".as_ptr(),
                    props,
                    &*events,
                    ctx_ptr as *mut c_void,
                )
            };
            if stream.is_null() {
                let recovered_bridge = unsafe {
                    let ctx_box = Box::from_raw(ctx_ptr);
                    (syms.main_loop_destroy)(main_loop);
                    (syms.pw_deinit)();
                    ctx_box.bridge
                };
                return Err((IoError::DeviceOpenFailed(-1), recovered_bridge));
            }

            // SAFETY: Stream has not been connected yet so callback is not active.
            unsafe {
                (*ctx_ptr).stream = stream;
            }

            let pod = build_spa_audio_format_pod(config);
            let mut param_ptr: *const c_void = (&pod as *const SpaAudioFormatPod) as *const c_void;
            let direction = match unsafe { (*ctx_ptr).bridge.direction() } {
                AudioDirection::Capture => PW_DIRECTION_INPUT,
                AudioDirection::Render => PW_DIRECTION_OUTPUT,
            };
            let flags =
                PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS;

            // SAFETY: `stream` and `param_ptr` are valid for the duration of `connect`.
            let rc = unsafe {
                (syms.stream_connect)(stream, direction, u32::MAX, flags, &mut param_ptr, 1)
            };
            if rc < 0 {
                let recovered_bridge = unsafe {
                    (syms.stream_destroy)(stream);
                    let ctx_box = Box::from_raw(ctx_ptr);
                    (syms.main_loop_destroy)(main_loop);
                    (syms.pw_deinit)();
                    ctx_box.bridge
                };
                return Err((IoError::StreamInitFailed(rc), recovered_bridge));
            }

            Ok(Self {
                syms,
                main_loop: PwMainLoopPtr(main_loop),
                stream,
                ctx_ptr,
                events,
                worker: None,
                running: std::sync::Arc::new(AtomicBool::new(false)),
            })
        }

        fn start(&mut self) -> Result<(), IoError> {
            if self.running.load(Ordering::Acquire) {
                return Err(IoError::AlreadyRunning);
            }
            let syms = std::sync::Arc::clone(&self.syms);
            let loop_ptr = PwMainLoopPtr(self.main_loop.0);
            let running = std::sync::Arc::clone(&self.running);
            running.store(true, Ordering::Release);

            let handle = std::thread::Builder::new()
                .name("diam-pipewire-rt".to_string())
                .spawn(move || {
                    let _ = request_realtime_sched_fifo(50);
                    // SAFETY: `loop_ptr` is a valid `pw_main_loop` owned by `PipeWireBackend`.
                    unsafe {
                        let _ = (syms.main_loop_run)(loop_ptr.as_ptr());
                    }
                    running.store(false, Ordering::Release);
                })
                .map_err(|_| {
                    self.running.store(false, Ordering::Release);
                    IoError::StreamIoFailed(-1)
                })?;

            self.worker = Some(handle);
            Ok(())
        }

        fn stop(&mut self) -> Result<(), IoError> {
            if !self.running.load(Ordering::Acquire) && self.worker.is_none() {
                return Err(IoError::NotRunning);
            }
            self.running.store(false, Ordering::Release);
            // SAFETY: `pw_main_loop_quit` safely wakes and exits `pw_main_loop_run`.
            unsafe {
                let _ = (self.syms.main_loop_quit)(self.main_loop.0);
            }
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
            Ok(())
        }
    }

    impl Drop for PipeWireBackend {
        fn drop(&mut self) {
            if self.running.load(Ordering::Acquire) || self.worker.is_some() {
                let _ = self.stop();
            }
            // SAFETY: Worker thread has exited, so stream/loop/context teardown is exclusive.
            unsafe {
                if !self.stream.is_null() {
                    let _ = (self.syms.stream_disconnect)(self.stream);
                    (self.syms.stream_destroy)(self.stream);
                    self.stream = null_mut();
                }
                if !self.main_loop.0.is_null() {
                    (self.syms.main_loop_destroy)(self.main_loop.0);
                    self.main_loop.0 = null_mut();
                }
                if !self.ctx_ptr.is_null() {
                    drop(Box::from_raw(self.ctx_ptr));
                    self.ctx_ptr = null_mut();
                }
                let _ = &self.events;
                (self.syms.pw_deinit)();
            }
        }
    }

    // ---- ALSA mmap C ABI structs & function table ----

    #[repr(C)]
    struct SndPcm {
        _private: [u8; 0],
    }

    type FnSndPcmOpen =
        unsafe extern "C" fn(*mut *mut SndPcm, *const c_char, c_int, c_int) -> c_int;
    type FnSndPcmClose = unsafe extern "C" fn(*mut SndPcm) -> c_int;
    type FnSndPcmSetParams =
        unsafe extern "C" fn(*mut SndPcm, c_int, c_int, c_uint, c_uint, c_int, c_uint) -> c_int;
    type FnSndPcmSimple = unsafe extern "C" fn(*mut SndPcm) -> c_int;
    type FnSndPcmAvailUpdate = unsafe extern "C" fn(*mut SndPcm) -> c_long;
    type FnSndPcmWait = unsafe extern "C" fn(*mut SndPcm, c_int) -> c_int;
    type FnSndPcmRecover = unsafe extern "C" fn(*mut SndPcm, c_int, c_int) -> c_int;
    type FnSndPcmMmapBegin = unsafe extern "C" fn(
        *mut SndPcm,
        *mut *const SndPcmChannelArea,
        *mut c_ulong,
        *mut c_ulong,
    ) -> c_int;
    type FnSndPcmMmapCommit = unsafe extern "C" fn(*mut SndPcm, c_ulong, c_ulong) -> c_long;

    struct AlsaSymbols {
        lib_handle: *mut c_void,
        open: FnSndPcmOpen,
        close: FnSndPcmClose,
        set_params: FnSndPcmSetParams,
        prepare: FnSndPcmSimple,
        start: FnSndPcmSimple,
        drop_pcm: FnSndPcmSimple,
        avail_update: FnSndPcmAvailUpdate,
        wait: FnSndPcmWait,
        recover: FnSndPcmRecover,
        mmap_begin: FnSndPcmMmapBegin,
        mmap_commit: FnSndPcmMmapCommit,
    }

    // SAFETY: `lib_handle` and ALSA symbols are process-wide DSO pointers.
    unsafe impl Send for AlsaSymbols {}

    impl AlsaSymbols {
        fn load() -> Result<Self, IoError> {
            // SAFETY: `c"libasound.so.2"` is a static NUL-terminated string.
            let lib_handle = unsafe {
                libc::dlopen(
                    c"libasound.so.2".as_ptr(),
                    libc::RTLD_NOW | libc::RTLD_LOCAL,
                )
            };
            if lib_handle.is_null() {
                return Err(IoError::LibraryLoadFailed("libasound.so.2"));
            }
            let res = unsafe {
                Ok(Self {
                    lib_handle,
                    open: resolve_sym(lib_handle, c"snd_pcm_open", "snd_pcm_open")?,
                    close: resolve_sym(lib_handle, c"snd_pcm_close", "snd_pcm_close")?,
                    set_params: resolve_sym(
                        lib_handle,
                        c"snd_pcm_set_params",
                        "snd_pcm_set_params",
                    )?,
                    prepare: resolve_sym(lib_handle, c"snd_pcm_prepare", "snd_pcm_prepare")?,
                    start: resolve_sym(lib_handle, c"snd_pcm_start", "snd_pcm_start")?,
                    drop_pcm: resolve_sym(lib_handle, c"snd_pcm_drop", "snd_pcm_drop")?,
                    avail_update: resolve_sym(
                        lib_handle,
                        c"snd_pcm_avail_update",
                        "snd_pcm_avail_update",
                    )?,
                    wait: resolve_sym(lib_handle, c"snd_pcm_wait", "snd_pcm_wait")?,
                    recover: resolve_sym(lib_handle, c"snd_pcm_recover", "snd_pcm_recover")?,
                    mmap_begin: resolve_sym(
                        lib_handle,
                        c"snd_pcm_mmap_begin",
                        "snd_pcm_mmap_begin",
                    )?,
                    mmap_commit: resolve_sym(
                        lib_handle,
                        c"snd_pcm_mmap_commit",
                        "snd_pcm_mmap_commit",
                    )?,
                })
            };
            if res.is_err() {
                // SAFETY: `lib_handle` was opened by `dlopen`.
                unsafe {
                    let _ = libc::dlclose(lib_handle);
                }
            }
            res
        }
    }

    impl Drop for AlsaSymbols {
        fn drop(&mut self) {
            if !self.lib_handle.is_null() {
                // SAFETY: `lib_handle` owns a `dlopen` refcount.
                unsafe {
                    let _ = libc::dlclose(self.lib_handle);
                }
                self.lib_handle = null_mut();
            }
        }
    }

    struct AlsaPcmPtr(*mut SndPcm);
    // SAFETY: `AlsaPcmPtr` is moved exclusively between `AlsaMmapBackend` and its worker thread.
    unsafe impl Send for AlsaPcmPtr {}

    struct AlsaWorkerState {
        syms: AlsaSymbols,
        pcm: AlsaPcmPtr,
        bridge: SpscBridge,
    }

    impl Drop for AlsaWorkerState {
        fn drop(&mut self) {
            if !self.pcm.0.is_null() {
                // SAFETY: `self.pcm.0` is an open ALSA PCM handle and `self.syms` is live.
                unsafe {
                    let _ = (self.syms.close)(self.pcm.0);
                }
                self.pcm.0 = null_mut();
            }
        }
    }

    struct AlsaMmapBackend {
        syms: Option<AlsaSymbols>,
        pcm: AlsaPcmPtr,
        bridge: Option<SpscBridge>,
        channels: usize,
        frames_per_burst: usize,
        running: std::sync::Arc<AtomicBool>,
        worker: Option<JoinHandle<AlsaWorkerState>>,
    }

    impl AlsaMmapBackend {
        fn open(config: AudioStreamConfig, bridge: SpscBridge) -> Result<Self, IoError> {
            let syms = AlsaSymbols::load()?;
            let stream_dir = match bridge.direction() {
                AudioDirection::Capture => SND_PCM_STREAM_CAPTURE,
                AudioDirection::Render => SND_PCM_STREAM_PLAYBACK,
            };

            let mut pcm: *mut SndPcm = null_mut();
            // SAFETY: Opens the `"default"` ALSA PCM device in non-blocking mode.
            let open_rc =
                unsafe { (syms.open)(&mut pcm, c"default".as_ptr(), stream_dir, SND_PCM_NONBLOCK) };
            if open_rc < 0 || pcm.is_null() {
                return Err(IoError::DeviceOpenFailed(open_rc));
            }

            let latency_us = ((config.frames_per_burst as u64) * 2_000_000
                / (config.sample_rate as u64))
                .max(2_000) as c_uint;

            // SAFETY: `pcm` is valid and open.
            let param_rc = unsafe {
                (syms.set_params)(
                    pcm,
                    SND_PCM_FORMAT_FLOAT_LE,
                    SND_PCM_ACCESS_MMAP_INTERLEAVED,
                    config.channels as c_uint,
                    config.sample_rate as c_uint,
                    1,
                    latency_us,
                )
            };
            if param_rc < 0 {
                unsafe {
                    let _ = (syms.close)(pcm);
                }
                return Err(IoError::StreamInitFailed(param_rc));
            }

            Ok(Self {
                syms: Some(syms),
                pcm: AlsaPcmPtr(pcm),
                bridge: Some(bridge),
                channels: config.channels as usize,
                frames_per_burst: config.frames_per_burst as usize,
                running: std::sync::Arc::new(AtomicBool::new(false)),
                worker: None,
            })
        }

        fn run_mmap_loop(
            syms: AlsaSymbols,
            pcm: AlsaPcmPtr,
            mut bridge: SpscBridge,
            channels: usize,
            frames_per_burst: usize,
            running: std::sync::Arc<AtomicBool>,
        ) -> AlsaWorkerState {
            let _ = request_realtime_sched_fifo(50);

            // SAFETY: `pcm.0` is prepared and started before entering the mmap loop.
            unsafe {
                let _ = (syms.prepare)(pcm.0);
                let _ = (syms.start)(pcm.0);
            }

            while running.load(Ordering::Acquire) {
                // SAFETY: `pcm.0` is a valid ALSA handle; 50 ms wait avoids busy spinning.
                let wait_rc = unsafe { (syms.wait)(pcm.0, 50) };
                if !running.load(Ordering::Acquire) {
                    break;
                }
                if wait_rc < 0 {
                    // SAFETY: Recover from XRUN/suspend without allocating.
                    let _ = unsafe { (syms.recover)(pcm.0, wait_rc, 1) };
                    continue;
                }

                // SAFETY: Query available mmap frames.
                let avail = unsafe { (syms.avail_update)(pcm.0) };
                if avail < 0 {
                    let _ = unsafe { (syms.recover)(pcm.0, avail as c_int, 1) };
                    continue;
                }
                if avail == 0 {
                    continue;
                }

                let mut areas: *const SndPcmChannelArea = null_mut();
                let mut offset: c_ulong = 0;
                let mut frames: c_ulong = (avail as usize).min(frames_per_burst) as c_ulong;

                // SAFETY: `areas`, `offset`, and `frames` are valid out-parameters.
                let begin_rc =
                    unsafe { (syms.mmap_begin)(pcm.0, &mut areas, &mut offset, &mut frames) };
                if begin_rc < 0 {
                    let _ = unsafe { (syms.recover)(pcm.0, begin_rc, 1) };
                    continue;
                }

                if frames > 0 && !areas.is_null() {
                    // SAFETY: `snd_pcm_mmap_begin` grants exclusive access to `[offset..offset+frames]`.
                    unsafe {
                        process_alsa_mmap_areas(
                            &mut bridge,
                            areas,
                            offset as usize,
                            frames as usize,
                            channels,
                        );
                    }
                }

                // SAFETY: Commit the exact `offset` and `frames` returned by `snd_pcm_mmap_begin`.
                let commit_rc = unsafe { (syms.mmap_commit)(pcm.0, offset, frames) };
                if commit_rc < 0 {
                    let _ = unsafe { (syms.recover)(pcm.0, commit_rc as c_int, 1) };
                }
            }

            // SAFETY: Stop PCM stream cleanly before returning state.
            unsafe {
                let _ = (syms.drop_pcm)(pcm.0);
            }

            AlsaWorkerState { syms, pcm, bridge }
        }

        fn start(&mut self) -> Result<(), IoError> {
            if self.running.load(Ordering::Acquire) {
                return Err(IoError::AlreadyRunning);
            }
            let syms = self.syms.take().ok_or(IoError::StreamIoFailed(-1))?;
            let bridge = self.bridge.take().ok_or(IoError::StreamIoFailed(-1))?;
            let pcm = AlsaPcmPtr(self.pcm.0);
            self.pcm.0 = null_mut();

            let running = std::sync::Arc::clone(&self.running);
            running.store(true, Ordering::Release);
            let channels = self.channels;
            let frames_per_burst = self.frames_per_burst;

            let handle = std::thread::Builder::new()
                .name("diam-alsa-rt".to_string())
                .spawn(move || {
                    Self::run_mmap_loop(syms, pcm, bridge, channels, frames_per_burst, running)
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
            if let Some(worker) = self.worker.take() {
                match worker.join() {
                    Ok(mut state) => {
                        let pcm_ptr = state.pcm.0;
                        state.pcm.0 = null_mut();
                        self.pcm = AlsaPcmPtr(pcm_ptr);
                        // Move `syms` and `bridge` out without triggering `AlsaWorkerState::drop` close.
                        let syms = unsafe { core::ptr::read(&state.syms) };
                        let bridge = unsafe { core::ptr::read(&state.bridge) };
                        core::mem::forget(state);
                        self.syms = Some(syms);
                        self.bridge = Some(bridge);
                    }
                    Err(_) => return Err(IoError::StreamIoFailed(-1)),
                }
            }
            Ok(())
        }
    }

    impl Drop for AlsaMmapBackend {
        fn drop(&mut self) {
            if self.running.load(Ordering::Acquire) {
                let _ = self.stop();
            }
            if let Some(syms) = &self.syms
                && !self.pcm.0.is_null()
            {
                // SAFETY: Worker is stopped; close the ALSA PCM handle.
                unsafe {
                    let _ = (syms.close)(self.pcm.0);
                }
                self.pcm.0 = null_mut();
            }
        }
    }

    enum LinuxBackendInner {
        PipeWire(PipeWireBackend),
        Alsa(AlsaMmapBackend),
    }

    /// Low-latency Linux PipeWire / ALSA mmap real-time audio device.
    pub struct PipeWireDevice {
        inner: LinuxBackendInner,
        actual_sample_rate: u32,
        actual_frames_per_burst: u32,
    }

    impl PipeWireDevice {
        /// Opens a PipeWire (with optional ALSA mmap fallback) real-time audio stream.
        pub fn open(config: AudioStreamConfig, bridge: SpscBridge) -> Result<Self, IoError> {
            Self::open_with_kind(config, bridge, LinuxBackendKind::Auto)
        }

        /// Opens a Linux audio stream using the specified [`LinuxBackendKind`].
        pub fn open_with_kind(
            config: AudioStreamConfig,
            bridge: SpscBridge,
            kind: LinuxBackendKind,
        ) -> Result<Self, IoError> {
            config.validate()?;
            let inner = match kind {
                LinuxBackendKind::PipeWire => LinuxBackendInner::PipeWire(
                    PipeWireBackend::open(config, bridge).map_err(|(err, _)| err)?,
                ),
                LinuxBackendKind::AlsaMmap => {
                    LinuxBackendInner::Alsa(AlsaMmapBackend::open(config, bridge)?)
                }
                LinuxBackendKind::Auto => match PipeWireBackend::open(config, bridge) {
                    Ok(pw) => LinuxBackendInner::PipeWire(pw),
                    Err((_, recovered_bridge)) => {
                        LinuxBackendInner::Alsa(AlsaMmapBackend::open(config, recovered_bridge)?)
                    }
                },
            };
            Ok(Self {
                inner,
                actual_sample_rate: config.sample_rate,
                actual_frames_per_burst: config.frames_per_burst,
            })
        }
    }

    impl AudioDevice for PipeWireDevice {
        fn start(&mut self) -> Result<(), IoError> {
            match &mut self.inner {
                LinuxBackendInner::PipeWire(pw) => pw.start(),
                LinuxBackendInner::Alsa(alsa) => alsa.start(),
            }
        }

        fn stop(&mut self) -> Result<(), IoError> {
            match &mut self.inner {
                LinuxBackendInner::PipeWire(pw) => pw.stop(),
                LinuxBackendInner::Alsa(alsa) => alsa.stop(),
            }
        }

        fn is_running(&self) -> bool {
            match &self.inner {
                LinuxBackendInner::PipeWire(pw) => pw.running.load(Ordering::Acquire),
                LinuxBackendInner::Alsa(alsa) => alsa.running.load(Ordering::Acquire),
            }
        }

        fn actual_sample_rate(&self) -> u32 {
            self.actual_sample_rate
        }

        fn actual_frames_per_burst(&self) -> u32 {
            self.actual_frames_per_burst
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod platform {
    use super::*;

    /// Stub Linux PipeWire / ALSA device on non-Linux platforms.
    #[derive(Debug)]
    pub struct PipeWireDevice {
        config: AudioStreamConfig,
    }

    impl PipeWireDevice {
        /// Validates `config` and returns [`IoError::UnsupportedPlatform`] on non-Linux targets.
        pub fn open(config: AudioStreamConfig, _bridge: SpscBridge) -> Result<Self, IoError> {
            config.validate()?;
            Err(IoError::UnsupportedPlatform(
                "PipeWire / ALSA backend is only supported on Linux",
            ))
        }

        /// Validates `config` and returns [`IoError::UnsupportedPlatform`] on non-Linux targets.
        pub fn open_with_kind(
            config: AudioStreamConfig,
            _bridge: SpscBridge,
            _kind: LinuxBackendKind,
        ) -> Result<Self, IoError> {
            config.validate()?;
            Err(IoError::UnsupportedPlatform(
                "PipeWire / ALSA backend is only supported on Linux",
            ))
        }
    }

    impl AudioDevice for PipeWireDevice {
        fn start(&mut self) -> Result<(), IoError> {
            Err(IoError::UnsupportedPlatform(
                "PipeWire / ALSA backend is only supported on Linux",
            ))
        }

        fn stop(&mut self) -> Result<(), IoError> {
            Err(IoError::UnsupportedPlatform(
                "PipeWire / ALSA backend is only supported on Linux",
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

pub use platform::PipeWireDevice;

#[cfg(test)]
mod tests {
    use super::*;
    use diam_audio_core::arena::ArenaPool;
    use diam_audio_core::spsc::SpscRingBuffer;

    #[test]
    fn spa_audio_format_pod_encodes_expected_header_and_rate() {
        let cfg = AudioStreamConfig {
            sample_rate: 48_000,
            channels: 2,
            frames_per_burst: 480,
            ..Default::default()
        };
        let pod = build_spa_audio_format_pod(cfg);
        assert_eq!(core::mem::align_of_val(&pod), 8);
        assert_eq!(pod.words[0], 128);
        assert_eq!(pod.words[1], SPA_TYPE_OBJECT);
        assert_eq!(pod.words[2], SPA_TYPE_OBJECT_FORMAT);
        assert_eq!(pod.words[20], SPA_AUDIO_FORMAT_F32);
        assert_eq!(pod.words[26], 48_000);
        assert_eq!(pod.words[32], 2);
    }

    #[test]
    fn linux_slice_capture_pushes_and_zeroizes_mmap_buffer() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (prod, mut cons) = SpscRingBuffer::new_in_arena(&mut arena)
            .expect("SpscRingBuffer failed")
            .split();

        let mut bridge = SpscBridge::capture(prod);
        let mut mmap_buf = [-0.375_f32; 480];
        let written = process_linux_slice(&mut bridge, &mut mmap_buf);
        assert_eq!(written, 480);
        assert!(mmap_buf.iter().all(|&s| s.to_bits() == 0));

        let mut out = [0.0_f32; 480];
        assert_eq!(cons.pop_slice(&mut out), 480);
        assert!(out.iter().all(|&s| s == -0.375_f32));
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn pipewire_non_linux_returns_unsupported_platform() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (prod, _) = SpscRingBuffer::new_in_arena(&mut arena)
            .expect("SpscRingBuffer failed")
            .split();
        let err = PipeWireDevice::open(AudioStreamConfig::default(), SpscBridge::capture(prod))
            .expect_err("expected UnsupportedPlatform on non-Linux");
        assert!(matches!(err, IoError::UnsupportedPlatform(_)));

        let sched_err = request_realtime_sched_fifo(50).expect_err("expected UnsupportedPlatform");
        assert!(matches!(sched_err, IoError::UnsupportedPlatform(_)));
    }

    #[test]
    fn pipewire_spa_buffer_capture_volatile_zeroizes_all_bytes_including_trailing() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (prod, mut cons) = SpscRingBuffer::new_in_arena(&mut arena)
            .expect("SpscRingBuffer failed")
            .split();

        let mut bridge = SpscBridge::capture(prod);
        // 4 aligned floats (16 bytes) + 3 trailing unaligned bytes = 19 valid bytes at offset 4.
        let mut raw_samples = [0.0_f32; 8];
        raw_samples[1] = 0.25;
        raw_samples[2] = -0.5;
        raw_samples[3] = 0.75;
        raw_samples[4] = -0.125;
        let raw_bytes: &mut [u8] =
            unsafe { core::slice::from_raw_parts_mut(raw_samples.as_mut_ptr() as *mut u8, 32) };
        raw_bytes[20] = 0xAA;
        raw_bytes[21] = 0xBB;
        raw_bytes[22] = 0xCC;

        let mut chunk = SpaChunk {
            offset: 4,
            size: 19,
            stride: 4,
            flags: 0,
        };
        let mut data = SpaData {
            type_: 0,
            flags: 0,
            fd: -1,
            mapoffset: 0,
            maxsize: 32,
            data: raw_bytes.as_mut_ptr() as *mut core::ffi::c_void,
            chunk: &mut chunk,
        };
        let mut spa_buf = SpaBuffer {
            n_metas: 0,
            n_datas: 1,
            metas: core::ptr::null_mut(),
            datas: &mut data,
        };
        let mut pw_buf = PwBuffer {
            buffer: &mut spa_buf,
            user_data: core::ptr::null_mut(),
            size: 0,
            requested: 0,
        };

        // SAFETY: All pointers point to stack structures valid for this call.
        unsafe {
            process_pw_buffer(&mut bridge, &mut pw_buf, 1, 4);
        }

        // All 19 captured bytes [4..23] must be volatile-zeroized before queuing back to PipeWire.
        assert!(raw_bytes[4..23].iter().all(|&b| b == 0));
        let mut popped = [0.0_f32; 4];
        assert_eq!(cons.pop_slice(&mut popped), 4);
        assert_eq!(popped, [0.25, -0.5, 0.75, -0.125]);
    }

    #[test]
    fn alsa_mmap_areas_capture_scrubs_aligned_and_unaligned_buffers() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (prod, mut cons) = SpscRingBuffer::new_in_arena(&mut arena)
            .expect("SpscRingBuffer failed")
            .split();
        let mut bridge = SpscBridge::capture(prod);

        let mut dma = [0.0_f32; 8];
        dma[2] = 0.5;
        dma[3] = -0.25;
        dma[4] = 0.125;
        dma[5] = -0.75;
        let area = SndPcmChannelArea {
            addr: dma.as_mut_ptr() as *mut core::ffi::c_void,
            first: 0,
            step: 32, // 1 channel * 4 bytes * 8 bits
        };

        // SAFETY: `dma` spans 8 frames; offset=2, frames=4 is strictly in bounds.
        unsafe {
            process_alsa_mmap_areas(&mut bridge, &area, 2, 4, 1);
        }
        assert!(dma[2..6].iter().all(|&s| s.to_bits() == 0));

        let mut out = [0.0_f32; 4];
        assert_eq!(cons.pop_slice(&mut out), 4);
        assert_eq!(out, [0.5, -0.25, 0.125, -0.75]);

        // Unaligned fallback must still scrub bytes before `snd_pcm_mmap_commit`.
        let mut unaligned_bytes = [0x5A_u8; 32];
        let unaligned_area = SndPcmChannelArea {
            addr: unaligned_bytes[1..].as_mut_ptr() as *mut core::ffi::c_void,
            first: 0,
            step: 32,
        };
        unsafe {
            process_alsa_mmap_areas(&mut bridge, &unaligned_area, 0, 4, 1);
        }
        assert!(unaligned_bytes[1..17].iter().all(|&b| b == 0));
    }
}
