#![allow(unsafe_code)]

//! Android / GrapheneOS NDK AAudio backend loaded dynamically via `dlopen`/`dlsym`.
//!
//! Zero compile-time NDK `.so` linkage is required. Audio callbacks execute with
//! zero heap allocations and zero locks, transferring `f32` samples directly into
//! [`SpscBridge`] and immediately volatile-zeroizing capture DMA buffers before
//! returning `AAUDIO_CALLBACK_RESULT_CONTINUE`.

use crate::{AudioDevice, AudioDirection, AudioStreamConfig, IoError, SpscBridge};

/// AAudio unspecified / system default device ID (`AAUDIO_UNSPECIFIED = 0`).
pub const AAUDIO_UNSPECIFIED: i32 = 0;

/// AAudio result code indicating success.
pub const AAUDIO_OK: i32 = 0;

/// AAudio result code indicating the audio device was disconnected.
pub const AAUDIO_ERROR_DISCONNECTED: i32 = -899;

/// AAudio output (render) stream direction.
pub const AAUDIO_DIRECTION_OUTPUT: i32 = 0;

/// AAudio input (capture) stream direction.
pub const AAUDIO_DIRECTION_INPUT: i32 = 1;

/// AAudio 32-bit IEEE float PCM format.
pub const AAUDIO_FORMAT_PCM_FLOAT: i32 = 2;

/// AAudio exclusive hardware sharing mode.
pub const AAUDIO_SHARING_MODE_EXCLUSIVE: i32 = 0;

/// AAudio shared mixer mode.
pub const AAUDIO_SHARING_MODE_SHARED: i32 = 1;

/// AAudio low-latency performance mode.
pub const AAUDIO_PERFORMANCE_MODE_LOW_LATENCY: i32 = 12;

/// Return value instructing AAudio to continue invoking the callback.
pub const AAUDIO_CALLBACK_RESULT_CONTINUE: i32 = 0;

/// Return value instructing AAudio to stop invoking the callback.
pub const AAUDIO_CALLBACK_RESULT_STOP: i32 = 1;

#[cfg(any(target_os = "android", test))]
#[repr(C)]
pub struct AAudioStream {
    _private: [u8; 0],
}

#[cfg(any(target_os = "android", test))]
pub(crate) struct AAudioCallbackContext {
    pub(crate) bridge: SpscBridge,
    pub(crate) channels: usize,
    pub(crate) last_error: core::sync::atomic::AtomicI32,
    pub(crate) panicked: core::sync::atomic::AtomicBool,
    pub(crate) reconnect_requested: core::sync::atomic::AtomicBool,
}

#[cfg(any(target_os = "android", test))]
pub(crate) unsafe extern "C" fn aaudio_error_callback(
    _stream: *mut AAudioStream,
    user_data: *mut core::ffi::c_void,
    error: i32,
) {
    if user_data.is_null() {
        return;
    }
    // SAFETY: `user_data` is a valid `AAudioCallbackContext` pointer for the stream's lifetime.
    let ctx = unsafe { &*(user_data as *const AAudioCallbackContext) };
    let _ = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
        ctx.last_error
            .store(error, core::sync::atomic::Ordering::Release);
        if error != AAUDIO_OK {
            ctx.reconnect_requested
                .store(true, core::sync::atomic::Ordering::Release);
        }
    }));
}

/// Selects the AAudio hardware device ID for `direction` (`0` = [`AAUDIO_UNSPECIFIED`]).
#[inline]
pub const fn select_aaudio_device_id(config: AudioStreamConfig, direction: AudioDirection) -> i32 {
    match direction {
        AudioDirection::Capture => config.capture_device_id,
        AudioDirection::Render => config.render_device_id,
    }
}

/// Selects the initial AAudio sharing mode requested by `exclusive_mode`.
#[inline]
pub const fn select_aaudio_sharing_mode(exclusive_mode: bool) -> i32 {
    if exclusive_mode {
        AAUDIO_SHARING_MODE_EXCLUSIVE
    } else {
        AAUDIO_SHARING_MODE_SHARED
    }
}

/// Processes a single AAudio `PCM_FLOAT` buffer slice via [`SpscBridge`].
///
/// For capture streams, samples are pushed into [`diam_audio_core::spsc::SpscProducer`]
/// and `audio_slice` is immediately volatile-zeroized before returning
/// [`AAUDIO_CALLBACK_RESULT_CONTINUE`].
#[cfg(any(target_os = "android", test))]
#[inline]
pub(crate) fn process_aaudio_slice(bridge: &mut SpscBridge, audio_slice: &mut [f32]) -> i32 {
    match bridge.direction() {
        crate::AudioDirection::Capture => {
            let _ = bridge.on_capture_buffer(audio_slice);
        }
        crate::AudioDirection::Render => {
            let _ = bridge.on_render_buffer(audio_slice);
        }
    }
    AAUDIO_CALLBACK_RESULT_CONTINUE
}

#[cfg(target_os = "android")]
mod platform {
    use super::*;
    use crate::AudioDirection;
    use core::ffi::c_void;
    use core::panic::AssertUnwindSafe;
    use core::sync::atomic::{AtomicBool, AtomicI32, Ordering};
    use std::ffi::CStr;

    #[repr(C)]
    pub struct AAudioStreamBuilder {
        _private: [u8; 0],
    }

    type AAudioDataCallback = unsafe extern "C" fn(
        stream: *mut AAudioStream,
        user_data: *mut c_void,
        audio_data: *mut c_void,
        num_frames: i32,
    ) -> i32;

    type AAudioErrorCallback =
        unsafe extern "C" fn(stream: *mut AAudioStream, user_data: *mut c_void, error: i32);

    type FnCreateStreamBuilder = unsafe extern "C" fn(*mut *mut AAudioStreamBuilder) -> i32;
    type FnBuilderSetInt = unsafe extern "C" fn(*mut AAudioStreamBuilder, i32);
    type FnBuilderSetDataCallback =
        unsafe extern "C" fn(*mut AAudioStreamBuilder, Option<AAudioDataCallback>, *mut c_void);
    type FnBuilderSetErrorCallback =
        unsafe extern "C" fn(*mut AAudioStreamBuilder, Option<AAudioErrorCallback>, *mut c_void);
    type FnBuilderOpenStream =
        unsafe extern "C" fn(*mut AAudioStreamBuilder, *mut *mut AAudioStream) -> i32;
    type FnBuilderDelete = unsafe extern "C" fn(*mut AAudioStreamBuilder) -> i32;
    type FnStreamControl = unsafe extern "C" fn(*mut AAudioStream) -> i32;
    type FnStreamQueryInt = unsafe extern "C" fn(*mut AAudioStream) -> i32;

    struct AAudioSymbols {
        lib_handle: *mut c_void,
        create_stream_builder: FnCreateStreamBuilder,
        set_device_id: FnBuilderSetInt,
        set_direction: FnBuilderSetInt,
        set_sample_rate: FnBuilderSetInt,
        set_channel_count: FnBuilderSetInt,
        set_format: FnBuilderSetInt,
        set_sharing_mode: FnBuilderSetInt,
        set_performance_mode: FnBuilderSetInt,
        set_frames_per_data_callback: FnBuilderSetInt,
        set_buffer_capacity_in_frames: FnBuilderSetInt,
        set_data_callback: FnBuilderSetDataCallback,
        set_error_callback: FnBuilderSetErrorCallback,
        open_stream: FnBuilderOpenStream,
        delete_builder: FnBuilderDelete,
        request_start: FnStreamControl,
        request_stop: FnStreamControl,
        get_sample_rate: FnStreamQueryInt,
        get_frames_per_burst: FnStreamQueryInt,
        get_format: FnStreamQueryInt,
        close_stream: FnStreamControl,
    }

    // SAFETY: `lib_handle` and resolved function pointers refer to process-wide
    // `libaaudio.so` symbols valid for the lifetime of the loaded DSO.
    unsafe impl Send for AAudioSymbols {}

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

    impl AAudioSymbols {
        fn load() -> Result<Self, IoError> {
            // SAFETY: `c"libaaudio.so"` is a static NUL-terminated string.
            let lib_handle = unsafe {
                libc::dlopen(c"libaaudio.so".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL)
            };
            if lib_handle.is_null() {
                return Err(IoError::LibraryLoadFailed("libaaudio.so"));
            }

            let load_result = unsafe {
                Ok(Self {
                    lib_handle,
                    create_stream_builder: resolve_sym(
                        lib_handle,
                        c"AAudio_createStreamBuilder",
                        "AAudio_createStreamBuilder",
                    )?,
                    set_device_id: resolve_sym(
                        lib_handle,
                        c"AAudioStreamBuilder_setDeviceId",
                        "AAudioStreamBuilder_setDeviceId",
                    )?,
                    set_direction: resolve_sym(
                        lib_handle,
                        c"AAudioStreamBuilder_setDirection",
                        "AAudioStreamBuilder_setDirection",
                    )?,
                    set_sample_rate: resolve_sym(
                        lib_handle,
                        c"AAudioStreamBuilder_setSampleRate",
                        "AAudioStreamBuilder_setSampleRate",
                    )?,
                    set_channel_count: resolve_sym(
                        lib_handle,
                        c"AAudioStreamBuilder_setChannelCount",
                        "AAudioStreamBuilder_setChannelCount",
                    )?,
                    set_format: resolve_sym(
                        lib_handle,
                        c"AAudioStreamBuilder_setFormat",
                        "AAudioStreamBuilder_setFormat",
                    )?,
                    set_sharing_mode: resolve_sym(
                        lib_handle,
                        c"AAudioStreamBuilder_setSharingMode",
                        "AAudioStreamBuilder_setSharingMode",
                    )?,
                    set_performance_mode: resolve_sym(
                        lib_handle,
                        c"AAudioStreamBuilder_setPerformanceMode",
                        "AAudioStreamBuilder_setPerformanceMode",
                    )?,
                    set_frames_per_data_callback: resolve_sym(
                        lib_handle,
                        c"AAudioStreamBuilder_setFramesPerDataCallback",
                        "AAudioStreamBuilder_setFramesPerDataCallback",
                    )?,
                    set_buffer_capacity_in_frames: resolve_sym(
                        lib_handle,
                        c"AAudioStreamBuilder_setBufferCapacityInFrames",
                        "AAudioStreamBuilder_setBufferCapacityInFrames",
                    )?,
                    set_data_callback: resolve_sym(
                        lib_handle,
                        c"AAudioStreamBuilder_setDataCallback",
                        "AAudioStreamBuilder_setDataCallback",
                    )?,
                    set_error_callback: resolve_sym(
                        lib_handle,
                        c"AAudioStreamBuilder_setErrorCallback",
                        "AAudioStreamBuilder_setErrorCallback",
                    )?,
                    open_stream: resolve_sym(
                        lib_handle,
                        c"AAudioStreamBuilder_openStream",
                        "AAudioStreamBuilder_openStream",
                    )?,
                    delete_builder: resolve_sym(
                        lib_handle,
                        c"AAudioStreamBuilder_delete",
                        "AAudioStreamBuilder_delete",
                    )?,
                    request_start: resolve_sym(
                        lib_handle,
                        c"AAudioStream_requestStart",
                        "AAudioStream_requestStart",
                    )?,
                    request_stop: resolve_sym(
                        lib_handle,
                        c"AAudioStream_requestStop",
                        "AAudioStream_requestStop",
                    )?,
                    get_sample_rate: resolve_sym(
                        lib_handle,
                        c"AAudioStream_getSampleRate",
                        "AAudioStream_getSampleRate",
                    )?,
                    get_frames_per_burst: resolve_sym(
                        lib_handle,
                        c"AAudioStream_getFramesPerBurst",
                        "AAudioStream_getFramesPerBurst",
                    )?,
                    get_format: resolve_sym(
                        lib_handle,
                        c"AAudioStream_getFormat",
                        "AAudioStream_getFormat",
                    )?,
                    close_stream: resolve_sym(
                        lib_handle,
                        c"AAudioStream_close",
                        "AAudioStream_close",
                    )?,
                })
            };

            if load_result.is_err() {
                // SAFETY: `lib_handle` was non-null from `dlopen`.
                unsafe {
                    let _ = libc::dlclose(lib_handle);
                }
            }
            load_result
        }
    }

    impl Drop for AAudioSymbols {
        fn drop(&mut self) {
            if !self.lib_handle.is_null() {
                // SAFETY: `self.lib_handle` was opened by `dlopen` and owns a refcount.
                unsafe {
                    let _ = libc::dlclose(self.lib_handle);
                }
                self.lib_handle = core::ptr::null_mut();
            }
        }
    }

    unsafe extern "C" fn aaudio_data_callback(
        _stream: *mut AAudioStream,
        user_data: *mut c_void,
        audio_data: *mut c_void,
        num_frames: i32,
    ) -> i32 {
        if user_data.is_null() || audio_data.is_null() || num_frames <= 0 {
            return AAUDIO_CALLBACK_RESULT_STOP;
        }
        let ctx = unsafe { &mut *(user_data as *mut AAudioCallbackContext) };
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let Some(total_samples) = (num_frames as usize).checked_mul(ctx.channels) else {
                return AAUDIO_CALLBACK_RESULT_STOP;
            };
            if !(audio_data as usize).is_multiple_of(core::mem::align_of::<f32>()) {
                if ctx.bridge.direction() == AudioDirection::Capture
                    && let Some(total_bytes) =
                        total_samples.checked_mul(core::mem::size_of::<f32>())
                {
                    let byte_ptr = audio_data as *mut u8;
                    // SAFETY: `audio_data` covers `num_frames * channels * 4` bytes for `PCM_FLOAT`.
                    unsafe {
                        for i in 0..total_bytes {
                            core::ptr::write_volatile(byte_ptr.add(i), 0_u8);
                        }
                    }
                    core::sync::atomic::compiler_fence(Ordering::SeqCst);
                }
                return AAUDIO_CALLBACK_RESULT_STOP;
            }
            // SAFETY: AAudio guarantees `audio_data` points to `num_frames * channels`
            // contiguous `f32` samples for the duration of the data callback because
            // the stream was verified to use `AAUDIO_FORMAT_PCM_FLOAT` and alignment was checked.
            let slice =
                unsafe { core::slice::from_raw_parts_mut(audio_data as *mut f32, total_samples) };
            process_aaudio_slice(&mut ctx.bridge, slice)
        }));
        match result {
            Ok(code) => code,
            Err(_) => {
                ctx.panicked.store(true, Ordering::Release);
                AAUDIO_CALLBACK_RESULT_STOP
            }
        }
    }

    fn try_open_stream_with_sharing_mode(
        syms: &AAudioSymbols,
        config: AudioStreamConfig,
        direction: AudioDirection,
        ctx_ptr: *mut AAudioCallbackContext,
        sharing_mode: i32,
    ) -> Result<(*mut AAudioStream, u32, u32), IoError> {
        let mut builder: *mut AAudioStreamBuilder = core::ptr::null_mut();
        // SAFETY: `builder` is a valid out-pointer.
        let rc = unsafe { (syms.create_stream_builder)(&mut builder) };
        if rc != AAUDIO_OK || builder.is_null() {
            return Err(IoError::StreamInitFailed(rc));
        }

        let direction_code = match direction {
            AudioDirection::Capture => AAUDIO_DIRECTION_INPUT,
            AudioDirection::Render => AAUDIO_DIRECTION_OUTPUT,
        };
        let device_id = select_aaudio_device_id(config, direction);

        // SAFETY: `builder` is valid and `ctx_ptr` outlives the stream.
        unsafe {
            if device_id != AAUDIO_UNSPECIFIED {
                (syms.set_device_id)(builder, device_id);
            }
            (syms.set_direction)(builder, direction_code);
            (syms.set_sample_rate)(builder, config.sample_rate as i32);
            (syms.set_channel_count)(builder, config.channels as i32);
            (syms.set_format)(builder, AAUDIO_FORMAT_PCM_FLOAT);
            (syms.set_sharing_mode)(builder, sharing_mode);
            (syms.set_performance_mode)(builder, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
            (syms.set_frames_per_data_callback)(builder, config.frames_per_burst as i32);
            (syms.set_buffer_capacity_in_frames)(
                builder,
                (config.frames_per_burst.saturating_mul(4)) as i32,
            );
            (syms.set_data_callback)(builder, Some(aaudio_data_callback), ctx_ptr as *mut c_void);
            (syms.set_error_callback)(builder, Some(aaudio_error_callback), ctx_ptr as *mut c_void);
        }

        let mut stream: *mut AAudioStream = core::ptr::null_mut();
        // SAFETY: `builder` and `stream` out-pointer are valid.
        let open_rc = unsafe { (syms.open_stream)(builder, &mut stream) };
        // SAFETY: `builder` is always deleted immediately after `openStream`.
        unsafe {
            let _ = (syms.delete_builder)(builder);
        }

        if open_rc != AAUDIO_OK || stream.is_null() {
            return Err(IoError::DeviceOpenFailed(open_rc));
        }

        // Verify negotiated format is PCM_FLOAT before callbacks can run.
        // SAFETY: `stream` is valid and open.
        let (actual_format, actual_rate, actual_burst) = unsafe {
            (
                (syms.get_format)(stream),
                (syms.get_sample_rate)(stream),
                (syms.get_frames_per_burst)(stream),
            )
        };
        if actual_format != AAUDIO_FORMAT_PCM_FLOAT {
            // SAFETY: Close stream before reporting error.
            unsafe {
                let _ = (syms.close_stream)(stream);
            }
            return Err(IoError::StreamInitFailed(actual_format));
        }

        let actual_sample_rate = if actual_rate > 0 {
            actual_rate as u32
        } else {
            config.sample_rate
        };
        let actual_frames_per_burst = if actual_burst > 0 {
            actual_burst as u32
        } else {
            config.frames_per_burst
        };

        Ok((stream, actual_sample_rate, actual_frames_per_burst))
    }

    fn open_stream_with_context(
        syms: &AAudioSymbols,
        config: AudioStreamConfig,
        ctx_ptr: *mut AAudioCallbackContext,
    ) -> Result<(*mut AAudioStream, u32, u32), IoError> {
        // SAFETY: `ctx_ptr` is non-null and no stream callback is running yet.
        let direction = unsafe { (*ctx_ptr).bridge.direction() };
        let primary_mode = select_aaudio_sharing_mode(config.exclusive_mode);
        match try_open_stream_with_sharing_mode(syms, config, direction, ctx_ptr, primary_mode) {
            Ok(opened) => Ok(opened),
            Err(_) if config.exclusive_mode => try_open_stream_with_sharing_mode(
                syms,
                config,
                direction,
                ctx_ptr,
                AAUDIO_SHARING_MODE_SHARED,
            ),
            Err(err) => Err(err),
        }
    }

    /// Low-latency Android / GrapheneOS AAudio stream device.
    pub struct AAudioDevice {
        syms: AAudioSymbols,
        config: AudioStreamConfig,
        stream: *mut AAudioStream,
        ctx_ptr: *mut AAudioCallbackContext,
        running: bool,
        actual_sample_rate: u32,
        actual_frames_per_burst: u32,
        recovery_count: u32,
    }

    // SAFETY: `AAudioDevice` exclusively owns `stream`, `ctx_ptr`, and `syms`.
    unsafe impl Send for AAudioDevice {}

    impl AAudioDevice {
        /// Opens a low-latency exclusive `PCM_FLOAT` AAudio stream bound to `bridge`.
        pub fn open(config: AudioStreamConfig, bridge: SpscBridge) -> Result<Self, IoError> {
            config.validate()?;
            let syms = AAudioSymbols::load()?;

            let ctx = Box::new(AAudioCallbackContext {
                bridge,
                channels: config.channels as usize,
                last_error: AtomicI32::new(AAUDIO_OK),
                panicked: AtomicBool::new(false),
                reconnect_requested: AtomicBool::new(false),
            });
            let ctx_ptr = Box::into_raw(ctx);

            let (stream, actual_sample_rate, actual_frames_per_burst) =
                match open_stream_with_context(&syms, config, ctx_ptr) {
                    Ok(opened) => opened,
                    Err(err) => {
                        // SAFETY: Stream failed to open so callbacks will never run.
                        unsafe {
                            drop(Box::from_raw(ctx_ptr));
                        }
                        return Err(err);
                    }
                };

            Ok(Self {
                syms,
                config,
                stream,
                ctx_ptr,
                running: false,
                actual_sample_rate,
                actual_frames_per_burst,
                recovery_count: 0,
            })
        }

        /// Returns the last error reported by AAudio's error callback, if any.
        pub fn last_callback_error(&self) -> i32 {
            // SAFETY: `ctx_ptr` remains valid for the lifetime of `AAudioDevice`.
            unsafe { (*self.ctx_ptr).last_error.load(Ordering::Acquire) }
        }

        /// Returns `true` if a panic was caught inside the AAudio callback.
        pub fn callback_panicked(&self) -> bool {
            // SAFETY: `ctx_ptr` remains valid for the lifetime of `AAudioDevice`.
            unsafe { (*self.ctx_ptr).panicked.load(Ordering::Acquire) }
        }

        /// Updates capture and render hardware device IDs and hot-swaps the stream
        /// via [`AudioDevice::recover`] without tearing down [`SpscBridge`] or caller DSP state.
        pub fn set_device_ids(
            &mut self,
            capture_device_id: i32,
            render_device_id: i32,
        ) -> Result<(), IoError> {
            self.config.capture_device_id = capture_device_id;
            self.config.render_device_id = render_device_id;
            self.recover()
        }

        /// Returns the active [`AudioStreamConfig`].
        #[inline]
        pub const fn config(&self) -> AudioStreamConfig {
            self.config
        }
    }

    impl AudioDevice for AAudioDevice {
        fn start(&mut self) -> Result<(), IoError> {
            if self.running {
                return Err(IoError::AlreadyRunning);
            }
            if self.stream.is_null() {
                return Err(IoError::DeviceOpenFailed(AAUDIO_ERROR_DISCONNECTED));
            }
            // SAFETY: `self.stream` is valid and stopped.
            let rc = unsafe { (self.syms.request_start)(self.stream) };
            if rc != AAUDIO_OK {
                return Err(IoError::StreamIoFailed(rc));
            }
            self.running = true;
            Ok(())
        }

        fn stop(&mut self) -> Result<(), IoError> {
            if !self.running {
                return Err(IoError::NotRunning);
            }
            if self.stream.is_null() {
                self.running = false;
                return Err(IoError::StreamIoFailed(AAUDIO_ERROR_DISCONNECTED));
            }
            // SAFETY: `self.stream` is valid and running.
            let rc = unsafe { (self.syms.request_stop)(self.stream) };
            self.running = false;
            if rc != AAUDIO_OK {
                return Err(IoError::StreamIoFailed(rc));
            }
            Ok(())
        }

        fn is_running(&self) -> bool {
            self.running
        }

        fn actual_sample_rate(&self) -> u32 {
            self.actual_sample_rate
        }

        fn actual_frames_per_burst(&self) -> u32 {
            self.actual_frames_per_burst
        }

        fn needs_recovery(&self) -> bool {
            if self.ctx_ptr.is_null() {
                return false;
            }
            // SAFETY: `ctx_ptr` remains valid for the lifetime of `AAudioDevice`.
            unsafe { (*self.ctx_ptr).reconnect_requested.load(Ordering::Acquire) }
        }

        fn recover(&mut self) -> Result<(), IoError> {
            let was_running = self.running;
            if self.running {
                let _ = self.stop();
            }
            if !self.stream.is_null() {
                // SAFETY: `AAudioStream_close` stops and joins all AAudio callback
                // threads before returning, guaranteeing exclusive access to `ctx_ptr`.
                unsafe {
                    let _ = (self.syms.close_stream)(self.stream);
                }
                self.stream = core::ptr::null_mut();
            }

            // SAFETY: All callback threads have been joined by `close_stream`, and
            // `ctx_ptr` remains valid across the lifetime of `AAudioDevice`.
            unsafe {
                (*self.ctx_ptr)
                    .reconnect_requested
                    .store(false, Ordering::Release);
                (*self.ctx_ptr)
                    .last_error
                    .store(AAUDIO_OK, Ordering::Release);
                (*self.ctx_ptr).panicked.store(false, Ordering::Release);
            }

            let (stream, actual_rate, actual_burst) =
                open_stream_with_context(&self.syms, self.config, self.ctx_ptr)?;
            self.stream = stream;
            self.actual_sample_rate = actual_rate;
            self.actual_frames_per_burst = actual_burst;
            self.recovery_count = self.recovery_count.saturating_add(1);

            if was_running {
                self.start()?;
            }
            Ok(())
        }

        fn recovery_count(&self) -> u32 {
            self.recovery_count
        }
    }

    impl Drop for AAudioDevice {
        fn drop(&mut self) {
            if self.running {
                let _ = self.stop();
            }
            if !self.stream.is_null() {
                // SAFETY: `AAudioStream_close` stops and joins all AAudio callback
                // threads before returning, making `ctx_ptr` safe to reclaim.
                unsafe {
                    let _ = (self.syms.close_stream)(self.stream);
                }
                self.stream = core::ptr::null_mut();
            }
            if !self.ctx_ptr.is_null() {
                // SAFETY: stream has been closed, so no callbacks can access `ctx_ptr`.
                unsafe {
                    drop(Box::from_raw(self.ctx_ptr));
                }
                self.ctx_ptr = core::ptr::null_mut();
            }
        }
    }
}

#[cfg(not(target_os = "android"))]
mod platform {
    use super::*;

    /// Stub AAudio device on non-Android platforms.
    #[derive(Debug)]
    pub struct AAudioDevice {
        config: AudioStreamConfig,
    }

    impl AAudioDevice {
        /// Validates `config` and returns [`IoError::UnsupportedPlatform`] on non-Android targets.
        pub fn open(config: AudioStreamConfig, _bridge: SpscBridge) -> Result<Self, IoError> {
            config.validate()?;
            Err(IoError::UnsupportedPlatform(
                "AAudio backend is only supported on Android / GrapheneOS",
            ))
        }

        /// Updates capture/render device IDs in config and triggers hot-swap recovery.
        pub fn set_device_ids(
            &mut self,
            capture_device_id: i32,
            render_device_id: i32,
        ) -> Result<(), IoError> {
            self.config.capture_device_id = capture_device_id;
            self.config.render_device_id = render_device_id;
            self.recover()
        }

        /// Returns the active [`AudioStreamConfig`].
        #[inline]
        pub const fn config(&self) -> AudioStreamConfig {
            self.config
        }

        #[cfg(test)]
        pub(super) fn new_stub(config: AudioStreamConfig) -> Self {
            Self { config }
        }
    }

    impl AudioDevice for AAudioDevice {
        fn start(&mut self) -> Result<(), IoError> {
            Err(IoError::UnsupportedPlatform(
                "AAudio backend is only supported on Android / GrapheneOS",
            ))
        }

        fn stop(&mut self) -> Result<(), IoError> {
            Err(IoError::UnsupportedPlatform(
                "AAudio backend is only supported on Android / GrapheneOS",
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

pub use platform::AAudioDevice;

#[cfg(test)]
mod tests {
    use super::*;
    use diam_audio_core::arena::ArenaPool;
    use diam_audio_core::spsc::SpscRingBuffer;

    #[test]
    fn aaudio_callback_slice_pushes_and_zeroizes_capture_buffer() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (prod, mut cons) = SpscRingBuffer::new_in_arena(&mut arena)
            .expect("SpscRingBuffer failed")
            .split();

        let mut bridge = SpscBridge::capture(prod);
        let mut dma_buf = [0.5_f32; 480];
        let rc = process_aaudio_slice(&mut bridge, &mut dma_buf);
        assert_eq!(rc, AAUDIO_CALLBACK_RESULT_CONTINUE);
        assert!(dma_buf.iter().all(|&s| s.to_bits() == 0));

        let mut out = [0.0_f32; 480];
        assert_eq!(cons.pop_slice(&mut out), 480);
        assert!(out.iter().all(|&s| s == 0.5_f32));
    }

    #[cfg(not(target_os = "android"))]
    #[test]
    fn aaudio_non_android_returns_unsupported_platform() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (prod, _) = SpscRingBuffer::new_in_arena(&mut arena)
            .expect("SpscRingBuffer failed")
            .split();
        let err = AAudioDevice::open(AudioStreamConfig::default(), SpscBridge::capture(prod))
            .expect_err("expected UnsupportedPlatform on non-Android");
        assert!(matches!(err, IoError::UnsupportedPlatform(_)));
    }

    #[test]
    fn aaudio_error_callback_triggers_reconnect_on_disconnect() {
        use core::sync::atomic::{AtomicBool, AtomicI32, Ordering};

        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (prod, _) = SpscRingBuffer::new_in_arena(&mut arena)
            .expect("SpscRingBuffer failed")
            .split();

        let mut ctx = AAudioCallbackContext {
            bridge: SpscBridge::capture(prod),
            channels: 1,
            last_error: AtomicI32::new(AAUDIO_OK),
            panicked: AtomicBool::new(false),
            reconnect_requested: AtomicBool::new(false),
        };
        let ctx_ptr = (&mut ctx as *mut AAudioCallbackContext).cast::<core::ffi::c_void>();

        // SAFETY: Null `user_data` must be safely ignored without panicking.
        unsafe {
            aaudio_error_callback(
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                AAUDIO_ERROR_DISCONNECTED,
            );
        }

        // SAFETY: `ctx_ptr` points to a valid `AAudioCallbackContext`.
        unsafe {
            aaudio_error_callback(core::ptr::null_mut(), ctx_ptr, AAUDIO_OK);
        }
        assert_eq!(ctx.last_error.load(Ordering::Acquire), AAUDIO_OK);
        assert!(!ctx.reconnect_requested.load(Ordering::Acquire));

        // SAFETY: `ctx_ptr` points to a valid `AAudioCallbackContext`.
        unsafe {
            aaudio_error_callback(core::ptr::null_mut(), ctx_ptr, AAUDIO_ERROR_DISCONNECTED);
        }
        assert_eq!(
            ctx.last_error.load(Ordering::Acquire),
            AAUDIO_ERROR_DISCONNECTED
        );
        assert!(ctx.reconnect_requested.load(Ordering::Acquire));
        assert!(!ctx.panicked.load(Ordering::Acquire));
    }

    #[test]
    fn aaudio_slice_processing_preserves_spsc_across_simulated_recovery() {
        use core::sync::atomic::{AtomicBool, AtomicI32, Ordering};

        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (prod, mut cons) = SpscRingBuffer::new_in_arena(&mut arena)
            .expect("SpscRingBuffer failed")
            .split();

        let mut ctx = AAudioCallbackContext {
            bridge: SpscBridge::capture(prod),
            channels: 1,
            last_error: AtomicI32::new(AAUDIO_OK),
            panicked: AtomicBool::new(false),
            reconnect_requested: AtomicBool::new(false),
        };

        let mut pre_disconnect = vec![0.25_f32; 240 * ctx.channels];
        assert_eq!(
            process_aaudio_slice(&mut ctx.bridge, &mut pre_disconnect),
            AAUDIO_CALLBACK_RESULT_CONTINUE
        );
        assert!(pre_disconnect.iter().all(|&s| s.to_bits() == 0));

        // Simulate disconnect error callback followed by host-side flag reset during recovery.
        let ctx_ptr = (&mut ctx as *mut AAudioCallbackContext).cast::<core::ffi::c_void>();
        // SAFETY: `ctx_ptr` points to a valid `AAudioCallbackContext`.
        unsafe {
            aaudio_error_callback(core::ptr::null_mut(), ctx_ptr, AAUDIO_ERROR_DISCONNECTED);
        }
        assert!(ctx.reconnect_requested.load(Ordering::Acquire));

        ctx.reconnect_requested.store(false, Ordering::Release);
        ctx.last_error.store(AAUDIO_OK, Ordering::Release);
        ctx.panicked.store(false, Ordering::Release);

        // Post-recovery slice continues pushing through the exact same `SpscBridge`.
        let mut post_recovery = vec![0.75_f32; 240 * ctx.channels];
        assert_eq!(
            process_aaudio_slice(&mut ctx.bridge, &mut post_recovery),
            AAUDIO_CALLBACK_RESULT_CONTINUE
        );
        assert!(post_recovery.iter().all(|&s| s.to_bits() == 0));

        let mut drained = [0.0_f32; 480];
        assert_eq!(cons.pop_slice(&mut drained), 480);
        assert!(drained[..240].iter().all(|&s| s == 0.25_f32));
        assert!(drained[240..].iter().all(|&s| s == 0.75_f32));
    }

    #[test]
    fn aaudio_device_id_routing_and_sharing_mode_selection() {
        let default_cfg = AudioStreamConfig::default();
        assert_eq!(
            select_aaudio_device_id(default_cfg, AudioDirection::Capture),
            AAUDIO_UNSPECIFIED
        );
        assert_eq!(
            select_aaudio_device_id(default_cfg, AudioDirection::Render),
            AAUDIO_UNSPECIFIED
        );
        assert_eq!(
            select_aaudio_sharing_mode(default_cfg.exclusive_mode),
            AAUDIO_SHARING_MODE_SHARED
        );

        let routed_cfg = AudioStreamConfig {
            capture_device_id: 17,
            render_device_id: 42,
            exclusive_mode: true,
            ..default_cfg
        };
        assert_eq!(
            select_aaudio_device_id(routed_cfg, AudioDirection::Capture),
            17
        );
        assert_eq!(
            select_aaudio_device_id(routed_cfg, AudioDirection::Render),
            42
        );
        assert_eq!(
            select_aaudio_sharing_mode(routed_cfg.exclusive_mode),
            AAUDIO_SHARING_MODE_EXCLUSIVE
        );
    }

    #[test]
    fn aaudio_render_slice_zeroizes_underrun_tail() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (mut prod, cons) = SpscRingBuffer::new_in_arena(&mut arena)
            .expect("SpscRingBuffer failed")
            .split();

        let src = [0.3_f32, -0.6, 0.9, -0.15];
        assert_eq!(prod.push_slice(&src), 4);

        let mut bridge = SpscBridge::render(cons);
        let mut dma_out = [9.5_f32; 8];
        let rc = process_aaudio_slice(&mut bridge, &mut dma_out);
        assert_eq!(rc, AAUDIO_CALLBACK_RESULT_CONTINUE);
        assert_eq!(&dma_out[..4], &src);
        assert!(dma_out[4..].iter().all(|&s| s.to_bits() == 0));
    }

    #[cfg(not(target_os = "android"))]
    #[test]
    fn aaudio_set_device_ids_updates_config_and_invokes_recover() {
        let mut dev = AAudioDevice::new_stub(AudioStreamConfig::default());
        assert_eq!(dev.config().capture_device_id, AAUDIO_UNSPECIFIED);
        assert_eq!(dev.config().render_device_id, AAUDIO_UNSPECIFIED);
        assert_eq!(dev.set_device_ids(101, 202), Ok(()));
        assert_eq!(dev.config().capture_device_id, 101);
        assert_eq!(dev.config().render_device_id, 202);
    }
}
