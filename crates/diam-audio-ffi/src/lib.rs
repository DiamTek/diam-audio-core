#![deny(unsafe_code)]

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;

use diam_audio_core::{Error as CoreError, PipelineConfig, PopOutcome};

/// Live opaque pipeline handle registry protecting `diam_pipeline_destroy` against
/// double-destroy and concurrent multi-threaded destroy races without touching hot-path audio.
static LIVE_PIPELINE_HANDLES: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());

#[inline]
fn register_live_handle(ptr: *mut DiamPipeline) {
    if let Ok(mut guard) = LIVE_PIPELINE_HANDLES.lock() {
        guard.insert(ptr as usize);
    }
}

#[inline]
fn take_live_handle(ptr: *mut DiamPipeline) -> bool {
    match LIVE_PIPELINE_HANDLES.lock() {
        Ok(mut guard) => guard.remove(&(ptr as usize)),
        Err(poisoned) => poisoned.into_inner().remove(&(ptr as usize)),
    }
}

#[cfg(feature = "io-aaudio")]
pub use diam_audio_io as io;

/// C11 ABI version matching `DIAM_AUDIO_ABI_VERSION` in `include/diamaudio.h`.
pub const DIAM_AUDIO_ABI_VERSION: u32 = diam_audio_core::ABI_VERSION;

/// Status codes matching `DiamStatus` in `include/diamaudio.h`.
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiamStatus {
    DIAM_OK = 0,
    DIAM_ERR_INVALID_ARG = -1,
    DIAM_ERR_ALLOC_FAILED = -2,
    DIAM_ERR_BUFFER_TOO_SMALL = -3,
    DIAM_ERR_UNSUPPORTED_RATE = -4,
    DIAM_ERR_CORRUPT_PACKET = -5,
    DIAM_ERR_ABI_MISMATCH = -6,
    DIAM_ERR_INTERNAL_PANIC = -99,
}

impl From<CoreError> for DiamStatus {
    #[inline]
    fn from(err: CoreError) -> Self {
        match err {
            CoreError::InvalidArg => Self::DIAM_ERR_INVALID_ARG,
            CoreError::AllocFailed => Self::DIAM_ERR_ALLOC_FAILED,
            CoreError::BufferTooSmall => Self::DIAM_ERR_BUFFER_TOO_SMALL,
            CoreError::UnsupportedRate => Self::DIAM_ERR_UNSUPPORTED_RATE,
            CoreError::CorruptPacket => Self::DIAM_ERR_CORRUPT_PACKET,
            CoreError::AbiMismatch => Self::DIAM_ERR_ABI_MISMATCH,
            CoreError::InternalPanic => Self::DIAM_ERR_INTERNAL_PANIC,
        }
    }
}

/// Diagnostic bitmask flags matching `DiamDiagFlags` in `include/diamaudio.h`.
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiamDiagFlags {
    DIAM_FLAG_MLOCK_ACTIVE = 1 << 0,
    DIAM_FLAG_MLOCK_DEGRADED = 1 << 1,
    DIAM_FLAG_SIMD_AVX2 = 1 << 2,
    DIAM_FLAG_SIMD_NEON = 1 << 3,
    DIAM_FLAG_PRIVACY_STRICT = 1 << 4,
}

/// Jitter buffer playout outcome matching `DiamJitterOutcome` in `include/diamaudio.h`.
#[allow(non_camel_case_types)]
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiamJitterOutcome {
    DIAM_JITTER_BUFFERING = 0,
    DIAM_JITTER_DECODED = 1,
    DIAM_JITTER_FEC = 2,
    DIAM_JITTER_PLC = 3,
}

/// Opaque pipeline handle exposed across the C11 ABI.
#[repr(C)]
pub struct DiamPipeline {
    inner: diam_audio_core::DiamPipeline,
}

#[inline]
fn is_aligned_for<T>(ptr: *const T) -> bool {
    (ptr as usize).is_multiple_of(core::mem::align_of::<T>())
}

#[inline]
fn ranges_overlap(a_start: usize, a_len: usize, b_start: usize, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let a_end = a_start.saturating_add(a_len);
    let b_end = b_start.saturating_add(b_len);
    a_start < b_end && b_start < a_end
}

#[inline(never)]
#[allow(clippy::large_unopt_stack_frames)]
fn create_boxed_pipeline(cfg: PipelineConfig) -> Result<Box<DiamPipeline>, CoreError> {
    let inner = diam_audio_core::DiamPipeline::new(cfg)?;
    Ok(Box::new(DiamPipeline { inner }))
}

/// Returns `DIAM_AUDIO_ABI_VERSION` so callers can verify binary compatibility.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub extern "C" fn diam_abi_version() -> u32 {
    catch_unwind(AssertUnwindSafe(|| DIAM_AUDIO_ABI_VERSION)).unwrap_or(0)
}

/// Creates a page-locked, zeroized real-time DSP + Opus pipeline instance.
///
/// # Safety
///
/// `out_pipeline` must be a valid, non-null, properly aligned writable pointer to a
/// `*mut DiamPipeline`. On success, the caller owns the returned handle and must free it
/// exactly once via [`diam_pipeline_destroy`].
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn diam_pipeline_create(
    abi_version: u32,
    input_sample_rate: u32,
    channels: u32,
    frame_ms: u32,
    bitrate_bps: u32,
    fixed_packet_bytes: u32,
    privacy_strict: u8,
    out_pipeline: *mut *mut DiamPipeline,
) -> DiamStatus {
    catch_unwind(AssertUnwindSafe(|| {
        if out_pipeline.is_null() || !is_aligned_for(out_pipeline) {
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }
        unsafe {
            *out_pipeline = core::ptr::null_mut();
        }
        if abi_version != DIAM_AUDIO_ABI_VERSION {
            return DiamStatus::DIAM_ERR_ABI_MISMATCH;
        }

        let cfg = PipelineConfig {
            input_sample_rate,
            channels,
            frame_ms,
            bitrate_bps,
            fixed_packet_bytes,
            privacy_strict: privacy_strict != 0,
            bypass_vocal_eq: false,
        };

        match create_boxed_pipeline(cfg) {
            Ok(boxed) => {
                let ptr = Box::into_raw(boxed);
                register_live_handle(ptr);
                unsafe {
                    *out_pipeline = ptr;
                }
                DiamStatus::DIAM_OK
            }
            Err(err) => DiamStatus::from(err),
        }
    }))
    .unwrap_or(DiamStatus::DIAM_ERR_INTERNAL_PANIC)
}

/// Returns the bitmask of `DiamDiagFlags` active on this pipeline (or `0` if `pipeline` is NULL).
///
/// # Safety
///
/// If `pipeline` is non-null, it must point to a valid, live [`DiamPipeline`] created by
/// [`diam_pipeline_create`] and must not be concurrently mutated or destroyed.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn diam_pipeline_diag_flags(pipeline: *const DiamPipeline) -> u32 {
    catch_unwind(AssertUnwindSafe(|| {
        if pipeline.is_null() || !is_aligned_for(pipeline) {
            return 0;
        }
        unsafe { (&*pipeline).inner.diag_flags() }
    }))
    .unwrap_or(0)
}

/// Real-time safe encode path:
/// - Zero allocations, zero mutexes, zero syscalls.
/// - Mutates & zeroizes `near_end_pcm` in-place before returning when `privacy_strict == 1`.
/// - `far_end_ref` may be NULL if AEC is disabled for this frame.
///
/// # Safety
///
/// - `pipeline` must be a valid, uniquely accessed [`DiamPipeline`] pointer.
/// - `near_end_pcm` must point to `num_samples_per_channel * channels` writable `f32` samples.
/// - If `far_end_ref` is non-null, it must point to `num_samples_per_channel * channels` readable `f32` samples and must not alias `near_end_pcm` or `out_packet`.
/// - `out_packet` must point to `out_packet_cap` writable bytes and must not alias `near_end_pcm`.
/// - `out_bytes_written` must be a valid, aligned writable `usize` pointer.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn diam_pipeline_process_encode(
    pipeline: *mut DiamPipeline,
    near_end_pcm: *mut f32,
    far_end_ref: *const f32,
    num_samples_per_channel: usize,
    out_packet: *mut u8,
    out_packet_cap: usize,
    out_bytes_written: *mut usize,
) -> DiamStatus {
    catch_unwind(AssertUnwindSafe(|| {
        if pipeline.is_null()
            || !is_aligned_for(pipeline)
            || near_end_pcm.is_null()
            || !is_aligned_for(near_end_pcm)
            || out_packet.is_null()
            || out_bytes_written.is_null()
            || !is_aligned_for(out_bytes_written)
            || out_packet_cap > isize::MAX as usize
        {
            if !out_bytes_written.is_null()
                && is_aligned_for(out_bytes_written)
                && (out_packet.is_null()
                    || out_packet_cap > isize::MAX as usize
                    || !ranges_overlap(
                        out_packet as usize,
                        out_packet_cap,
                        out_bytes_written as usize,
                        core::mem::size_of::<usize>(),
                    ))
            {
                unsafe {
                    *out_bytes_written = 0;
                }
            }
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }
        if !far_end_ref.is_null() && !is_aligned_for(far_end_ref) {
            if !ranges_overlap(
                out_packet as usize,
                out_packet_cap,
                out_bytes_written as usize,
                core::mem::size_of::<usize>(),
            ) {
                unsafe {
                    *out_bytes_written = 0;
                }
            }
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }

        let p = unsafe { &mut *pipeline };
        let cfg = p.inner.state().config;
        let expected_per_channel = cfg.io_samples_per_channel();
        let total_samples = expected_per_channel * (cfg.channels as usize);
        let pcm_bytes = total_samples * core::mem::size_of::<f32>();
        let near_addr = near_end_pcm as usize;
        let out_addr = out_packet as usize;
        let written_addr = out_bytes_written as usize;
        let written_bytes = core::mem::size_of::<usize>();

        if ranges_overlap(near_addr, pcm_bytes, out_addr, out_packet_cap)
            || ranges_overlap(near_addr, pcm_bytes, written_addr, written_bytes)
            || ranges_overlap(out_addr, out_packet_cap, written_addr, written_bytes)
        {
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }
        if !far_end_ref.is_null() {
            let far_addr = far_end_ref as usize;
            if ranges_overlap(near_addr, pcm_bytes, far_addr, pcm_bytes)
                || ranges_overlap(out_addr, out_packet_cap, far_addr, pcm_bytes)
                || ranges_overlap(far_addr, pcm_bytes, written_addr, written_bytes)
            {
                return DiamStatus::DIAM_ERR_INVALID_ARG;
            }
        }

        unsafe {
            *out_bytes_written = 0;
        }
        if num_samples_per_channel != expected_per_channel {
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }

        let near_slice = unsafe { core::slice::from_raw_parts_mut(near_end_pcm, total_samples) };
        let far_slice = if far_end_ref.is_null() {
            None
        } else {
            Some(unsafe { core::slice::from_raw_parts(far_end_ref, total_samples) })
        };
        let out_slice = unsafe { core::slice::from_raw_parts_mut(out_packet, out_packet_cap) };

        match p.inner.process_encode(near_slice, far_slice, out_slice) {
            Ok(written) => {
                unsafe {
                    *out_bytes_written = written;
                }
                DiamStatus::DIAM_OK
            }
            Err(err) => DiamStatus::from(err),
        }
    }))
    .unwrap_or(DiamStatus::DIAM_ERR_INTERNAL_PANIC)
}

/// Real-time safe decode path:
/// - Decodes fixed-size padded Opus packet into interleaved `f32` PCM.
/// - Pass `in_packet == NULL` and `in_packet_len == 0` to invoke Packet Loss Concealment (PLC).
/// - Scrubs `in_packet` in-place if `scrub_input_packet` is non-zero.
///
/// # Safety
///
/// - `pipeline` must be a valid, uniquely accessed [`DiamPipeline`] pointer.
/// - If `in_packet` is non-null, it must point to `in_packet_len` readable (and writable if `scrub_input_packet != 0`) bytes and must not alias `out_pcm`.
/// - `out_pcm` must point to `out_pcm_cap_samples` writable `f32` samples.
/// - `out_samples_written` must be a valid, aligned writable `usize` pointer.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn diam_pipeline_process_decode(
    pipeline: *mut DiamPipeline,
    in_packet: *mut u8,
    in_packet_len: usize,
    scrub_input_packet: u8,
    out_pcm: *mut f32,
    out_pcm_cap_samples: usize,
    out_samples_written: *mut usize,
) -> DiamStatus {
    catch_unwind(AssertUnwindSafe(|| {
        if pipeline.is_null()
            || !is_aligned_for(pipeline)
            || out_pcm.is_null()
            || !is_aligned_for(out_pcm)
            || out_samples_written.is_null()
            || !is_aligned_for(out_samples_written)
            || (in_packet.is_null() && in_packet_len != 0)
            || in_packet_len > isize::MAX as usize
            || out_pcm_cap_samples > (isize::MAX as usize) / core::mem::size_of::<f32>()
        {
            if !out_samples_written.is_null() && is_aligned_for(out_samples_written) {
                let sw_addr = out_samples_written as usize;
                let sw_bytes = core::mem::size_of::<usize>();
                let overlaps_in = !in_packet.is_null()
                    && in_packet_len <= isize::MAX as usize
                    && ranges_overlap(in_packet as usize, in_packet_len, sw_addr, sw_bytes);
                let overlaps_out = !out_pcm.is_null()
                    && out_pcm_cap_samples <= (isize::MAX as usize) / core::mem::size_of::<f32>()
                    && ranges_overlap(
                        out_pcm as usize,
                        out_pcm_cap_samples * core::mem::size_of::<f32>(),
                        sw_addr,
                        sw_bytes,
                    );
                if !overlaps_in && !overlaps_out {
                    unsafe {
                        *out_samples_written = 0;
                    }
                }
            }
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }
        let pcm_bytes = out_pcm_cap_samples * core::mem::size_of::<f32>();
        let sw_addr = out_samples_written as usize;
        let sw_bytes = core::mem::size_of::<usize>();
        if ranges_overlap(out_pcm as usize, pcm_bytes, sw_addr, sw_bytes)
            || (!in_packet.is_null()
                && (ranges_overlap(
                    in_packet as usize,
                    in_packet_len,
                    out_pcm as usize,
                    pcm_bytes,
                ) || ranges_overlap(in_packet as usize, in_packet_len, sw_addr, sw_bytes)))
        {
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }

        unsafe {
            *out_samples_written = 0;
        }

        let p = unsafe { &mut *pipeline };
        let pkt_opt = if in_packet.is_null() {
            None
        } else {
            Some(unsafe { core::slice::from_raw_parts_mut(in_packet, in_packet_len) })
        };
        let out_slice = unsafe { core::slice::from_raw_parts_mut(out_pcm, out_pcm_cap_samples) };

        match p
            .inner
            .process_decode(pkt_opt, scrub_input_packet != 0, out_slice)
        {
            Ok(written) => {
                unsafe {
                    *out_samples_written = written;
                }
                DiamStatus::DIAM_OK
            }
            Err(err) => DiamStatus::from(err),
        }
    }))
    .unwrap_or(DiamStatus::DIAM_ERR_INTERNAL_PANIC)
}

/// Updates SPSC ring-buffer fill level telemetry for fractional clock-drift compensation.
///
/// # Safety
///
/// `pipeline` must be a valid, uniquely accessed [`DiamPipeline`] pointer created by
/// [`diam_pipeline_create`].
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn diam_pipeline_report_buffer_fill(
    pipeline: *mut DiamPipeline,
    current_fill_samples: usize,
    target_fill_samples: usize,
) -> DiamStatus {
    catch_unwind(AssertUnwindSafe(|| {
        if pipeline.is_null() || !is_aligned_for(pipeline) {
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }
        let p = unsafe { &mut *pipeline };
        match p
            .inner
            .report_buffer_fill(current_fill_samples, target_fill_samples)
        {
            Ok(()) => DiamStatus::DIAM_OK,
            Err(err) => DiamStatus::from(err),
        }
    }))
    .unwrap_or(DiamStatus::DIAM_ERR_INTERNAL_PANIC)
}

/// Inserts an encoded packet into the pipeline's arena-backed [`diam_audio_core::JitterBuffer`].
///
/// # Safety
///
/// - `pipeline` must be a valid, uniquely accessed [`DiamPipeline`] pointer.
/// - `in_packet` must point to `in_packet_len` readable bytes.
/// - `out_accepted` may be NULL or point to a valid writable `u8`.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn diam_pipeline_push_jitter_packet(
    pipeline: *mut DiamPipeline,
    seq: u32,
    timestamp_48k: u32,
    arrival_us: u64,
    in_packet: *const u8,
    in_packet_len: usize,
    out_accepted: *mut u8,
) -> DiamStatus {
    catch_unwind(AssertUnwindSafe(|| {
        if pipeline.is_null()
            || !is_aligned_for(pipeline)
            || in_packet.is_null()
            || in_packet_len == 0
            || in_packet_len > isize::MAX as usize
        {
            if !out_accepted.is_null()
                && (in_packet.is_null()
                    || in_packet_len == 0
                    || in_packet_len > isize::MAX as usize
                    || !ranges_overlap(in_packet as usize, in_packet_len, out_accepted as usize, 1))
            {
                unsafe {
                    *out_accepted = 0;
                }
            }
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }
        if !out_accepted.is_null()
            && ranges_overlap(in_packet as usize, in_packet_len, out_accepted as usize, 1)
        {
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }
        if !out_accepted.is_null() {
            unsafe {
                *out_accepted = 0;
            }
        }

        let p = unsafe { &mut *pipeline };
        let pkt = unsafe { core::slice::from_raw_parts(in_packet, in_packet_len) };
        match p
            .inner
            .push_jitter_packet(seq, timestamp_48k, arrival_us, pkt)
        {
            Ok(accepted) => {
                if !out_accepted.is_null() {
                    unsafe {
                        *out_accepted = u8::from(accepted);
                    }
                }
                DiamStatus::DIAM_OK
            }
            Err(err) => DiamStatus::from(err),
        }
    }))
    .unwrap_or(DiamStatus::DIAM_ERR_INTERNAL_PANIC)
}

/// Pops and decodes the next playout frame from the pipeline's arena jitter buffer
/// (invoking in-band LBRR FEC when packet `N` is missing and `N + 1` is buffered, or
/// PLC when both are missing).
///
/// # Safety
///
/// - `pipeline` must be a valid, uniquely accessed [`DiamPipeline`] pointer.
/// - `out_pcm` must point to `out_pcm_cap_samples` aligned writable `f32` samples.
/// - `out_samples_written` must be a valid, aligned writable `usize` pointer.
/// - `out_outcome` may be NULL or a valid, aligned writable `u32` pointer disjoint from `out_pcm` and `out_samples_written`.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn diam_pipeline_pop_jitter_frame(
    pipeline: *mut DiamPipeline,
    out_pcm: *mut f32,
    out_pcm_cap_samples: usize,
    out_samples_written: *mut usize,
    out_outcome: *mut u32,
) -> DiamStatus {
    catch_unwind(AssertUnwindSafe(|| {
        if pipeline.is_null()
            || !is_aligned_for(pipeline)
            || out_pcm.is_null()
            || !is_aligned_for(out_pcm)
            || out_samples_written.is_null()
            || !is_aligned_for(out_samples_written)
            || (!out_outcome.is_null() && !is_aligned_for(out_outcome))
            || out_pcm_cap_samples > (isize::MAX as usize) / core::mem::size_of::<f32>()
        {
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }
        let pcm_bytes = out_pcm_cap_samples * core::mem::size_of::<f32>();
        if ranges_overlap(
            out_pcm as usize,
            pcm_bytes,
            out_samples_written as usize,
            core::mem::size_of::<usize>(),
        ) {
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }
        if !out_outcome.is_null()
            && (ranges_overlap(
                out_pcm as usize,
                pcm_bytes,
                out_outcome as usize,
                core::mem::size_of::<u32>(),
            ) || ranges_overlap(
                out_samples_written as usize,
                core::mem::size_of::<usize>(),
                out_outcome as usize,
                core::mem::size_of::<u32>(),
            ))
        {
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }

        unsafe {
            *out_samples_written = 0;
            if !out_outcome.is_null() {
                *out_outcome = DiamJitterOutcome::DIAM_JITTER_BUFFERING as u32;
            }
        }

        let p = unsafe { &mut *pipeline };
        let out_slice = unsafe { core::slice::from_raw_parts_mut(out_pcm, out_pcm_cap_samples) };
        match p.inner.pop_jitter_frame(out_slice) {
            Ok(outcome) => {
                let (code, written) = match outcome {
                    PopOutcome::Buffering => (DiamJitterOutcome::DIAM_JITTER_BUFFERING, 0),
                    PopOutcome::Decoded(n) => (DiamJitterOutcome::DIAM_JITTER_DECODED, n),
                    PopOutcome::Fec(n) => (DiamJitterOutcome::DIAM_JITTER_FEC, n),
                    PopOutcome::Plc(n) => (DiamJitterOutcome::DIAM_JITTER_PLC, n),
                };
                unsafe {
                    *out_samples_written = written;
                    if !out_outcome.is_null() {
                        *out_outcome = code as u32;
                    }
                }
                DiamStatus::DIAM_OK
            }
            Err(err) => DiamStatus::from(err),
        }
    }))
    .unwrap_or(DiamStatus::DIAM_ERR_INTERNAL_PANIC)
}

/// Updates hardware capture/render routing device IDs (`0` = unspecified/default) on `pipeline`
/// without tearing down cryptographic or DSP state.
///
/// # Safety
///
/// `pipeline` must be a valid, uniquely accessed [`DiamPipeline`] pointer.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn diam_pipeline_set_audio_route_device_ids(
    pipeline: *mut DiamPipeline,
    capture_device_id: i32,
    render_device_id: i32,
) -> DiamStatus {
    catch_unwind(AssertUnwindSafe(|| {
        if pipeline.is_null() || !is_aligned_for(pipeline) {
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }
        let p = unsafe { &mut *pipeline };
        p.inner
            .set_audio_route_device_ids(capture_device_id, render_device_id);
        DiamStatus::DIAM_OK
    }))
    .unwrap_or(DiamStatus::DIAM_ERR_INTERNAL_PANIC)
}

/// Reads the currently configured hardware capture and render routing device IDs on `pipeline`.
///
/// # Safety
///
/// - `pipeline` must be a valid [`DiamPipeline`] pointer.
/// - `out_capture_device_id` and `out_render_device_id` may be NULL or valid, aligned writable `i32` pointers.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn diam_pipeline_get_audio_route_device_ids(
    pipeline: *const DiamPipeline,
    out_capture_device_id: *mut i32,
    out_render_device_id: *mut i32,
) -> DiamStatus {
    catch_unwind(AssertUnwindSafe(|| {
        if pipeline.is_null() || !is_aligned_for(pipeline) {
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }
        if (!out_capture_device_id.is_null() && !is_aligned_for(out_capture_device_id))
            || (!out_render_device_id.is_null() && !is_aligned_for(out_render_device_id))
        {
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }
        if !out_capture_device_id.is_null()
            && !out_render_device_id.is_null()
            && ranges_overlap(
                out_capture_device_id as usize,
                core::mem::size_of::<i32>(),
                out_render_device_id as usize,
                core::mem::size_of::<i32>(),
            )
        {
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }
        let p = unsafe { &*pipeline };
        let (cap_id, ren_id) = p.inner.audio_route_device_ids();
        if !out_capture_device_id.is_null() {
            unsafe {
                *out_capture_device_id = cap_id;
            }
        }
        if !out_render_device_id.is_null() {
            unsafe {
                *out_render_device_id = ren_id;
            }
        }
        DiamStatus::DIAM_OK
    }))
    .unwrap_or(DiamStatus::DIAM_ERR_INTERNAL_PANIC)
}

/// Resets all filter states and scrubs intermediate scratchpads without reallocating.
///
/// # Safety
///
/// `pipeline` must be a valid, uniquely accessed [`DiamPipeline`] pointer created by
/// [`diam_pipeline_create`].
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn diam_pipeline_reset(pipeline: *mut DiamPipeline) -> DiamStatus {
    catch_unwind(AssertUnwindSafe(|| {
        if pipeline.is_null() || !is_aligned_for(pipeline) {
            return DiamStatus::DIAM_ERR_INVALID_ARG;
        }
        let p = unsafe { &mut *pipeline };
        match p.inner.reset() {
            Ok(()) => DiamStatus::DIAM_OK,
            Err(err) => DiamStatus::from(err),
        }
    }))
    .unwrap_or(DiamStatus::DIAM_ERR_INTERNAL_PANIC)
}

/// Volatile-zeroizes the entire 256 KiB arena, unlocks pages, and frees pipeline memory.
/// Safe against double-destroy and concurrent destroy races via live-handle tracking.
///
/// # Safety
///
/// `pipeline` must be either NULL or a pointer previously returned by [`diam_pipeline_create`]
/// that is not currently executing inside another real-time call.
#[unsafe(no_mangle)]
#[allow(unsafe_code)]
pub unsafe extern "C" fn diam_pipeline_destroy(pipeline: *mut DiamPipeline) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !pipeline.is_null() && is_aligned_for(pipeline) && take_live_handle(pipeline) {
            unsafe {
                drop(Box::from_raw(pipeline));
            }
        }
    }));
}

#[cfg(feature = "android-jni")]
#[allow(unsafe_code)]
mod android_jni {
    use super::*;
    use core::ffi::c_void;

    pub type JniEnv = *const *const *const c_void;
    pub type JObject = *mut c_void;
    pub type JInt = i32;
    pub type JLong = i64;
    pub type JBoolean = u8;

    const JNI_GET_DIRECT_BUFFER_ADDRESS_IDX: usize = 230;
    const JNI_GET_DIRECT_BUFFER_CAPACITY_IDX: usize = 231;

    type FnGetDirectBufferAddress = unsafe extern "system" fn(JniEnv, JObject) -> *mut c_void;
    type FnGetDirectBufferCapacity = unsafe extern "system" fn(JniEnv, JObject) -> JLong;

    #[inline]
    unsafe fn direct_buffer_raw(env: JniEnv, buf: JObject) -> Option<(*mut u8, usize)> {
        if env.is_null() || buf.is_null() {
            return None;
        }
        let vtable = unsafe { *env };
        if vtable.is_null() {
            return None;
        }
        let raw_get_addr = unsafe { *vtable.add(JNI_GET_DIRECT_BUFFER_ADDRESS_IDX) };
        let raw_get_cap = unsafe { *vtable.add(JNI_GET_DIRECT_BUFFER_CAPACITY_IDX) };
        if raw_get_addr.is_null() || raw_get_cap.is_null() {
            return None;
        }
        let get_addr: FnGetDirectBufferAddress = unsafe { core::mem::transmute(raw_get_addr) };
        let get_cap: FnGetDirectBufferCapacity = unsafe { core::mem::transmute(raw_get_cap) };

        let ptr = unsafe { get_addr(env, buf) };
        let cap = unsafe { get_cap(env, buf) };
        if ptr.is_null() || cap < 0 {
            return None;
        }
        let cap_usize = usize::try_from(cap).ok()?;
        if cap_usize > isize::MAX as usize {
            return None;
        }
        Some((ptr.cast::<u8>(), cap_usize))
    }

    #[inline]
    fn write_status(status_ptr: *mut u8, status_cap: usize, status: DiamStatus) {
        if status_cap >= core::mem::size_of::<i32>() && is_aligned_for(status_ptr.cast::<i32>()) {
            unsafe {
                *status_ptr.cast::<i32>() = status as i32;
            }
        }
    }

    /// Returns `DIAM_AUDIO_ABI_VERSION` for JNI callers.
    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_diamtek_audio_DiamAudio_nativeAbiVersion(
        _env: JniEnv,
        _cls_or_obj: JObject,
    ) -> JInt {
        catch_unwind(AssertUnwindSafe(|| diam_abi_version() as JInt)).unwrap_or(0)
    }

    /// Creates a page-locked, zeroized pipeline instance via JNI.
    ///
    /// # Safety
    ///
    /// `env` must be a valid `JNIEnv*` for the active thread and `status_out` must be null or a
    /// valid direct `java.nio.ByteBuffer` reference of at least 4 bytes.
    #[unsafe(no_mangle)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe extern "system" fn Java_com_diamtek_audio_DiamAudio_nativeCreate(
        env: JniEnv,
        _obj: JObject,
        abi_version: JInt,
        sample_rate: JInt,
        channels: JInt,
        frame_ms: JInt,
        bitrate_bps: JInt,
        fixed_packet_bytes: JInt,
        privacy_strict: JBoolean,
        status_out: JObject,
    ) -> JLong {
        catch_unwind(AssertUnwindSafe(|| {
            let status_buf = unsafe { direct_buffer_raw(env, status_out) };
            let write_out = |status: DiamStatus| {
                if let Some((ptr, cap)) = status_buf {
                    write_status(ptr, cap, status);
                }
            };

            if abi_version < 0
                || sample_rate < 0
                || channels < 0
                || frame_ms < 0
                || bitrate_bps < 0
                || fixed_packet_bytes < 0
            {
                write_out(DiamStatus::DIAM_ERR_INVALID_ARG);
                return 0;
            }

            let mut pipeline: *mut DiamPipeline = core::ptr::null_mut();
            let status = unsafe {
                diam_pipeline_create(
                    abi_version as u32,
                    sample_rate as u32,
                    channels as u32,
                    frame_ms as u32,
                    bitrate_bps as u32,
                    fixed_packet_bytes as u32,
                    u8::from(privacy_strict != 0),
                    &mut pipeline,
                )
            };
            write_out(status);
            if status == DiamStatus::DIAM_OK {
                pipeline as usize as JLong
            } else {
                0
            }
        }))
        .unwrap_or(0)
    }

    /// Returns active diagnostic flags for the pipeline handle.
    ///
    /// # Safety
    ///
    /// `handle` must be `0` or a live pointer returned by `Java_com_diamtek_audio_DiamAudio_nativeCreate`.
    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn Java_com_diamtek_audio_DiamAudio_nativeDiagFlags(
        _env: JniEnv,
        _obj: JObject,
        handle: JLong,
    ) -> JInt {
        catch_unwind(AssertUnwindSafe(|| {
            let ptr = handle as usize as *const DiamPipeline;
            unsafe { diam_pipeline_diag_flags(ptr) as JInt }
        }))
        .unwrap_or(0)
    }

    /// Real-time zero-copy encode over direct `java.nio.ByteBuffer`s.
    ///
    /// # Safety
    ///
    /// `env` must be a valid `JNIEnv*`, `handle` must be a live pipeline handle not concurrently
    /// accessed, and `near_end_pcm` / optional `far_end_ref` / `out_packet` must be direct
    /// `ByteBuffer` references.
    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn Java_com_diamtek_audio_DiamAudio_nativeProcessEncode(
        env: JniEnv,
        _obj: JObject,
        handle: JLong,
        near_end_pcm: JObject,
        far_end_ref: JObject,
        samples_per_channel: JInt,
        out_packet: JObject,
    ) -> JInt {
        catch_unwind(AssertUnwindSafe(|| {
            let pipeline = handle as usize as *mut DiamPipeline;
            if pipeline.is_null() || !is_aligned_for(pipeline) || samples_per_channel <= 0 {
                return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
            }
            let Some((near_ptr, near_cap)) = (unsafe { direct_buffer_raw(env, near_end_pcm) })
            else {
                return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
            };
            let Some((out_ptr, out_cap)) = (unsafe { direct_buffer_raw(env, out_packet) }) else {
                return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
            };

            let channels = unsafe { (*pipeline).inner.state().config.channels as usize };
            let samples_per_ch = samples_per_channel as usize;
            let Some(required_pcm_bytes) = samples_per_ch
                .checked_mul(channels)
                .and_then(|n| n.checked_mul(core::mem::size_of::<f32>()))
            else {
                return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
            };

            if near_cap < required_pcm_bytes || !is_aligned_for(near_ptr.cast::<f32>()) {
                return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
            }

            let far_ptr: *const f32 = if far_end_ref.is_null() {
                core::ptr::null()
            } else {
                let Some((fptr, fcap)) = (unsafe { direct_buffer_raw(env, far_end_ref) }) else {
                    return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
                };
                if fcap < required_pcm_bytes || !is_aligned_for(fptr.cast::<f32>()) {
                    return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
                }
                fptr.cast::<f32>()
            };

            let mut written: usize = 0;
            let status = unsafe {
                diam_pipeline_process_encode(
                    pipeline,
                    near_ptr.cast::<f32>(),
                    far_ptr,
                    samples_per_ch,
                    out_ptr,
                    out_cap,
                    &mut written,
                )
            };
            if status == DiamStatus::DIAM_OK {
                i32::try_from(written).unwrap_or(DiamStatus::DIAM_ERR_INVALID_ARG as JInt)
            } else {
                status as JInt
            }
        }))
        .unwrap_or(DiamStatus::DIAM_ERR_INTERNAL_PANIC as JInt)
    }

    /// Real-time zero-copy decode (or PLC when `in_packet` is null) over direct `ByteBuffer`s.
    ///
    /// # Safety
    ///
    /// `env` must be a valid `JNIEnv*`, `handle` must be a live pipeline handle not concurrently
    /// accessed, and `in_packet` (if non-null) / `out_pcm` must be direct `ByteBuffer` references.
    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn Java_com_diamtek_audio_DiamAudio_nativeProcessDecode(
        env: JniEnv,
        _obj: JObject,
        handle: JLong,
        in_packet: JObject,
        in_packet_len: JInt,
        scrub_input_packet: JBoolean,
        out_pcm: JObject,
    ) -> JInt {
        catch_unwind(AssertUnwindSafe(|| {
            let pipeline = handle as usize as *mut DiamPipeline;
            if pipeline.is_null() || !is_aligned_for(pipeline) || in_packet_len < 0 {
                return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
            }
            let Some((out_ptr, out_cap)) = (unsafe { direct_buffer_raw(env, out_pcm) }) else {
                return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
            };
            if !is_aligned_for(out_ptr.cast::<f32>()) {
                return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
            }

            let (pkt_ptr, pkt_len): (*mut u8, usize) = if in_packet.is_null() {
                if in_packet_len != 0 {
                    return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
                }
                (core::ptr::null_mut(), 0)
            } else {
                let Some((pptr, pcap)) = (unsafe { direct_buffer_raw(env, in_packet) }) else {
                    return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
                };
                let req = in_packet_len as usize;
                if pcap < req {
                    return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
                }
                (pptr, req)
            };

            let out_cap_samples = out_cap / core::mem::size_of::<f32>();
            let mut samples_written: usize = 0;
            let status = unsafe {
                diam_pipeline_process_decode(
                    pipeline,
                    pkt_ptr,
                    pkt_len,
                    u8::from(scrub_input_packet != 0),
                    out_ptr.cast::<f32>(),
                    out_cap_samples,
                    &mut samples_written,
                )
            };
            if status == DiamStatus::DIAM_OK {
                i32::try_from(samples_written).unwrap_or(DiamStatus::DIAM_ERR_INVALID_ARG as JInt)
            } else {
                status as JInt
            }
        }))
        .unwrap_or(DiamStatus::DIAM_ERR_INTERNAL_PANIC as JInt)
    }

    /// Updates ring-buffer fill telemetry for clock-drift compensation.
    ///
    /// # Safety
    ///
    /// `handle` must be `0` or a live pipeline handle not concurrently accessed.
    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn Java_com_diamtek_audio_DiamAudio_nativeReportBufferFill(
        _env: JniEnv,
        _obj: JObject,
        handle: JLong,
        current_fill_samples: JInt,
        target_fill_samples: JInt,
    ) -> JInt {
        catch_unwind(AssertUnwindSafe(|| {
            if current_fill_samples < 0 || target_fill_samples < 0 {
                return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
            }
            let pipeline = handle as usize as *mut DiamPipeline;
            unsafe {
                diam_pipeline_report_buffer_fill(
                    pipeline,
                    current_fill_samples as usize,
                    target_fill_samples as usize,
                ) as JInt
            }
        }))
        .unwrap_or(DiamStatus::DIAM_ERR_INTERNAL_PANIC as JInt)
    }

    /// Resets filter states and scrubs intermediate scratchpads.
    ///
    /// # Safety
    ///
    /// `handle` must be `0` or a live pipeline handle not concurrently accessed.
    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn Java_com_diamtek_audio_DiamAudio_nativeReset(
        _env: JniEnv,
        _obj: JObject,
        handle: JLong,
    ) -> JInt {
        catch_unwind(AssertUnwindSafe(|| {
            let pipeline = handle as usize as *mut DiamPipeline;
            unsafe { diam_pipeline_reset(pipeline) as JInt }
        }))
        .unwrap_or(DiamStatus::DIAM_ERR_INTERNAL_PANIC as JInt)
    }

    /// Inserts a QUIC packet into the pipeline's arena-backed jitter buffer over direct `ByteBuffer`.
    /// Returns `1` if accepted, `0` if suppressed/duplicate, or negative `DiamStatus` on error.
    ///
    /// # Safety
    ///
    /// `env` must be valid, `handle` must be a live pipeline handle not concurrently accessed,
    /// and `in_packet` must be a valid direct `ByteBuffer`.
    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn Java_com_diamtek_audio_DiamAudio_nativePushJitterPacket(
        env: JniEnv,
        _obj: JObject,
        handle: JLong,
        seq: JInt,
        timestamp_48k: JInt,
        arrival_us: JLong,
        in_packet: JObject,
        in_packet_len: JInt,
    ) -> JInt {
        catch_unwind(AssertUnwindSafe(|| {
            let pipeline = handle as usize as *mut DiamPipeline;
            if pipeline.is_null()
                || !is_aligned_for(pipeline)
                || in_packet.is_null()
                || in_packet_len <= 0
                || arrival_us < 0
            {
                return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
            }
            let Some((pkt_ptr, pkt_cap)) = (unsafe { direct_buffer_raw(env, in_packet) }) else {
                return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
            };
            let req = in_packet_len as usize;
            if pkt_cap < req {
                return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
            }
            let mut accepted: u8 = 0;
            let status = unsafe {
                diam_pipeline_push_jitter_packet(
                    pipeline,
                    seq as u32,
                    timestamp_48k as u32,
                    arrival_us as u64,
                    pkt_ptr,
                    req,
                    &mut accepted,
                )
            };
            if status == DiamStatus::DIAM_OK {
                JInt::from(accepted)
            } else {
                status as JInt
            }
        }))
        .unwrap_or(DiamStatus::DIAM_ERR_INTERNAL_PANIC as JInt)
    }

    /// Pops and decodes the next jitter buffer frame into direct `ByteBuffer` `out_pcm`.
    /// Optionally writes `[outcome_u32, samples_written_u32]` into direct `out_meta` (>= 8 bytes).
    /// Returns `samples_written` (`0` during buffering, `>= 0` on success) or negative `DiamStatus`.
    ///
    /// # Safety
    ///
    /// `env` must be valid, `handle` must be live, `out_pcm` must be a direct `ByteBuffer`, and
    /// `out_meta` may be null or a direct `ByteBuffer` of at least 8 bytes.
    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn Java_com_diamtek_audio_DiamAudio_nativePopJitterFrame(
        env: JniEnv,
        _obj: JObject,
        handle: JLong,
        out_pcm: JObject,
        out_meta: JObject,
    ) -> JInt {
        catch_unwind(AssertUnwindSafe(|| {
            let pipeline = handle as usize as *mut DiamPipeline;
            if pipeline.is_null() || !is_aligned_for(pipeline) {
                return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
            }
            let Some((out_ptr, out_cap)) = (unsafe { direct_buffer_raw(env, out_pcm) }) else {
                return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
            };
            if !is_aligned_for(out_ptr.cast::<f32>()) {
                return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
            }
            let meta_buf = if out_meta.is_null() {
                None
            } else {
                let Some((mptr, mcap)) = (unsafe { direct_buffer_raw(env, out_meta) }) else {
                    return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
                };
                if mcap < 8
                    || !is_aligned_for(mptr.cast::<i32>())
                    || ranges_overlap(out_ptr as usize, out_cap, mptr as usize, 8)
                {
                    return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
                }
                Some(mptr.cast::<i32>())
            };

            let out_cap_samples = out_cap / core::mem::size_of::<f32>();
            let mut samples_written: usize = 0;
            let mut outcome: u32 = 0;
            let status = unsafe {
                diam_pipeline_pop_jitter_frame(
                    pipeline,
                    out_ptr.cast::<f32>(),
                    out_cap_samples,
                    &mut samples_written,
                    &mut outcome,
                )
            };
            if status != DiamStatus::DIAM_OK {
                return status as JInt;
            }
            let Ok(samples_i32) = i32::try_from(samples_written) else {
                return DiamStatus::DIAM_ERR_INVALID_ARG as JInt;
            };
            if let Some(mptr) = meta_buf {
                unsafe {
                    *mptr = outcome as i32;
                    *mptr.add(1) = samples_i32;
                }
            }
            samples_i32
        }))
        .unwrap_or(DiamStatus::DIAM_ERR_INTERNAL_PANIC as JInt)
    }

    /// Updates Android/GrapheneOS audio route capture & render device IDs without losing DSP state.
    ///
    /// # Safety
    ///
    /// `handle` must be `0` or a live pipeline handle not concurrently accessed.
    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn Java_com_diamtek_audio_DiamAudio_nativeSetAudioRouteDeviceIds(
        _env: JniEnv,
        _obj: JObject,
        handle: JLong,
        capture_device_id: JInt,
        render_device_id: JInt,
    ) -> JInt {
        catch_unwind(AssertUnwindSafe(|| {
            let pipeline = handle as usize as *mut DiamPipeline;
            unsafe {
                diam_pipeline_set_audio_route_device_ids(
                    pipeline,
                    capture_device_id,
                    render_device_id,
                ) as JInt
            }
        }))
        .unwrap_or(DiamStatus::DIAM_ERR_INTERNAL_PANIC as JInt)
    }

    /// Volatile-zeroizes the 256 KiB arena, unlocks pages, and frees pipeline memory.
    ///
    /// # Safety
    ///
    /// `handle` must be `0` or a live pipeline handle not previously destroyed and not
    /// concurrently accessed.
    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn Java_com_diamtek_audio_DiamAudio_nativeDestroy(
        _env: JniEnv,
        _obj: JObject,
        handle: JLong,
    ) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            let pipeline = handle as usize as *mut DiamPipeline;
            unsafe { diam_pipeline_destroy(pipeline) };
        }));
    }
}

#[cfg(feature = "android-jni")]
pub use android_jni::{
    Java_com_diamtek_audio_DiamAudio_nativeAbiVersion,
    Java_com_diamtek_audio_DiamAudio_nativeCreate, Java_com_diamtek_audio_DiamAudio_nativeDestroy,
    Java_com_diamtek_audio_DiamAudio_nativeDiagFlags,
    Java_com_diamtek_audio_DiamAudio_nativePopJitterFrame,
    Java_com_diamtek_audio_DiamAudio_nativeProcessDecode,
    Java_com_diamtek_audio_DiamAudio_nativeProcessEncode,
    Java_com_diamtek_audio_DiamAudio_nativePushJitterPacket,
    Java_com_diamtek_audio_DiamAudio_nativeReportBufferFill,
    Java_com_diamtek_audio_DiamAudio_nativeReset,
    Java_com_diamtek_audio_DiamAudio_nativeSetAudioRouteDeviceIds,
};

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use core::ptr;

    #[test]
    fn abi_constants_match_header() {
        assert_eq!(diam_abi_version(), 0x0001_0000);
        assert_eq!(DIAM_AUDIO_ABI_VERSION, 0x0001_0000);

        assert_eq!(DiamStatus::DIAM_OK as i32, 0);
        assert_eq!(DiamStatus::DIAM_ERR_INVALID_ARG as i32, -1);
        assert_eq!(DiamStatus::DIAM_ERR_ALLOC_FAILED as i32, -2);
        assert_eq!(DiamStatus::DIAM_ERR_BUFFER_TOO_SMALL as i32, -3);
        assert_eq!(DiamStatus::DIAM_ERR_UNSUPPORTED_RATE as i32, -4);
        assert_eq!(DiamStatus::DIAM_ERR_CORRUPT_PACKET as i32, -5);
        assert_eq!(DiamStatus::DIAM_ERR_ABI_MISMATCH as i32, -6);
        assert_eq!(DiamStatus::DIAM_ERR_INTERNAL_PANIC as i32, -99);
        assert_eq!(core::mem::size_of::<DiamStatus>(), 4);

        assert_eq!(
            DiamDiagFlags::DIAM_FLAG_MLOCK_ACTIVE as u32,
            diam_audio_core::STATUS_MLOCK_ACTIVE
        );
        assert_eq!(
            DiamDiagFlags::DIAM_FLAG_MLOCK_DEGRADED as u32,
            diam_audio_core::STATUS_MLOCK_DEGRADED
        );
        assert_eq!(
            DiamDiagFlags::DIAM_FLAG_SIMD_AVX2 as u32,
            diam_audio_core::STATUS_SIMD_AVX2
        );
        assert_eq!(
            DiamDiagFlags::DIAM_FLAG_SIMD_NEON as u32,
            diam_audio_core::STATUS_SIMD_NEON
        );
        assert_eq!(
            DiamDiagFlags::DIAM_FLAG_PRIVACY_STRICT as u32,
            diam_audio_core::STATUS_PRIVACY_STRICT
        );
    }

    #[test]
    fn full_ffi_roundtrip_and_zeroization() {
        unsafe {
            let mut pipeline: *mut DiamPipeline = ptr::null_mut();
            let status = diam_pipeline_create(
                DIAM_AUDIO_ABI_VERSION,
                48_000,
                1,
                10,
                48_000,
                80,
                1,
                &mut pipeline,
            );
            assert_eq!(status, DiamStatus::DIAM_OK);
            assert!(!pipeline.is_null());

            let flags = diam_pipeline_diag_flags(pipeline);
            assert_ne!(flags & (DiamDiagFlags::DIAM_FLAG_PRIVACY_STRICT as u32), 0);
            assert_ne!(
                flags
                    & ((DiamDiagFlags::DIAM_FLAG_MLOCK_ACTIVE as u32)
                        | (DiamDiagFlags::DIAM_FLAG_MLOCK_DEGRADED as u32)),
                0
            );

            let mut near_pcm = vec![0.0_f32; 480];
            let mut far_ref = vec![0.0_f32; 480];
            for i in 0..480 {
                let t = i as f32 / 48_000.0;
                near_pcm[i] = 0.25 * (2.0 * core::f32::consts::PI * 1000.0 * t).sin();
                far_ref[i] = 0.05 * (2.0 * core::f32::consts::PI * 440.0 * t).sin();
            }

            let mut packet = [0u8; 80];
            let mut bytes_written: usize = 0;
            let enc_status = diam_pipeline_process_encode(
                pipeline,
                near_pcm.as_mut_ptr(),
                far_ref.as_ptr(),
                480,
                packet.as_mut_ptr(),
                packet.len(),
                &mut bytes_written,
            );
            assert_eq!(enc_status, DiamStatus::DIAM_OK);
            assert_eq!(bytes_written, 80);

            // Mandatory privacy invariant: near_end_pcm must be volatile-zeroized in-place.
            assert!(
                near_pcm.iter().all(|&s| s.to_bits() == 0),
                "near_end_pcm was not completely zeroized"
            );

            // Decode with scrub_input_packet = 1
            let mut decoded_pcm = vec![0.0_f32; 480];
            let mut samples_written: usize = 0;
            let dec_status = diam_pipeline_process_decode(
                pipeline,
                packet.as_mut_ptr(),
                bytes_written,
                1,
                decoded_pcm.as_mut_ptr(),
                decoded_pcm.len(),
                &mut samples_written,
            );
            assert_eq!(dec_status, DiamStatus::DIAM_OK);
            assert_eq!(samples_written, 480);
            assert!(
                packet.iter().all(|&b| b == 0),
                "in_packet was not scrubbed when scrub_input_packet == 1"
            );

            // PLC path: in_packet == NULL, in_packet_len == 0
            let mut plc_pcm = vec![0.0_f32; 480];
            let mut plc_written: usize = 0;
            let plc_status = diam_pipeline_process_decode(
                pipeline,
                ptr::null_mut(),
                0,
                1,
                plc_pcm.as_mut_ptr(),
                plc_pcm.len(),
                &mut plc_written,
            );
            assert_eq!(plc_status, DiamStatus::DIAM_OK);
            assert_eq!(plc_written, 480);
            assert!(plc_pcm.iter().all(|s| s.is_finite()));

            // Buffer fill telemetry + reset
            assert_eq!(
                diam_pipeline_report_buffer_fill(pipeline, 980, 960),
                DiamStatus::DIAM_OK
            );
            assert_eq!(diam_pipeline_reset(pipeline), DiamStatus::DIAM_OK);

            diam_pipeline_destroy(pipeline);
            // Null-safe destroy
            diam_pipeline_destroy(ptr::null_mut());
        }
    }

    #[test]
    fn stereo_20ms_44100_roundtrip() {
        unsafe {
            let mut pipeline: *mut DiamPipeline = ptr::null_mut();
            let status = diam_pipeline_create(
                DIAM_AUDIO_ABI_VERSION,
                44_100,
                2,
                20,
                64_000,
                168,
                1,
                &mut pipeline,
            );
            assert_eq!(status, DiamStatus::DIAM_OK);

            // 44.1 kHz * 20 ms = 882 samples/channel -> 1764 interleaved f32 samples
            let mut near_pcm = vec![0.1_f32; 882 * 2];
            let mut packet = [0u8; 168];
            let mut bytes_written = 0;
            let enc_status = diam_pipeline_process_encode(
                pipeline,
                near_pcm.as_mut_ptr(),
                ptr::null(),
                882,
                packet.as_mut_ptr(),
                packet.len(),
                &mut bytes_written,
            );
            assert_eq!(enc_status, DiamStatus::DIAM_OK);
            assert_eq!(bytes_written, 168);
            assert!(near_pcm.iter().all(|&s| s.to_bits() == 0));

            let mut out_pcm = vec![0.0_f32; 882 * 2];
            let mut samples_written = 0;
            let dec_status = diam_pipeline_process_decode(
                pipeline,
                packet.as_mut_ptr(),
                bytes_written,
                0,
                out_pcm.as_mut_ptr(),
                out_pcm.len(),
                &mut samples_written,
            );
            assert_eq!(dec_status, DiamStatus::DIAM_OK);
            assert_eq!(samples_written, 882 * 2);

            diam_pipeline_destroy(pipeline);
        }
    }

    #[test]
    fn ffi_error_handling() {
        unsafe {
            // Wrong ABI version
            let mut pipeline: *mut DiamPipeline = ptr::null_mut();
            assert_eq!(
                diam_pipeline_create(0xDEADBEEF, 48_000, 1, 10, 48_000, 80, 1, &mut pipeline),
                DiamStatus::DIAM_ERR_ABI_MISMATCH
            );
            assert!(pipeline.is_null());

            // Null out_pipeline
            assert_eq!(
                diam_pipeline_create(
                    DIAM_AUDIO_ABI_VERSION,
                    48_000,
                    1,
                    10,
                    48_000,
                    80,
                    1,
                    ptr::null_mut()
                ),
                DiamStatus::DIAM_ERR_INVALID_ARG
            );

            // Unsupported sample rate
            assert_eq!(
                diam_pipeline_create(
                    DIAM_AUDIO_ABI_VERSION,
                    96_000,
                    1,
                    10,
                    48_000,
                    80,
                    1,
                    &mut pipeline
                ),
                DiamStatus::DIAM_ERR_UNSUPPORTED_RATE
            );
            assert!(pipeline.is_null());

            // Null pipeline guards
            assert_eq!(diam_pipeline_diag_flags(ptr::null()), 0);
            assert_eq!(
                diam_pipeline_report_buffer_fill(ptr::null_mut(), 960, 960),
                DiamStatus::DIAM_ERR_INVALID_ARG
            );
            assert_eq!(
                diam_pipeline_reset(ptr::null_mut()),
                DiamStatus::DIAM_ERR_INVALID_ARG
            );

            // Create valid pipeline to test encode/decode argument & buffer errors
            assert_eq!(
                diam_pipeline_create(
                    DIAM_AUDIO_ABI_VERSION,
                    48_000,
                    1,
                    10,
                    48_000,
                    80,
                    1,
                    &mut pipeline
                ),
                DiamStatus::DIAM_OK
            );

            let mut near_pcm = vec![0.25_f32; 480];
            let mut small_pkt = [0u8; 32];
            let mut written: usize = 999;

            // Buffer too small (32 < 80)
            assert_eq!(
                diam_pipeline_process_encode(
                    pipeline,
                    near_pcm.as_mut_ptr(),
                    ptr::null(),
                    480,
                    small_pkt.as_mut_ptr(),
                    small_pkt.len(),
                    &mut written,
                ),
                DiamStatus::DIAM_ERR_BUFFER_TOO_SMALL
            );
            assert_eq!(written, 0);
            // Even on BufferTooSmall, privacy_strict zeroizes near_end_pcm.
            assert!(near_pcm.iter().all(|&s| s.to_bits() == 0));

            // Wrong num_samples_per_channel
            assert_eq!(
                diam_pipeline_process_encode(
                    pipeline,
                    near_pcm.as_mut_ptr(),
                    ptr::null(),
                    240,
                    small_pkt.as_mut_ptr(),
                    small_pkt.len(),
                    &mut written,
                ),
                DiamStatus::DIAM_ERR_INVALID_ARG
            );

            // Null pointer args on encode
            assert_eq!(
                diam_pipeline_process_encode(
                    pipeline,
                    ptr::null_mut(),
                    ptr::null(),
                    480,
                    small_pkt.as_mut_ptr(),
                    small_pkt.len(),
                    &mut written,
                ),
                DiamStatus::DIAM_ERR_INVALID_ARG
            );

            // Invalid PLC call: NULL in_packet with non-zero length
            let mut out_pcm = vec![0.0_f32; 480];
            let mut samples_written: usize = 999;
            assert_eq!(
                diam_pipeline_process_decode(
                    pipeline,
                    ptr::null_mut(),
                    10,
                    0,
                    out_pcm.as_mut_ptr(),
                    out_pcm.len(),
                    &mut samples_written,
                ),
                DiamStatus::DIAM_ERR_INVALID_ARG
            );
            assert_eq!(samples_written, 0);

            // Out PCM buffer too small
            let mut pkt = [0u8; 80];
            let mut small_pcm = [0.0_f32; 16];
            assert_eq!(
                diam_pipeline_process_decode(
                    pipeline,
                    pkt.as_mut_ptr(),
                    pkt.len(),
                    1,
                    small_pcm.as_mut_ptr(),
                    small_pcm.len(),
                    &mut samples_written,
                ),
                DiamStatus::DIAM_ERR_BUFFER_TOO_SMALL
            );
            assert!(pkt.iter().all(|&b| b == 0));

            // Corrupt empty packet (non-null pointer, 0 len)
            let mut empty = [0u8; 1];
            assert_eq!(
                diam_pipeline_process_decode(
                    pipeline,
                    empty.as_mut_ptr(),
                    0,
                    0,
                    out_pcm.as_mut_ptr(),
                    out_pcm.len(),
                    &mut samples_written,
                ),
                DiamStatus::DIAM_ERR_CORRUPT_PACKET
            );

            diam_pipeline_destroy(pipeline);
        }
    }

    #[test]
    fn ffi_rejects_unaligned_and_overlapping_pointers() {
        unsafe {
            let mut pipeline: *mut DiamPipeline = ptr::null_mut();
            assert_eq!(
                diam_pipeline_create(
                    DIAM_AUDIO_ABI_VERSION,
                    48_000,
                    1,
                    10,
                    48_000,
                    80,
                    1,
                    &mut pipeline,
                ),
                DiamStatus::DIAM_OK
            );

            // Misaligned f32 pointer
            let mut raw_bytes = [0u8; 480 * 4 + 8];
            let unaligned_f32 = raw_bytes.as_mut_ptr().add(1) as *mut f32;
            let mut pkt = [0u8; 80];
            let mut written = 0usize;
            assert_eq!(
                diam_pipeline_process_encode(
                    pipeline,
                    unaligned_f32,
                    ptr::null(),
                    480,
                    pkt.as_mut_ptr(),
                    pkt.len(),
                    &mut written,
                ),
                DiamStatus::DIAM_ERR_INVALID_ARG
            );

            // Overlapping near_end_pcm and far_end_ref
            let mut pcm = vec![0.1_f32; 480];
            assert_eq!(
                diam_pipeline_process_encode(
                    pipeline,
                    pcm.as_mut_ptr(),
                    pcm.as_ptr(),
                    480,
                    pkt.as_mut_ptr(),
                    pkt.len(),
                    &mut written,
                ),
                DiamStatus::DIAM_ERR_INVALID_ARG
            );

            // Overlapping near_end_pcm and out_packet
            assert_eq!(
                diam_pipeline_process_encode(
                    pipeline,
                    pcm.as_mut_ptr(),
                    ptr::null(),
                    480,
                    pcm.as_mut_ptr() as *mut u8,
                    80,
                    &mut written,
                ),
                DiamStatus::DIAM_ERR_INVALID_ARG
            );

            diam_pipeline_destroy(pipeline);
        }
    }

    #[test]
    fn ffi_supports_all_sample_rates_channels_and_frame_ms() {
        let rates = [8_000_u32, 16_000, 24_000, 32_000, 44_100, 48_000];
        for &rate in &rates {
            for &channels in &[1_u32, 2_u32] {
                for &frame_ms in &[10_u32, 20_u32] {
                    let fixed_bytes = if frame_ms == 10 { 80 } else { 128 };
                    let per_ch = (rate as usize * frame_ms as usize) / 1000;
                    let total = per_ch * channels as usize;
                    unsafe {
                        let mut pipeline: *mut DiamPipeline = ptr::null_mut();
                        assert_eq!(
                            diam_pipeline_create(
                                DIAM_AUDIO_ABI_VERSION,
                                rate,
                                channels,
                                frame_ms,
                                48_000,
                                fixed_bytes,
                                1,
                                &mut pipeline,
                            ),
                            DiamStatus::DIAM_OK
                        );

                        let mut near = vec![0.125_f32; total];
                        let mut pkt = vec![0_u8; fixed_bytes as usize];
                        let mut written = 0usize;
                        assert_eq!(
                            diam_pipeline_process_encode(
                                pipeline,
                                near.as_mut_ptr(),
                                ptr::null(),
                                per_ch,
                                pkt.as_mut_ptr(),
                                pkt.len(),
                                &mut written,
                            ),
                            DiamStatus::DIAM_OK
                        );
                        assert_eq!(written, fixed_bytes as usize);
                        assert!(near.iter().all(|&s| s.to_bits() == 0));

                        let mut out_pcm = vec![0.0_f32; total];
                        let mut samples_written = 0usize;
                        assert_eq!(
                            diam_pipeline_process_decode(
                                pipeline,
                                pkt.as_mut_ptr(),
                                written,
                                1,
                                out_pcm.as_mut_ptr(),
                                out_pcm.len(),
                                &mut samples_written,
                            ),
                            DiamStatus::DIAM_OK
                        );
                        assert_eq!(samples_written, total);
                        assert!(pkt.iter().all(|&b| b == 0));

                        diam_pipeline_destroy(pipeline);
                    }
                }
            }
        }
    }

    #[cfg(feature = "android-jni")]
    #[test]
    fn android_jni_direct_buffer_roundtrip_and_zeroization() {
        use core::ffi::c_void;

        struct MockDirectBuf {
            ptr: *mut c_void,
            cap: i64,
        }

        unsafe extern "system" fn mock_get_addr(
            _env: android_jni::JniEnv,
            buf: android_jni::JObject,
        ) -> *mut c_void {
            if buf.is_null() {
                core::ptr::null_mut()
            } else {
                unsafe { (*buf.cast::<MockDirectBuf>()).ptr }
            }
        }

        unsafe extern "system" fn mock_get_cap(
            _env: android_jni::JniEnv,
            buf: android_jni::JObject,
        ) -> i64 {
            if buf.is_null() {
                -1
            } else {
                unsafe { (*buf.cast::<MockDirectBuf>()).cap }
            }
        }

        let mut vtable = [ptr::null::<c_void>(); 236];
        vtable[230] = mock_get_addr as *const c_void;
        vtable[231] = mock_get_cap as *const c_void;
        let vtable_ptr = vtable.as_ptr();
        let env: android_jni::JniEnv = &vtable_ptr;

        assert_eq!(
            Java_com_diamtek_audio_DiamAudio_nativeAbiVersion(env, ptr::null_mut()),
            DIAM_AUDIO_ABI_VERSION as i32
        );

        let mut status_val = -999_i32;
        let mut status_buf = MockDirectBuf {
            ptr: (&mut status_val as *mut i32).cast::<c_void>(),
            cap: 4,
        };
        let handle = unsafe {
            Java_com_diamtek_audio_DiamAudio_nativeCreate(
                env,
                ptr::null_mut(),
                DIAM_AUDIO_ABI_VERSION as i32,
                48_000,
                1,
                10,
                48_000,
                80,
                1,
                (&mut status_buf as *mut MockDirectBuf).cast::<c_void>(),
            )
        };
        assert_ne!(handle, 0);
        assert_eq!(status_val, 0);

        let flags = unsafe {
            Java_com_diamtek_audio_DiamAudio_nativeDiagFlags(env, ptr::null_mut(), handle)
        };
        assert_ne!(flags & (DiamDiagFlags::DIAM_FLAG_PRIVACY_STRICT as i32), 0);

        let mut near = vec![0.25_f32; 480];
        let mut pkt = vec![0_u8; 80];
        let mut near_buf = MockDirectBuf {
            ptr: near.as_mut_ptr().cast::<c_void>(),
            cap: (near.len() * 4) as i64,
        };
        let mut pkt_buf = MockDirectBuf {
            ptr: pkt.as_mut_ptr().cast::<c_void>(),
            cap: pkt.len() as i64,
        };

        let written = unsafe {
            Java_com_diamtek_audio_DiamAudio_nativeProcessEncode(
                env,
                ptr::null_mut(),
                handle,
                (&mut near_buf as *mut MockDirectBuf).cast::<c_void>(),
                ptr::null_mut(),
                480,
                (&mut pkt_buf as *mut MockDirectBuf).cast::<c_void>(),
            )
        };
        assert_eq!(written, 80);
        assert!(near.iter().all(|&s| s.to_bits() == 0));

        let mut out_pcm = vec![0.0_f32; 480];
        let mut out_buf = MockDirectBuf {
            ptr: out_pcm.as_mut_ptr().cast::<c_void>(),
            cap: (out_pcm.len() * 4) as i64,
        };
        let dec = unsafe {
            Java_com_diamtek_audio_DiamAudio_nativeProcessDecode(
                env,
                ptr::null_mut(),
                handle,
                (&mut pkt_buf as *mut MockDirectBuf).cast::<c_void>(),
                80,
                1,
                (&mut out_buf as *mut MockDirectBuf).cast::<c_void>(),
            )
        };
        assert_eq!(dec, 480);
        assert!(pkt.iter().all(|&b| b == 0));

        // PLC invocation with null packet
        let plc = unsafe {
            Java_com_diamtek_audio_DiamAudio_nativeProcessDecode(
                env,
                ptr::null_mut(),
                handle,
                ptr::null_mut(),
                0,
                0,
                (&mut out_buf as *mut MockDirectBuf).cast::<c_void>(),
            )
        };
        assert_eq!(plc, 480);

        assert_eq!(
            unsafe {
                Java_com_diamtek_audio_DiamAudio_nativeReportBufferFill(
                    env,
                    ptr::null_mut(),
                    handle,
                    960,
                    960,
                )
            },
            0
        );
        assert_eq!(
            unsafe { Java_com_diamtek_audio_DiamAudio_nativeReset(env, ptr::null_mut(), handle) },
            0
        );

        unsafe {
            Java_com_diamtek_audio_DiamAudio_nativeDestroy(env, ptr::null_mut(), handle);
        }
    }

    #[test]
    fn ffi_jitter_fec_plc_and_device_routing() {
        unsafe {
            let mut tx: *mut DiamPipeline = ptr::null_mut();
            let mut rx: *mut DiamPipeline = ptr::null_mut();
            assert_eq!(
                diam_pipeline_create(
                    DIAM_AUDIO_ABI_VERSION,
                    48_000,
                    1,
                    10,
                    48_000,
                    80,
                    1,
                    &mut tx
                ),
                DiamStatus::DIAM_OK
            );
            assert_eq!(
                diam_pipeline_create(
                    DIAM_AUDIO_ABI_VERSION,
                    48_000,
                    1,
                    10,
                    48_000,
                    80,
                    1,
                    &mut rx
                ),
                DiamStatus::DIAM_OK
            );

            assert_eq!(
                diam_pipeline_set_audio_route_device_ids(rx, 17, 42),
                DiamStatus::DIAM_OK
            );
            let mut cap_id = 0_i32;
            let mut ren_id = 0_i32;
            assert_eq!(
                diam_pipeline_get_audio_route_device_ids(rx, &mut cap_id, &mut ren_id),
                DiamStatus::DIAM_OK
            );
            assert_eq!((cap_id, ren_id), (17, 42));

            // Produce 4 packets (seqs 0, 1, 2, 3), drop seq 1 so FEC from seq 2 triggers.
            let mut pkts = [[0_u8; 80]; 4];
            let mut near = [0.0_f32; 480];
            for (seq, pkt_slot) in pkts.iter_mut().enumerate() {
                for (i, slot) in near.iter_mut().enumerate() {
                    let t = ((seq * 480 + i) as f32) / 48_000.0;
                    *slot = 0.25_f32 * (2.0 * core::f32::consts::PI * 520.0 * t).sin();
                }
                let mut written = 0_usize;
                assert_eq!(
                    diam_pipeline_process_encode(
                        tx,
                        near.as_mut_ptr(),
                        ptr::null(),
                        480,
                        pkt_slot.as_mut_ptr(),
                        80,
                        &mut written,
                    ),
                    DiamStatus::DIAM_OK
                );
                assert_eq!(written, 80);
            }

            let mut out_pcm = [0.0_f32; 480];
            let mut samples = 0_usize;
            let mut outcome = 99_u32;
            let mut accepted = 0_u8;

            // Push seq 0 -> buffering (watermark = 2 frames = 20 ms)
            assert_eq!(
                diam_pipeline_push_jitter_packet(
                    rx,
                    0,
                    0,
                    10_000,
                    pkts[0].as_ptr(),
                    80,
                    &mut accepted
                ),
                DiamStatus::DIAM_OK
            );
            assert_eq!(accepted, 1);
            assert_eq!(
                diam_pipeline_pop_jitter_frame(
                    rx,
                    out_pcm.as_mut_ptr(),
                    480,
                    &mut samples,
                    &mut outcome
                ),
                DiamStatus::DIAM_OK
            );
            assert_eq!(outcome, DiamJitterOutcome::DIAM_JITTER_BUFFERING as u32);
            assert_eq!(samples, 0);

            // Drop seq 1; push seq 2 and 3
            assert_eq!(
                diam_pipeline_push_jitter_packet(
                    rx,
                    2,
                    960,
                    30_000,
                    pkts[2].as_ptr(),
                    80,
                    &mut accepted
                ),
                DiamStatus::DIAM_OK
            );
            assert_eq!(accepted, 1);
            assert_eq!(
                diam_pipeline_push_jitter_packet(
                    rx,
                    3,
                    1440,
                    40_000,
                    pkts[3].as_ptr(),
                    80,
                    &mut accepted
                ),
                DiamStatus::DIAM_OK
            );
            assert_eq!(accepted, 1);

            // Pop seq 0 (Decoded)
            assert_eq!(
                diam_pipeline_pop_jitter_frame(
                    rx,
                    out_pcm.as_mut_ptr(),
                    480,
                    &mut samples,
                    &mut outcome
                ),
                DiamStatus::DIAM_OK
            );
            assert_eq!(outcome, DiamJitterOutcome::DIAM_JITTER_DECODED as u32);
            assert_eq!(samples, 480);

            // Pop seq 1 missing -> LBRR FEC from seq 2
            assert_eq!(
                diam_pipeline_pop_jitter_frame(
                    rx,
                    out_pcm.as_mut_ptr(),
                    480,
                    &mut samples,
                    &mut outcome
                ),
                DiamStatus::DIAM_OK
            );
            assert_eq!(outcome, DiamJitterOutcome::DIAM_JITTER_FEC as u32);
            assert_eq!(samples, 480);

            // Pop seq 2 cleanly after FEC inspection left it intact
            assert_eq!(
                diam_pipeline_pop_jitter_frame(
                    rx,
                    out_pcm.as_mut_ptr(),
                    480,
                    &mut samples,
                    &mut outcome
                ),
                DiamStatus::DIAM_OK
            );
            assert_eq!(outcome, DiamJitterOutcome::DIAM_JITTER_DECODED as u32);
            assert_eq!(samples, 480);

            // Pop seq 3 cleanly, then gap triggers PLC
            assert_eq!(
                diam_pipeline_pop_jitter_frame(
                    rx,
                    out_pcm.as_mut_ptr(),
                    480,
                    &mut samples,
                    &mut outcome
                ),
                DiamStatus::DIAM_OK
            );
            assert_eq!(outcome, DiamJitterOutcome::DIAM_JITTER_DECODED as u32);

            assert_eq!(
                diam_pipeline_pop_jitter_frame(
                    rx,
                    out_pcm.as_mut_ptr(),
                    480,
                    &mut samples,
                    &mut outcome
                ),
                DiamStatus::DIAM_OK
            );
            assert_eq!(outcome, DiamJitterOutcome::DIAM_JITTER_PLC as u32);
            assert_eq!(samples, 480);

            diam_pipeline_destroy(tx);
            diam_pipeline_destroy(rx);
        }
    }
}
