#![allow(unsafe_code)]

use alloc::alloc::{Layout, alloc_zeroed, dealloc};
use core::mem::size_of;
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;
use core::sync::atomic::{Ordering, compiler_fence};
use zeroize::Zeroize;

use crate::Error;

/// Hardware cache line size in bytes (x86_64 / AArch64).
pub const CACHE_LINE_SIZE: usize = 64;

/// Fixed 256 KiB arena per pipeline instance (below default RLIMIT_MEMLOCK).
pub const ARENA_BYTES: usize = 262_144;

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    (value + (align - 1)) & !(align - 1)
}

#[cfg(test)]
type PreDeallocHook = alloc::boxed::Box<dyn FnOnce(&[u8]) + Send>;

/// Page-locked, 64-byte-aligned, volatile-zeroized 256 KiB memory arena.
pub struct ArenaPool {
    base: NonNull<u8>,
    len: usize,
    offset: usize,
    mlock_degraded: bool,
    drop_audit_non_zero: Option<alloc::sync::Arc<core::sync::atomic::AtomicUsize>>,
    #[cfg(test)]
    pre_dealloc_hook: Option<PreDeallocHook>,
}

// SAFETY: `ArenaPool` owns its allocated memory block exclusively.
unsafe impl Send for ArenaPool {}

impl core::fmt::Debug for ArenaPool {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ArenaPool")
            .field("base", &self.base)
            .field("len", &self.len)
            .field("offset", &self.offset)
            .field("mlock_degraded", &self.mlock_degraded)
            .finish()
    }
}

impl ArenaPool {
    /// Allocates a single contiguous 64-byte-aligned `262,144`-byte zeroed block
    /// and attempts to lock its pages into physical RAM (`mlock` / `VirtualLock`).
    ///
    /// If page locking is rejected by OS/container quotas, `mlock_degraded` is set
    /// to `true` without failing initialization.
    pub fn new() -> Result<Self, Error> {
        let layout =
            Layout::from_size_align(ARENA_BYTES, CACHE_LINE_SIZE).map_err(|_| Error::InvalidArg)?;

        // SAFETY: `layout` has non-zero size (`262_144`) and power-of-two align (`64`).
        let raw_ptr = unsafe { alloc_zeroed(layout) };
        let base = NonNull::new(raw_ptr).ok_or(Error::AllocFailed)?;

        let mlock_degraded = Self::try_lock_pages(base.as_ptr(), ARENA_BYTES);

        Ok(Self {
            base,
            len: ARENA_BYTES,
            offset: 0,
            mlock_degraded,
            drop_audit_non_zero: None,
            #[cfg(test)]
            pre_dealloc_hook: None,
        })
    }

    fn try_lock_pages(ptr: *mut u8, len: usize) -> bool {
        #[cfg(miri)]
        {
            let _ = (ptr, len);
            return true;
        }

        #[cfg(all(unix, not(miri)))]
        {
            // SAFETY: `ptr` points to a valid live allocation of `len` bytes.
            let rc = unsafe { libc::mlock(ptr as *const libc::c_void, len) };
            rc != 0
        }

        #[cfg(all(windows, not(miri)))]
        {
            // SAFETY: `ptr` points to a valid live allocation of `len` bytes.
            // `VirtualLock` returns 0 on failure and non-zero on success.
            let ok = unsafe {
                windows_sys::Win32::System::Memory::VirtualLock(
                    ptr as *const core::ffi::c_void,
                    len,
                )
            };
            ok == 0
        }

        #[cfg(not(any(unix, windows)))]
        {
            let _ = (ptr, len);
            true
        }
    }

    fn unlock_pages(ptr: *mut u8, len: usize) {
        #[cfg(miri)]
        {
            let _ = (ptr, len);
            return;
        }

        #[cfg(all(unix, not(miri)))]
        {
            // SAFETY: `ptr` was previously locked by `libc::mlock` for `len` bytes.
            unsafe {
                let _ = libc::munlock(ptr as *const libc::c_void, len);
            }
        }

        #[cfg(all(windows, not(miri)))]
        {
            // SAFETY: `ptr` was previously locked by `VirtualLock` for `len` bytes.
            unsafe {
                let _ = windows_sys::Win32::System::Memory::VirtualUnlock(
                    ptr as *const core::ffi::c_void,
                    len,
                );
            }
        }

        #[cfg(not(any(unix, windows)))]
        {
            let _ = (ptr, len);
        }
    }

    /// Returns `true` if `mlock` / `VirtualLock` failed or is unsupported.
    #[inline]
    pub const fn mlock_degraded(&self) -> bool {
        self.mlock_degraded
    }

    /// Returns `true` if pages are actively locked into RAM.
    #[inline]
    pub const fn mlock_active(&self) -> bool {
        !self.mlock_degraded
    }

    /// Returns total arena size in bytes (`262,144`).
    #[inline]
    pub const fn capacity_bytes(&self) -> usize {
        self.len
    }

    /// Returns remaining unallocated bytes available from the persistent bump cursor.
    #[inline]
    pub const fn remaining_bytes(&self) -> usize {
        self.len.saturating_sub(self.offset)
    }

    /// Borrows a temporary 64-byte-aligned `f32` scratchpad of `len` elements from
    /// the arena's unallocated tail. Automatically zeroized on [`ScratchSlot::drop`].
    pub fn alloc_f32_slot(&mut self, len: usize) -> Result<ScratchSlot<'_>, Error> {
        let start = align_up(self.offset, CACHE_LINE_SIZE);
        let bytes = len
            .checked_mul(size_of::<f32>())
            .ok_or(Error::AllocFailed)?;
        let end = start.checked_add(bytes).ok_or(Error::AllocFailed)?;
        if end > self.len {
            return Err(Error::AllocFailed);
        }

        // SAFETY: `start..end` lies strictly within `self.base[0..self.len]`,
        // `start` is 64-byte aligned (so aligned for `f32`), and `&mut self`
        // guarantees exclusive access for the lifetime `'a` of `ScratchSlot<'a>`.
        let slice = unsafe {
            let ptr = self.base.as_ptr().add(start) as *mut f32;
            core::slice::from_raw_parts_mut(ptr, len)
        };
        slice.fill(0.0_f32);

        Ok(ScratchSlot { slice })
    }

    /// Permanently carves out a 64-byte-aligned `f32` ring-buffer region of
    /// `capacity` samples from the arena and returns its raw `*mut f32` base pointer.
    pub fn alloc_ring_region(&mut self, capacity: usize) -> Result<*mut f32, Error> {
        if capacity == 0 {
            return Err(Error::InvalidArg);
        }
        let start = align_up(self.offset, CACHE_LINE_SIZE);
        let bytes = capacity
            .checked_mul(size_of::<f32>())
            .ok_or(Error::AllocFailed)?;
        let end = start.checked_add(bytes).ok_or(Error::AllocFailed)?;
        if end > self.len {
            return Err(Error::AllocFailed);
        }

        self.offset = align_up(end, CACHE_LINE_SIZE).min(self.len);

        // SAFETY: `start..end` is exclusively reserved within `self.base[0..self.len]`
        // and aligned to 64 bytes.
        unsafe {
            let ptr = self.base.as_ptr().add(start) as *mut f32;
            core::slice::from_raw_parts_mut(ptr, capacity).fill(0.0_f32);
            Ok(ptr)
        }
    }

    /// Allocates a safe [`RingStorage`] handle backed by [`Self::alloc_ring_region`]
    /// (or tracked `loom::cell::UnsafeCell<f32>` cells under `--cfg loom`).
    pub fn alloc_ring_storage(&mut self, capacity: usize) -> Result<RingStorage, Error> {
        let ptr = self.alloc_ring_region(capacity)?;
        #[cfg(not(loom))]
        {
            Ok(RingStorage { ptr, len: capacity })
        }
        #[cfg(loom)]
        {
            let _ = ptr;
            let mut vec = alloc::vec::Vec::with_capacity(capacity);
            for _ in 0..capacity {
                vec.push(loom::cell::UnsafeCell::new(0.0_f32));
            }
            Ok(RingStorage {
                cells: vec.into_boxed_slice(),
            })
        }
    }

    /// Permanently carves out a 64-byte-aligned persistent `f32` buffer of `len` elements
    /// from the arena for zero-allocation FIR delay lines and DSP scratchpads.
    pub fn alloc_f32_region(&mut self, len: usize) -> Result<ArenaF32Slice, Error> {
        let ptr = self.alloc_ring_region(len)?;
        #[cfg(not(loom))]
        {
            Ok(ArenaF32Slice { ptr, len })
        }
        #[cfg(loom)]
        {
            let _ = ptr;
            Ok(ArenaF32Slice {
                buf: alloc::vec![0.0_f32; len].into_boxed_slice(),
            })
        }
    }

    /// Permanently carves out `num_slots` cache-line-aligned packet byte slots of
    /// `slot_stride_bytes` bytes each from the arena for zero-allocation jitter buffering.
    pub fn alloc_byte_slots(
        &mut self,
        num_slots: usize,
        slot_stride_bytes: usize,
    ) -> Result<ArenaByteSlots, Error> {
        if num_slots == 0 || slot_stride_bytes == 0 {
            return Err(Error::InvalidArg);
        }
        let aligned_stride = align_up(slot_stride_bytes, CACHE_LINE_SIZE);
        let total_bytes = num_slots
            .checked_mul(aligned_stride)
            .ok_or(Error::AllocFailed)?;
        let start = align_up(self.offset, CACHE_LINE_SIZE);
        let end = start.checked_add(total_bytes).ok_or(Error::AllocFailed)?;
        if end > self.len {
            return Err(Error::AllocFailed);
        }
        self.offset = align_up(end, CACHE_LINE_SIZE).min(self.len);

        #[cfg(not(loom))]
        {
            // SAFETY: `start..end` is exclusively reserved within `self.base[0..self.len]`.
            unsafe {
                let ptr = self.base.as_ptr().add(start);
                core::slice::from_raw_parts_mut(ptr, total_bytes).fill(0_u8);
                Ok(ArenaByteSlots {
                    ptr,
                    num_slots,
                    stride: aligned_stride,
                })
            }
        }
        #[cfg(loom)]
        {
            Ok(ArenaByteSlots {
                buf: alloc::vec![0_u8; total_bytes].into_boxed_slice(),
                num_slots,
                stride: aligned_stride,
            })
        }
    }

    /// Volatile-zeroizes the entire 256 KiB arena region.
    fn volatile_zeroize_all(&mut self) {
        let ptr = self.base.as_ptr();
        let word_count = self.len / size_of::<usize>();
        let word_ptr = ptr as *mut usize;
        // SAFETY: `self.base` is 64-byte aligned and `self.len` (262,144) is an
        // exact multiple of `size_of::<usize>()`.
        unsafe {
            for i in 0..word_count {
                core::ptr::write_volatile(word_ptr.add(i), 0usize);
            }
        }
        compiler_fence(Ordering::SeqCst);
    }

    /// Registers an atomic counter that receives the count of non-zero bytes remaining
    /// in the 256 KiB arena right after `Drop` volatile-zeroizes all pages.
    #[doc(hidden)]
    pub fn set_drop_audit_counter(
        &mut self,
        counter: alloc::sync::Arc<core::sync::atomic::AtomicUsize>,
    ) {
        self.drop_audit_non_zero = Some(counter);
    }

    /// Counts non-zero bytes currently resident in the 256 KiB arena backing buffer.
    #[doc(hidden)]
    pub fn count_non_zero_bytes(&self) -> usize {
        // SAFETY: `self.base` is exclusively owned for `self.len` bytes with `&self`.
        let bytes = unsafe { core::slice::from_raw_parts(self.base.as_ptr(), self.len) };
        bytes.iter().filter(|&&b| b != 0).count()
    }

    /// Returns a raw mutable byte slice of the entire arena for testing only.
    #[cfg(test)]
    fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: `self.base` is valid for `self.len` bytes with exclusive `&mut self`.
        unsafe { core::slice::from_raw_parts_mut(self.base.as_ptr(), self.len) }
    }

    #[cfg(test)]
    fn set_pre_dealloc_hook<F>(&mut self, f: F)
    where
        F: FnOnce(&[u8]) + Send + 'static,
    {
        self.pre_dealloc_hook = Some(alloc::boxed::Box::new(f));
    }
}

impl Drop for ArenaPool {
    fn drop(&mut self) {
        self.volatile_zeroize_all();

        if let Some(counter) = self.drop_audit_non_zero.take() {
            // SAFETY: `self.base` is still allocated and volatile-zeroized before unlock/dealloc.
            let view = unsafe { core::slice::from_raw_parts(self.base.as_ptr(), self.len) };
            let dirty = view.iter().filter(|&&b| b != 0x00).count();
            counter.store(dirty, core::sync::atomic::Ordering::SeqCst);
        }

        #[cfg(test)]
        if let Some(hook) = self.pre_dealloc_hook.take() {
            // SAFETY: `self.base` is still allocated and volatile-zeroized right before unlock/dealloc.
            let view = unsafe { core::slice::from_raw_parts(self.base.as_ptr(), self.len) };
            hook(view);
        }

        if !self.mlock_degraded {
            Self::unlock_pages(self.base.as_ptr(), self.len);
        }

        // SAFETY: Matches the exact `Layout` used in `ArenaPool::new`.
        unsafe {
            let layout = Layout::from_size_align_unchecked(self.len, CACHE_LINE_SIZE);
            dealloc(self.base.as_ptr(), layout);
        }
    }
}

/// Borrowed temporary scratchpad slot from [`ArenaPool`] that automatically
/// scrubs its contents via `zeroize` on drop.
#[derive(Debug)]
pub struct ScratchSlot<'a> {
    slice: &'a mut [f32],
}

impl<'a> ScratchSlot<'a> {
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        self.slice
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        self.slice
    }
}

impl<'a> Deref for ScratchSlot<'a> {
    type Target = [f32];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.slice
    }
}

impl<'a> DerefMut for ScratchSlot<'a> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.slice
    }
}

impl<'a> AsRef<[f32]> for ScratchSlot<'a> {
    #[inline]
    fn as_ref(&self) -> &[f32] {
        self.slice
    }
}

impl<'a> AsMut<[f32]> for ScratchSlot<'a> {
    #[inline]
    fn as_mut(&mut self) -> &mut [f32] {
        self.slice
    }
}

impl<'a> Drop for ScratchSlot<'a> {
    #[inline]
    fn drop(&mut self) {
        self.slice.zeroize();
    }
}

/// Safe handle to an arena-backed ring buffer region so `spsc.rs` requires zero `unsafe`.
#[derive(Debug)]
pub struct RingStorage {
    #[cfg(not(loom))]
    ptr: *mut f32,
    #[cfg(not(loom))]
    len: usize,
    #[cfg(loom)]
    cells: alloc::boxed::Box<[loom::cell::UnsafeCell<f32>]>,
}

// SAFETY: `SpscRingBuffer` enforces single-producer / single-consumer disjoint slot
// ownership via Acquire/Release atomic indices before any slot read or write.
#[cfg(not(loom))]
unsafe impl Send for RingStorage {}
// SAFETY: Disjoint index access guaranteed by SPSC protocol.
#[cfg(not(loom))]
unsafe impl Sync for RingStorage {}

impl RingStorage {
    /// Returns the number of `f32` elements in this ring region.
    #[inline]
    pub fn len(&self) -> usize {
        #[cfg(not(loom))]
        {
            self.len
        }
        #[cfg(loom)]
        {
            self.cells.len()
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the raw `*mut f32` arena pointer (non-loom builds).
    #[cfg(not(loom))]
    #[inline]
    pub const fn as_mut_ptr(&self) -> *mut f32 {
        self.ptr
    }
}

/// Writes a single `f32` into `storage[index]` (bounds-checked).
#[inline]
pub fn ring_write_f32(storage: &RingStorage, index: usize, value: f32) {
    assert!(index < storage.len(), "ring_write_f32 index out of bounds");
    #[cfg(not(loom))]
    {
        // SAFETY: `index < storage.len` and SPSC Acquire/Release guarantees exclusive
        // producer ownership of this slot.
        unsafe {
            storage.ptr.add(index).write(value);
        }
    }
    #[cfg(loom)]
    {
        storage.cells[index].with_mut(|p| {
            // SAFETY: Loom tracks causal exclusivity on this cell.
            unsafe { *p = value };
        });
    }
}

/// Reads and immediately scrubs a single `f32` from `storage[index]` (bounds-checked).
#[inline]
pub fn ring_read_f32(storage: &RingStorage, index: usize) -> f32 {
    assert!(index < storage.len(), "ring_read_f32 index out of bounds");
    #[cfg(not(loom))]
    {
        // SAFETY: `index < storage.len` and SPSC Acquire/Release guarantees exclusive
        // consumer ownership of this slot until `tail` is released.
        unsafe {
            let slot = storage.ptr.add(index);
            let val = slot.read();
            core::ptr::write_volatile(slot, 0.0_f32);
            val
        }
    }
    #[cfg(loom)]
    {
        let val = storage.cells[index].with(|p| {
            // SAFETY: Loom tracks causal exclusivity on this cell.
            unsafe { *p }
        });
        storage.cells[index].with_mut(|p| {
            // SAFETY: Consumer exclusively owns this slot until `tail` is released.
            unsafe { *p = 0.0_f32 };
        });
        val
    }
}

/// Copies `src` into `storage[offset..offset + src.len()]` (bounds-checked).
#[inline]
pub fn ring_write_slice(storage: &RingStorage, offset: usize, src: &[f32]) {
    let end = offset
        .checked_add(src.len())
        .expect("ring_write_slice overflow");
    assert!(end <= storage.len(), "ring_write_slice out of bounds");
    if src.is_empty() {
        return;
    }
    #[cfg(not(loom))]
    {
        // SAFETY: `offset..end` is within bounds and disjoint from `src`.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), storage.ptr.add(offset), src.len());
        }
    }
    #[cfg(loom)]
    {
        for (i, &val) in src.iter().enumerate() {
            ring_write_f32(storage, offset + i, val);
        }
    }
}

/// Copies `storage[offset..offset + dst.len()]` into `dst` and immediately
/// scrubs the consumed ring slots (bounds-checked).
#[inline]
pub fn ring_read_slice(storage: &RingStorage, offset: usize, dst: &mut [f32]) {
    let end = offset
        .checked_add(dst.len())
        .expect("ring_read_slice overflow");
    assert!(end <= storage.len(), "ring_read_slice out of bounds");
    if dst.is_empty() {
        return;
    }
    #[cfg(not(loom))]
    {
        // SAFETY: `offset..end` is within bounds and disjoint from `dst`.
        unsafe {
            let src_ptr = storage.ptr.add(offset);
            core::ptr::copy_nonoverlapping(src_ptr, dst.as_mut_ptr(), dst.len());
            for i in 0..dst.len() {
                core::ptr::write_volatile(src_ptr.add(i), 0.0_f32);
            }
        }
    }
    #[cfg(loom)]
    {
        for (i, out) in dst.iter_mut().enumerate() {
            *out = ring_read_f32(storage, offset + i);
        }
    }
}

/// Cache-line-local `usize` cell for SPSC cached indices (`cached_tail`, `cached_head`)
/// that participates in Loom's causality checking under `--cfg loom`.
#[derive(Debug)]
pub struct SpscLocalCell {
    #[cfg(not(loom))]
    inner: core::cell::UnsafeCell<usize>,
    #[cfg(loom)]
    inner: loom::cell::UnsafeCell<usize>,
}

// SAFETY: Only accessed by its single designated owner thread (producer or consumer).
#[cfg(not(loom))]
unsafe impl Send for SpscLocalCell {}
// SAFETY: Disjoint single-owner access enforced by `SpscProducer`/`SpscConsumer`.
#[cfg(not(loom))]
unsafe impl Sync for SpscLocalCell {}

impl SpscLocalCell {
    #[inline]
    pub fn new(val: usize) -> Self {
        #[cfg(not(loom))]
        {
            Self {
                inner: core::cell::UnsafeCell::new(val),
            }
        }
        #[cfg(loom)]
        {
            Self {
                inner: loom::cell::UnsafeCell::new(val),
            }
        }
    }

    #[inline]
    pub fn get(&self) -> usize {
        #[cfg(not(loom))]
        {
            // SAFETY: Single-owner access guaranteed by SPSC split contract.
            unsafe { *self.inner.get() }
        }
        #[cfg(loom)]
        {
            self.inner.with(|p| unsafe { *p })
        }
    }

    #[inline]
    pub fn set(&self, val: usize) {
        #[cfg(not(loom))]
        {
            // SAFETY: Single-owner access guaranteed by SPSC split contract.
            unsafe { *self.inner.get() = val };
        }
        #[cfg(loom)]
        {
            self.inner.with_mut(|p| unsafe { *p = val });
        }
    }
}

/// Safe exclusive handle to an arena-backed 64-byte-aligned `f32` buffer so `#![deny(unsafe_code)]`
/// DSP modules can maintain circular history inside `ArenaPool` without `unsafe`.
#[derive(Debug)]
pub struct ArenaF32Slice {
    #[cfg(not(loom))]
    ptr: *mut f32,
    #[cfg(not(loom))]
    len: usize,
    #[cfg(loom)]
    buf: alloc::boxed::Box<[f32]>,
}

// SAFETY: Exclusively owned by a single DSP instance (`ChannelDsp`); never shared across threads.
#[cfg(not(loom))]
unsafe impl Send for ArenaF32Slice {}
// SAFETY: `&self` only reads immutable slice views and `&mut self` grants exclusive write access.
#[cfg(not(loom))]
unsafe impl Sync for ArenaF32Slice {}

impl ArenaF32Slice {
    #[inline]
    pub fn len(&self) -> usize {
        #[cfg(not(loom))]
        {
            self.len
        }
        #[cfg(loom)]
        {
            self.buf.len()
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        #[cfg(not(loom))]
        {
            // SAFETY: `ptr` points to `len` valid, 64-byte-aligned `f32` elements inside `ArenaPool`.
            unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
        }
        #[cfg(loom)]
        {
            &self.buf
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        #[cfg(not(loom))]
        {
            // SAFETY: `&mut self` guarantees exclusive access to `ptr[0..len]`.
            unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
        #[cfg(loom)]
        {
            &mut self.buf
        }
    }

    /// Volatile-zeroizes every `f32` element in this arena region.
    #[inline]
    pub fn volatile_zeroize(&mut self) {
        #[cfg(not(loom))]
        {
            // SAFETY: `self.ptr` points to `self.len` valid `f32` elements.
            unsafe {
                for i in 0..self.len {
                    core::ptr::write_volatile(self.ptr.add(i), 0.0_f32);
                }
            }
            compiler_fence(Ordering::SeqCst);
        }
        #[cfg(loom)]
        {
            self.buf.zeroize();
        }
    }
}

/// Safe exclusive handle to cache-line-aligned packet slots carved from `ArenaPool`
/// with immediate `ptr::write_volatile` scrubbing on consumption and drop.
#[derive(Debug)]
pub struct ArenaByteSlots {
    #[cfg(not(loom))]
    ptr: *mut u8,
    num_slots: usize,
    stride: usize,
    #[cfg(loom)]
    buf: alloc::boxed::Box<[u8]>,
}

// SAFETY: Exclusively owned by a single `JitterBuffer` inside `DiamPipeline`.
#[cfg(not(loom))]
unsafe impl Send for ArenaByteSlots {}
// SAFETY: `&self` only reads immutable slots and `&mut self` grants exclusive mutation.
#[cfg(not(loom))]
unsafe impl Sync for ArenaByteSlots {}

impl ArenaByteSlots {
    #[inline]
    pub const fn slot_count(&self) -> usize {
        self.num_slots
    }

    #[inline]
    pub const fn slot_stride(&self) -> usize {
        self.stride
    }

    #[inline]
    pub fn slot(&self, idx: usize) -> &[u8] {
        assert!(idx < self.num_slots, "ArenaByteSlots index out of bounds");
        let off = idx * self.stride;
        #[cfg(not(loom))]
        {
            // SAFETY: `off..off + stride` lies within the arena region allocated for this `ArenaByteSlots`.
            unsafe { core::slice::from_raw_parts(self.ptr.add(off), self.stride) }
        }
        #[cfg(loom)]
        {
            &self.buf[off..off + self.stride]
        }
    }

    #[inline]
    pub fn slot_mut(&mut self, idx: usize) -> &mut [u8] {
        assert!(idx < self.num_slots, "ArenaByteSlots index out of bounds");
        let off = idx * self.stride;
        #[cfg(not(loom))]
        {
            // SAFETY: `&mut self` enforces exclusive access to `off..off + stride`.
            unsafe { core::slice::from_raw_parts_mut(self.ptr.add(off), self.stride) }
        }
        #[cfg(loom)]
        {
            &mut self.buf[off..off + self.stride]
        }
    }

    /// Immediately overwrites slot `idx` with `0x00` using `ptr::write_volatile`.
    #[inline]
    pub fn volatile_zeroize_slot(&mut self, idx: usize) {
        assert!(idx < self.num_slots, "ArenaByteSlots index out of bounds");
        let off = idx * self.stride;
        #[cfg(not(loom))]
        {
            // SAFETY: `off..off + stride` is within bounds and exclusively borrowed.
            unsafe {
                let base = self.ptr.add(off);
                for i in 0..self.stride {
                    core::ptr::write_volatile(base.add(i), 0_u8);
                }
            }
            compiler_fence(Ordering::SeqCst);
        }
        #[cfg(loom)]
        {
            self.buf[off..off + self.stride].zeroize();
        }
    }

    /// Immediately overwrites every slot with `0x00` using `ptr::write_volatile`.
    #[inline]
    pub fn volatile_zeroize_all(&mut self) {
        #[cfg(not(loom))]
        {
            let total = self.num_slots * self.stride;
            // SAFETY: `0..total` is within bounds and exclusively borrowed.
            unsafe {
                for i in 0..total {
                    core::ptr::write_volatile(self.ptr.add(i), 0_u8);
                }
            }
            compiler_fence(Ordering::SeqCst);
        }
        #[cfg(loom)]
        {
            self.buf.zeroize();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::sync::Arc;
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[test]
    fn arena_alloc_is_64_byte_aligned_and_256kib() {
        let arena = ArenaPool::new().expect("ArenaPool::new should succeed");
        assert_eq!(arena.capacity_bytes(), 262_144);
        assert_eq!(arena.remaining_bytes(), 262_144);
        assert_eq!((arena.base.as_ptr() as usize) % CACHE_LINE_SIZE, 0);
    }

    #[test]
    fn scratch_slot_zeroizes_on_drop() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new should succeed");
        {
            let mut slot = arena.alloc_f32_slot(480).expect("alloc_f32_slot failed");
            for (i, s) in slot.iter_mut().enumerate() {
                *s = (i as f32) * 0.25 + 1.0;
            }
            assert_eq!(slot[0], 1.0);
        }
        // Re-allocating the same tail region should observe all zeroes
        let slot_again = arena.alloc_f32_slot(480).expect("re-alloc failed");
        assert!(slot_again.iter().all(|&x| x.to_bits() == 0));
    }

    #[test]
    fn arena_volatile_zeroizes_all_262144_bytes_on_drop() {
        let hook_ran = Arc::new(AtomicBool::new(false));
        let non_zero_count = Arc::new(AtomicUsize::new(usize::MAX));

        {
            let mut arena = ArenaPool::new().expect("ArenaPool::new should succeed");

            // Dirty every single byte in the entire 256 KiB arena with 0xA5
            arena.as_bytes_mut().fill(0xA5);

            let hook_ran_clone = Arc::clone(&hook_ran);
            let non_zero_clone = Arc::clone(&non_zero_count);
            arena.set_pre_dealloc_hook(move |bytes| {
                assert_eq!(bytes.len(), ARENA_BYTES);
                let dirty = bytes.iter().filter(|&&b| b != 0x00).count();
                non_zero_clone.store(dirty, Ordering::SeqCst);
                hook_ran_clone.store(true, Ordering::SeqCst);
            });
        }

        assert!(
            hook_ran.load(Ordering::SeqCst),
            "pre-dealloc hook must run on drop"
        );
        assert_eq!(
            non_zero_count.load(Ordering::SeqCst),
            0,
            "every byte of the 262,144-byte arena must be 0x00 on drop"
        );
    }

    #[test]
    fn ring_region_and_safe_helpers_work() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new should succeed");
        let raw_ptr = arena
            .alloc_ring_region(64)
            .expect("alloc_ring_region failed");
        assert_eq!((raw_ptr as usize) % CACHE_LINE_SIZE, 0);

        let storage = arena
            .alloc_ring_storage(64)
            .expect("alloc_ring_storage failed");
        ring_write_f32(&storage, 3, 42.5);
        assert_eq!(ring_read_f32(&storage, 3), 42.5);
        // Consumed slot should be scrubbed to 0.0
        assert_eq!(ring_read_f32(&storage, 3).to_bits(), 0);

        let input = [1.0_f32, 2.0, 3.0, 4.0];
        ring_write_slice(&storage, 10, &input);
        let mut out = [0.0_f32; 4];
        ring_read_slice(&storage, 10, &mut out);
        assert_eq!(out, input);
        // Consumed slice should be scrubbed to 0.0
        let mut scrub_check = [9.0_f32; 4];
        ring_read_slice(&storage, 10, &mut scrub_check);
        assert_eq!(scrub_check, [0.0_f32; 4]);
    }

    #[test]
    fn arena_rejects_oversized_allocations() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new should succeed");
        assert!(matches!(
            arena.alloc_f32_slot(ARENA_BYTES),
            Err(Error::AllocFailed)
        ));
        assert_eq!(arena.alloc_ring_region(0), Err(Error::InvalidArg));
    }
}
