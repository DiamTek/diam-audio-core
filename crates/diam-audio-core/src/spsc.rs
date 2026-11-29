use alloc::sync::Arc;
use core::cell::Cell;
use core::marker::PhantomData;

#[cfg(not(loom))]
use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
#[cfg(loom)]
use loom::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use crate::arena::{
    ring_read_f32, ring_read_slice, ring_write_f32, ring_write_slice, ArenaPool, RingStorage,
    SpscLocalCell,
};
use crate::Error;

/// Default SPSC capacity in samples (`85.33 ms` @ `48 kHz`).
pub const SPSC_CAPACITY: usize = 4096;

/// Bitmask for power-of-two capacity (`SPSC_CAPACITY - 1`).
pub const SPSC_MASK: usize = SPSC_CAPACITY - 1;

/// Target SPSC buffer fill level in samples (`20 ms` @ `48 kHz`).
pub const TARGET_FILL_SAMPLES: f32 = 960.0;

/// Drift telemetry sampling cadence in samples (`10 ms` @ `48 kHz`).
pub const DRIFT_SAMPLE_INTERVAL: usize = 480;

/// Exponential moving average smoothing factor for fill-level telemetry.
pub const DRIFT_EMA_ALPHA: f32 = 0.002;

#[repr(align(64))]
#[derive(Debug)]
struct CachePaddedAtomicUsize(AtomicUsize);

#[repr(align(64))]
#[derive(Debug)]
struct CachePaddedUsize(SpscLocalCell);

/// Wait-free, cache-line-padded Single-Producer Single-Consumer (SPSC) ring buffer
/// backed by an [`ArenaPool`] region, with integrated EMA drift telemetry.
#[derive(Debug)]
pub struct SpscRingBuffer {
    head: CachePaddedAtomicUsize,
    cached_tail: CachePaddedUsize,
    tail: CachePaddedAtomicUsize,
    cached_head: CachePaddedUsize,
    mask: usize,
    buffer_ptr: RingStorage,
    consumer_sample_count: SpscLocalCell,
    fill_ema_bits: AtomicU32,
}

impl SpscRingBuffer {
    /// Allocates a `4096`-sample [`SpscRingBuffer`] inside the provided [`ArenaPool`].
    pub fn new_in_arena(arena: &mut ArenaPool) -> Result<Self, Error> {
        Self::with_capacity_in_arena(arena, SPSC_CAPACITY)
    }

    /// Allocates an [`SpscRingBuffer`] with a power-of-two `capacity >= 2` inside [`ArenaPool`].
    pub fn with_capacity_in_arena(arena: &mut ArenaPool, capacity: usize) -> Result<Self, Error> {
        if !capacity.is_power_of_two() || capacity < 2 {
            return Err(Error::InvalidArg);
        }
        let buffer_ptr = arena.alloc_ring_storage(capacity)?;
        Ok(Self {
            head: CachePaddedAtomicUsize(AtomicUsize::new(0)),
            cached_tail: CachePaddedUsize(SpscLocalCell::new(0)),
            tail: CachePaddedAtomicUsize(AtomicUsize::new(0)),
            cached_head: CachePaddedUsize(SpscLocalCell::new(0)),
            mask: capacity - 1,
            buffer_ptr,
            consumer_sample_count: SpscLocalCell::new(0),
            fill_ema_bits: AtomicU32::new(TARGET_FILL_SAMPLES.to_bits()),
        })
    }

    /// Returns the total sample capacity of this ring buffer.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.mask + 1
    }

    /// Returns the power-of-two index mask (`capacity - 1`).
    #[inline]
    pub const fn mask(&self) -> usize {
        self.mask
    }

    /// Consumes `self` and splits it into statically exclusive `(SpscProducer, SpscConsumer)`
    /// endpoints safe to move to separate real-time threads.
    pub fn split(self) -> (SpscProducer, SpscConsumer) {
        let shared = Arc::new(self);
        let producer = SpscProducer {
            ring: Arc::clone(&shared),
            _not_sync: PhantomData,
        };
        let consumer = SpscConsumer {
            ring: shared,
            _not_sync: PhantomData,
        };
        (producer, consumer)
    }

    /// Returns the current EMA of ring fill level in samples.
    #[inline]
    pub fn fill_ema(&self) -> f32 {
        f32::from_bits(self.fill_ema_bits.load(Ordering::Relaxed))
    }

    /// Returns fill deviation `fill_ema - 960.0` for the Stage 5 PI drift controller.
    #[inline]
    pub fn fill_deviation(&self) -> f32 {
        self.fill_ema() - TARGET_FILL_SAMPLES
    }

    /// Returns an approximate count of samples available to read.
    #[inline]
    pub fn available_read(&self) -> usize {
        let head = self.head.0.load(Ordering::Acquire);
        let tail = self.tail.0.load(Ordering::Acquire);
        head.wrapping_sub(tail)
    }

    /// Returns an approximate count of free sample slots available to write.
    #[inline]
    pub fn available_write(&self) -> usize {
        self.capacity().saturating_sub(self.available_read())
    }

    /// Pushes a single sample when owning `&mut self` exclusively.
    #[inline]
    pub fn push(&mut self, value: f32) -> Result<(), f32> {
        self.push_inner(value)
    }

    /// Pops a single sample when owning `&mut self` exclusively.
    #[inline]
    pub fn pop(&mut self) -> Option<f32> {
        self.pop_inner()
    }

    /// Pushes as many samples from `src` as fit, returning the number written.
    #[inline]
    pub fn push_slice(&mut self, src: &[f32]) -> usize {
        self.push_slice_inner(src)
    }

    /// Pops up to `dst.len()` samples into `dst`, returning the number read.
    #[inline]
    pub fn pop_slice(&mut self, dst: &mut [f32]) -> usize {
        self.pop_slice_inner(dst)
    }

    /// Resets indices, telemetry, and scrubs the ring buffer contents.
    pub fn reset(&mut self) {
        self.head.0.store(0, Ordering::Release);
        self.tail.0.store(0, Ordering::Release);
        self.cached_tail.0.set(0);
        self.cached_head.0.set(0);
        self.consumer_sample_count.set(0);
        self.fill_ema_bits
            .store(TARGET_FILL_SAMPLES.to_bits(), Ordering::Relaxed);
        for i in 0..self.capacity() {
            ring_write_f32(&self.buffer_ptr, i, 0.0_f32);
        }
    }

    #[inline]
    fn push_inner(&self, value: f32) -> Result<(), f32> {
        let head = self.head.0.load(Ordering::Relaxed);
        let mut cached_tail = self.cached_tail.0.get();
        if head.wrapping_sub(cached_tail) > self.mask {
            cached_tail = self.tail.0.load(Ordering::Acquire);
            self.cached_tail.0.set(cached_tail);
            if head.wrapping_sub(cached_tail) > self.mask {
                return Err(value);
            }
        }
        ring_write_f32(&self.buffer_ptr, head & self.mask, value);
        self.head.0.store(head.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    #[inline]
    fn push_slice_inner(&self, src: &[f32]) -> usize {
        if src.is_empty() {
            return 0;
        }
        let head = self.head.0.load(Ordering::Relaxed);
        let cap = self.capacity();
        let mut cached_tail = self.cached_tail.0.get();
        let mut free = cap - head.wrapping_sub(cached_tail);
        if free < src.len() {
            cached_tail = self.tail.0.load(Ordering::Acquire);
            self.cached_tail.0.set(cached_tail);
            free = cap - head.wrapping_sub(cached_tail);
        }

        let to_write = src.len().min(free);
        if to_write == 0 {
            return 0;
        }

        let start = head & self.mask;
        let first = to_write.min(cap - start);
        ring_write_slice(&self.buffer_ptr, start, &src[..first]);
        if first < to_write {
            ring_write_slice(&self.buffer_ptr, 0, &src[first..to_write]);
        }

        self.head
            .0
            .store(head.wrapping_add(to_write), Ordering::Release);
        to_write
    }

    #[inline]
    fn pop_inner(&self) -> Option<f32> {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let mut cached_head = self.cached_head.0.get();
        if cached_head == tail {
            cached_head = self.head.0.load(Ordering::Acquire);
            self.cached_head.0.set(cached_head);
            if cached_head == tail {
                return None;
            }
        }

        let value = ring_read_f32(&self.buffer_ptr, tail & self.mask);
        let new_tail = tail.wrapping_add(1);
        self.tail.0.store(new_tail, Ordering::Release);
        self.record_popped(1, new_tail);
        Some(value)
    }

    #[inline]
    fn pop_slice_inner(&self, dst: &mut [f32]) -> usize {
        if dst.is_empty() {
            return 0;
        }
        let tail = self.tail.0.load(Ordering::Relaxed);
        let mut cached_head = self.cached_head.0.get();
        let mut avail = cached_head.wrapping_sub(tail);
        if avail < dst.len() {
            cached_head = self.head.0.load(Ordering::Acquire);
            self.cached_head.0.set(cached_head);
            avail = cached_head.wrapping_sub(tail);
        }

        let to_read = dst.len().min(avail);
        if to_read == 0 {
            return 0;
        }

        let cap = self.capacity();
        let start = tail & self.mask;
        let first = to_read.min(cap - start);
        ring_read_slice(&self.buffer_ptr, start, &mut dst[..first]);
        if first < to_read {
            ring_read_slice(&self.buffer_ptr, 0, &mut dst[first..to_read]);
        }

        let new_tail = tail.wrapping_add(to_read);
        self.tail.0.store(new_tail, Ordering::Release);
        self.record_popped(to_read, new_tail);
        to_read
    }

    #[inline]
    fn record_popped(&self, count: usize, new_tail: usize) {
        let mut acc = self.consumer_sample_count.get().saturating_add(count);
        if acc >= DRIFT_SAMPLE_INTERVAL {
            acc %= DRIFT_SAMPLE_INTERVAL;
            let head = self.head.0.load(Ordering::Acquire);
            self.cached_head.0.set(head);
            let fill = head.wrapping_sub(new_tail) as f32;
            let prev_ema = f32::from_bits(self.fill_ema_bits.load(Ordering::Relaxed));
            let next_ema = (1.0_f32 - DRIFT_EMA_ALPHA) * prev_ema + DRIFT_EMA_ALPHA * fill;
            self.fill_ema_bits
                .store(next_ema.to_bits(), Ordering::Relaxed);
        }
        self.consumer_sample_count.set(acc);
    }
}

/// Exclusive producer endpoint of [`SpscRingBuffer`]. `Send`, `!Sync`.
#[derive(Debug)]
pub struct SpscProducer {
    ring: Arc<SpscRingBuffer>,
    _not_sync: PhantomData<Cell<()>>,
}

impl SpscProducer {
    #[inline]
    pub fn push(&mut self, value: f32) -> Result<(), f32> {
        self.ring.push_inner(value)
    }

    #[inline]
    pub fn push_slice(&mut self, src: &[f32]) -> usize {
        self.ring.push_slice_inner(src)
    }

    #[inline]
    pub fn available_write(&self) -> usize {
        self.ring.available_write()
    }

    #[inline]
    pub fn fill_deviation(&self) -> f32 {
        self.ring.fill_deviation()
    }
}

/// Exclusive consumer endpoint of [`SpscRingBuffer`]. `Send`, `!Sync`.
#[derive(Debug)]
pub struct SpscConsumer {
    ring: Arc<SpscRingBuffer>,
    _not_sync: PhantomData<Cell<()>>,
}

impl SpscConsumer {
    #[inline]
    pub fn pop(&mut self) -> Option<f32> {
        self.ring.pop_inner()
    }

    #[inline]
    pub fn pop_slice(&mut self, dst: &mut [f32]) -> usize {
        self.ring.pop_slice_inner(dst)
    }

    #[inline]
    pub fn available_read(&self) -> usize {
        self.ring.available_read()
    }

    #[inline]
    pub fn fill_ema(&self) -> f32 {
        self.ring.fill_ema()
    }

    #[inline]
    pub fn fill_deviation(&self) -> f32 {
        self.ring.fill_deviation()
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    extern crate std;

    use super::*;
    use alloc::vec;
    use core::mem::{align_of, offset_of};

    #[test]
    fn spsc_cache_line_layout_and_capacity() {
        assert_eq!(align_of::<CachePaddedAtomicUsize>(), 64);
        assert_eq!(align_of::<CachePaddedUsize>(), 64);

        let h = offset_of!(SpscRingBuffer, head);
        let ct = offset_of!(SpscRingBuffer, cached_tail);
        let t = offset_of!(SpscRingBuffer, tail);
        let ch = offset_of!(SpscRingBuffer, cached_head);

        assert_eq!(h % 64, 0);
        assert_eq!(ct % 64, 0);
        assert_eq!(t % 64, 0);
        assert_eq!(ch % 64, 0);
        assert!(ct - h >= 64);
        assert!(t - ct >= 64);
        assert!(ch - t >= 64);

        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let ring = SpscRingBuffer::new_in_arena(&mut arena).expect("SpscRingBuffer failed");
        assert_eq!(ring.capacity(), 4096);
        assert_eq!(ring.mask(), 4095);
    }

    #[test]
    fn spsc_single_thread_wraparound_and_slices() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let mut ring = SpscRingBuffer::new_in_arena(&mut arena).expect("SpscRingBuffer failed");

        assert_eq!(ring.pop(), None);

        // Fill near capacity, pop partially, then wrap around several times
        for round in 0..10 {
            let chunk: alloc::vec::Vec<f32> = (0..1000)
                .map(|i| (round * 1000 + i) as f32)
                .collect();
            let written = ring.push_slice(&chunk);
            assert_eq!(written, 1000);

            let mut out = vec![0.0_f32; 1000];
            let read = ring.pop_slice(&mut out);
            assert_eq!(read, 1000);
            assert_eq!(out, chunk);
        }

        // Fill completely to 4096 and verify 4097th push is rejected
        for i in 0..SPSC_CAPACITY {
            assert_eq!(ring.push(i as f32), Ok(()));
        }
        assert_eq!(ring.push(9999.0), Err(9999.0));

        for i in 0..SPSC_CAPACITY {
            assert_eq!(ring.pop(), Some(i as f32));
        }
        assert_eq!(ring.pop(), None);
    }

    #[test]
    fn spsc_drift_telemetry_ema_tracks_fill_deviation() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (mut prod, mut cons) = SpscRingBuffer::new_in_arena(&mut arena)
            .expect("SpscRingBuffer failed")
            .split();

        // Initial fill deviation starts at 0.0 (EMA = 960.0)
        assert!((cons.fill_deviation() - 0.0).abs() < 1e-6);

        // Maintain steady fill of 1440 samples (+480 above target 960)
        let prefill = vec![0.5_f32; 1440];
        assert_eq!(prod.push_slice(&prefill), 1440);

        let block = vec![0.25_f32; 480];
        let mut out = vec![0.0_f32; 480];

        // Each iteration: push 480 (fill=1920), pop 480 (fill=1440 at 480-sample mark)
        let mut expected_ema = TARGET_FILL_SAMPLES;
        for _ in 0..20 {
            assert_eq!(prod.push_slice(&block), 480);
            assert_eq!(cons.pop_slice(&mut out), 480);
            expected_ema = (1.0 - DRIFT_EMA_ALPHA) * expected_ema + DRIFT_EMA_ALPHA * 1440.0;
        }

        assert!(
            (cons.fill_ema() - expected_ema).abs() < 1e-4,
            "expected EMA {expected_ema}, got {}",
            cons.fill_ema()
        );
        assert!(
            cons.fill_deviation() > 0.0,
            "expected positive fill deviation when buffered above 960"
        );
    }

    #[test]
    fn spsc_multithreaded_stream_integrity() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let (mut prod, mut cons) = SpscRingBuffer::new_in_arena(&mut arena)
            .expect("SpscRingBuffer failed")
            .split();

        const TOTAL: usize = 100_000;

        let producer_handle = std::thread::spawn(move || {
            for i in 0..TOTAL {
                let val = i as f32;
                while prod.push(val).is_err() {
                    std::hint::spin_loop();
                }
            }
        });

        let consumer_handle = std::thread::spawn(move || {
            for i in 0..TOTAL {
                let val = loop {
                    if let Some(v) = cons.pop() {
                        break v;
                    }
                    std::hint::spin_loop();
                };
                assert_eq!(val, i as f32);
            }
        });

        producer_handle.join().expect("producer panicked");
        consumer_handle.join().expect("consumer panicked");
        drop(arena);
    }
}

#[cfg(all(test, loom))]
mod loom_tests {
    use super::*;

    #[test]
    fn loom_spsc_concurrency() {
        loom::model(|| {
            let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
            // Capacity 2 with 3 items forces full queue, backpressure, and wrap-around
            let (mut prod, mut cons) = SpscRingBuffer::with_capacity_in_arena(&mut arena, 2)
                .expect("SpscRingBuffer failed")
                .split();

            let producer = loom::thread::spawn(move || {
                for i in 1..=3 {
                    let val = i as f32;
                    while prod.push(val).is_err() {
                        loom::thread::yield_now();
                    }
                }
            });

            let consumer = loom::thread::spawn(move || {
                for i in 1..=3 {
                    let val = loop {
                        if let Some(v) = cons.pop() {
                            break v;
                        }
                        loom::thread::yield_now();
                    };
                    assert_eq!(val, i as f32);
                }
            });

            producer.join().expect("producer thread panicked");
            consumer.join().expect("consumer thread panicked");
            drop(arena);
        });
    }
}