//! Lock-free, arena-backed QUIC jitter buffer with adaptive playout watermarks and LBRR FEC/PLC integration.

use zeroize::Zeroize;

use crate::Error;
use crate::arena::{ArenaByteSlots, ArenaPool};

/// Number of packet slots carved from [`ArenaPool`] for the jitter window.
pub const JITTER_SLOTS: usize = 16;

/// Maximum packet payload capacity per slot in bytes.
pub const MAX_PACKET_BYTES: usize = diam_audio_codec::MAX_PACKET_BYTES;

/// Minimum adaptive playout target watermark in milliseconds.
pub const MIN_TARGET_DELAY_MS: u32 = 20;

/// Maximum adaptive playout target watermark in milliseconds.
pub const MAX_TARGET_DELAY_MS: u32 = 80;

const INTERNAL_SAMPLE_RATE_HZ: u64 = 48_000;

/// Outcome of popping one playout frame from [`JitterBuffer::pop_frame_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PopOutcome {
    /// Initial pre-roll has not reached [`JitterBuffer::target_fill_frames`] yet.
    Buffering,
    /// Packet `N` was consumed, passed to the decoder callback, and immediately volatile-zeroized.
    Decoded(usize),
    /// Packet `N` was missing; packet `N + 1` was inspected for LBRR FEC without consuming or scrubbing `N + 1`.
    Fec(usize),
    /// Both `N` and `N + 1` were missing; packet loss concealment (`None`) was invoked.
    Plc(usize),
}

#[derive(Debug, Clone, Copy, Default)]
struct SlotMeta {
    occupied: bool,
    len: usize,
    seq: u32,
    timestamp_48k: u32,
}

impl SlotMeta {
    #[inline]
    fn clear(&mut self) {
        self.occupied = false;
        self.len = 0;
        self.seq = 0;
        self.timestamp_48k = 0;
    }
}

/// Zero-allocation, arena-backed QUIC jitter buffer with wraparound-safe sequence
/// ordering, adaptive `20..=80 ms` playout watermark, LBRR FEC lookahead, and
/// immediate `ptr::write_volatile` slot scrubbing on consumption and drop.
#[derive(Debug)]
pub struct JitterBuffer {
    slots: ArenaByteSlots,
    meta: [SlotMeta; JITTER_SLOTS],
    frame_ms: u32,
    frame_samples_48k: usize,
    has_sequence: bool,
    primed: bool,
    next_playout_seq: u32,
    buffered_count: usize,
    last_seq: u32,
    last_timestamp_48k: u32,
    last_raw_arrival_us: u64,
    effective_arrival_us: u64,
    jitter_q4_us: u64,
    target_delay_ms: u32,
    duplicate_drops: u64,
    late_drops: u64,
    ahead_drops: u64,
    evicted_packets: u64,
}

impl JitterBuffer {
    /// Allocates a [`JITTER_SLOTS`]-slot jitter buffer directly inside `arena`.
    ///
    /// Supported `frame_ms` values are `10` and `20`.
    pub fn new(arena: &mut ArenaPool, frame_ms: u32) -> Result<Self, Error> {
        if frame_ms != 10 && frame_ms != 20 {
            return Err(Error::InvalidArg);
        }
        let slots = arena.alloc_byte_slots(JITTER_SLOTS, MAX_PACKET_BYTES)?;
        let frame_samples_48k = (INTERNAL_SAMPLE_RATE_HZ as usize * frame_ms as usize) / 1000;

        Ok(Self {
            slots,
            meta: [SlotMeta::default(); JITTER_SLOTS],
            frame_ms,
            frame_samples_48k,
            has_sequence: false,
            primed: false,
            next_playout_seq: 0,
            buffered_count: 0,
            last_seq: 0,
            last_timestamp_48k: 0,
            last_raw_arrival_us: 0,
            effective_arrival_us: 0,
            jitter_q4_us: 0,
            target_delay_ms: MIN_TARGET_DELAY_MS,
            duplicate_drops: 0,
            late_drops: 0,
            ahead_drops: 0,
            evicted_packets: 0,
        })
    }

    #[inline]
    const fn slot_index(seq: u32) -> usize {
        (seq as usize) & (JITTER_SLOTS - 1)
    }

    /// Inserts an encoded packet into the arena jitter window with zero heap allocations.
    ///
    /// - Empty `packet` returns `Err(Error::InvalidArg)`.
    /// - `packet.len() > MAX_PACKET_BYTES` or `> slot_stride` returns `Err(Error::BufferTooSmall)`.
    /// - Returns `Ok(true)` if the packet was buffered, or `Ok(false)` if suppressed as a
    ///   duplicate, late/stale packet, or far-ahead out-of-window packet.
    /// - If all `16` slots are occupied and `seq == next_playout_seq.wrapping_add(16)`,
    ///   the oldest slot (`next_playout_seq`) is evicted, volatile-zeroized, and replaced.
    pub fn push_packet(
        &mut self,
        seq: u32,
        timestamp_48k: u32,
        arrival_us: u64,
        packet: &[u8],
    ) -> Result<bool, Error> {
        if packet.is_empty() {
            return Err(Error::InvalidArg);
        }
        if packet.len() > MAX_PACKET_BYTES || packet.len() > self.slots.slot_stride() {
            return Err(Error::BufferTooSmall);
        }

        if !self.has_sequence {
            self.has_sequence = true;
            self.next_playout_seq = seq;
            self.last_seq = seq;
            self.last_timestamp_48k = timestamp_48k;
            self.last_raw_arrival_us = arrival_us;
            self.effective_arrival_us = arrival_us;

            let idx = Self::slot_index(seq);
            self.write_slot(idx, seq, timestamp_48k, packet);
            self.buffered_count = 1;
            return Ok(true);
        }

        let delta = seq.wrapping_sub(self.next_playout_seq) as i32;
        if delta < 0 {
            self.late_drops = self.late_drops.saturating_add(1);
            return Ok(false);
        }

        if delta >= JITTER_SLOTS as i32 {
            if self.buffered_count == JITTER_SLOTS && delta == JITTER_SLOTS as i32 {
                let evict_idx = Self::slot_index(self.next_playout_seq);
                if self.meta[evict_idx].occupied {
                    self.meta[evict_idx].clear();
                    self.slots.volatile_zeroize_slot(evict_idx);
                    self.buffered_count = self.buffered_count.saturating_sub(1);
                    self.evicted_packets = self.evicted_packets.saturating_add(1);
                }
                self.next_playout_seq = self.next_playout_seq.wrapping_add(1);
            } else {
                self.ahead_drops = self.ahead_drops.saturating_add(1);
                return Ok(false);
            }
        }

        let idx = Self::slot_index(seq);
        if self.meta[idx].occupied {
            if self.meta[idx].seq == seq {
                self.duplicate_drops = self.duplicate_drops.saturating_add(1);
            } else {
                self.ahead_drops = self.ahead_drops.saturating_add(1);
            }
            return Ok(false);
        }

        self.update_jitter_estimate(seq, timestamp_48k, arrival_us);
        self.write_slot(idx, seq, timestamp_48k, packet);
        self.buffered_count += 1;
        Ok(true)
    }

    /// Consumes the next playout frame via `callback(packet_opt, is_fec)` without copying
    /// packet bytes out of the arena.
    ///
    /// - Returns `Ok(PopOutcome::Buffering)` during initial pre-roll until
    ///   `buffered_frames() >= target_fill_frames()`.
    /// - When slot `N` is present: passes `Some(slot_n_bytes)` with `is_fec = false`,
    ///   immediately volatile-zeroizes slot `N`, and advances `next_playout_seq` to `N + 1`.
    /// - When slot `N` is missing and `N + 1` is present: passes `Some(slot_n1_bytes)` with
    ///   `is_fec = true` for LBRR inspection without consuming or zeroizing `N + 1`, and
    ///   advances `next_playout_seq` to `N + 1`.
    /// - When both `N` and `N + 1` are missing: passes `None` with `is_fec = false` for PLC
    ///   and advances `next_playout_seq` to `N + 1`.
    pub fn pop_frame_with<F>(&mut self, mut callback: F) -> Result<PopOutcome, Error>
    where
        F: FnMut(Option<&mut [u8]>, bool) -> Result<usize, Error>,
    {
        if !self.primed {
            if !self.has_sequence || self.buffered_count < self.target_fill_frames() {
                return Ok(PopOutcome::Buffering);
            }
            self.primed = true;
        }

        let seq_n = self.next_playout_seq;
        let idx_n = Self::slot_index(seq_n);
        if self.meta[idx_n].occupied && self.meta[idx_n].seq == seq_n {
            let len = self.meta[idx_n].len;
            let res = {
                let pkt = &mut self.slots.slot_mut(idx_n)[..len];
                callback(Some(pkt), false)
            };
            self.meta[idx_n].clear();
            self.slots.volatile_zeroize_slot(idx_n);
            self.buffered_count = self.buffered_count.saturating_sub(1);
            self.next_playout_seq = seq_n.wrapping_add(1);
            let samples = res?;
            return Ok(PopOutcome::Decoded(samples));
        }

        let seq_n1 = seq_n.wrapping_add(1);
        let idx_n1 = Self::slot_index(seq_n1);
        if self.meta[idx_n1].occupied && self.meta[idx_n1].seq == seq_n1 {
            let len = self.meta[idx_n1].len;
            let res = {
                let pkt = &mut self.slots.slot_mut(idx_n1)[..len];
                callback(Some(pkt), true)
            };
            self.next_playout_seq = seq_n1;
            let samples = res?;
            return Ok(PopOutcome::Fec(samples));
        }

        let res = callback(None, false);
        self.next_playout_seq = seq_n1;
        let samples = res?;
        Ok(PopOutcome::Plc(samples))
    }

    /// Resets sequence tracking, jitter statistics, and volatile-zeroizes every arena slot.
    pub fn reset(&mut self) {
        self.slots.volatile_zeroize_all();
        for m in &mut self.meta {
            m.clear();
        }
        self.has_sequence = false;
        self.primed = false;
        self.next_playout_seq = 0;
        self.buffered_count = 0;
        self.last_seq = 0;
        self.last_timestamp_48k = 0;
        self.last_raw_arrival_us = 0;
        self.effective_arrival_us = 0;
        self.jitter_q4_us = 0;
        self.target_delay_ms = MIN_TARGET_DELAY_MS;
        self.duplicate_drops = 0;
        self.late_drops = 0;
        self.ahead_drops = 0;
        self.evicted_packets = 0;
    }

    /// Returns `true` once the pre-roll target watermark has been reached.
    #[inline]
    pub const fn is_primed(&self) -> bool {
        self.primed
    }

    /// Returns the next expected playout sequence number.
    #[inline]
    pub const fn next_playout_seq(&self) -> u32 {
        self.next_playout_seq
    }

    /// Returns the configured frame duration in milliseconds (`10` or `20`).
    #[inline]
    pub const fn frame_ms(&self) -> u32 {
        self.frame_ms
    }

    /// Returns the adaptive target playout delay in milliseconds (`20..=80`).
    #[inline]
    pub const fn target_delay_ms(&self) -> u32 {
        self.target_delay_ms
    }

    /// Returns the adaptive target fill watermark in frames (`2..=8` for `10 ms`, `1..=4` for `20 ms`).
    #[inline]
    pub const fn target_fill_frames(&self) -> usize {
        (self.target_delay_ms / self.frame_ms) as usize
    }

    /// Returns the number of packets currently buffered in the arena window.
    #[inline]
    pub const fn buffered_frames(&self) -> usize {
        self.buffered_count
    }

    /// Returns the currently buffered audio duration in 48 kHz samples per channel.
    #[inline]
    pub const fn current_fill_samples_48k(&self) -> usize {
        self.buffered_count * self.frame_samples_48k
    }

    /// Returns the adaptive target fill watermark in 48 kHz samples per channel.
    #[inline]
    pub const fn target_fill_samples_48k(&self) -> usize {
        self.target_fill_frames() * self.frame_samples_48k
    }

    /// Returns the smoothed RFC 3550 inter-arrival jitter estimate in microseconds.
    #[inline]
    pub const fn jitter_us(&self) -> u64 {
        self.jitter_q4_us >> 4
    }

    /// Returns total duplicate packets suppressed.
    #[inline]
    pub const fn duplicate_drops(&self) -> u64 {
        self.duplicate_drops
    }

    /// Returns total late/stale packets dropped.
    #[inline]
    pub const fn late_drops(&self) -> u64 {
        self.late_drops
    }

    /// Returns total far-ahead out-of-window packets dropped.
    #[inline]
    pub const fn ahead_drops(&self) -> u64 {
        self.ahead_drops
    }

    /// Returns total oldest packets evicted when the 16-slot ring wrapped while full.
    #[inline]
    pub const fn evicted_packets(&self) -> u64 {
        self.evicted_packets
    }

    /// Returns `true` if every byte in jitter slot `seq & (JITTER_SLOTS - 1)` is `0x00`.
    #[inline]
    pub fn slot_is_zeroized(&self, seq: u32) -> bool {
        let idx = Self::slot_index(seq);
        self.slots.slot(idx).iter().all(|&b| b == 0)
    }

    /// Returns `true` if all `16` arena packet slots are completely `0x00`.
    #[inline]
    pub fn all_slots_zeroized(&self) -> bool {
        (0..JITTER_SLOTS).all(|i| self.slots.slot(i).iter().all(|&b| b == 0))
    }

    #[inline]
    fn write_slot(&mut self, idx: usize, seq: u32, timestamp_48k: u32, packet: &[u8]) {
        let dst = self.slots.slot_mut(idx);
        dst[..packet.len()].copy_from_slice(packet);
        self.meta[idx] = SlotMeta {
            occupied: true,
            len: packet.len(),
            seq,
            timestamp_48k,
        };
    }

    fn update_jitter_estimate(&mut self, seq: u32, timestamp_48k: u32, arrival_us: u64) {
        let arrival_delta_us: i64 = if arrival_us == 0 && self.last_raw_arrival_us == 0 {
            let seq_step = seq.wrapping_sub(self.last_seq) as i32 as i64;
            let step_frames = if seq_step > 0 { seq_step } else { 1 };
            let delta = step_frames
                .saturating_mul(self.frame_ms as i64)
                .saturating_mul(1_000);
            self.effective_arrival_us = self
                .effective_arrival_us
                .saturating_add(delta.max(0) as u64);
            delta
        } else {
            let delta = arrival_us.wrapping_sub(self.effective_arrival_us) as i64;
            self.effective_arrival_us = arrival_us;
            self.last_raw_arrival_us = arrival_us;
            delta
        };

        let ts_delta_us: i64 = if timestamp_48k == 0 && self.last_timestamp_48k == 0 {
            let seq_step = seq.wrapping_sub(self.last_seq) as i32 as i64;
            seq_step
                .saturating_mul(self.frame_ms as i64)
                .saturating_mul(1_000)
        } else {
            let ts_delta_samples =
                timestamp_48k.wrapping_sub(self.last_timestamp_48k) as i32 as i64;
            (ts_delta_samples.saturating_mul(1_000_000)) / (INTERNAL_SAMPLE_RATE_HZ as i64)
        };

        let d_abs_us = arrival_delta_us.saturating_sub(ts_delta_us).unsigned_abs();
        let decay = self.jitter_q4_us.div_ceil(16);
        self.jitter_q4_us = self
            .jitter_q4_us
            .saturating_sub(decay)
            .saturating_add(d_abs_us);

        let jitter_us = self.jitter_q4_us >> 4;
        let jitter_margin_ms = (jitter_us.saturating_mul(4) / 1_000) as u32;
        let raw_ms = MIN_TARGET_DELAY_MS
            .saturating_add(jitter_margin_ms)
            .clamp(MIN_TARGET_DELAY_MS, MAX_TARGET_DELAY_MS);
        let frames = raw_ms.div_ceil(self.frame_ms).clamp(
            MIN_TARGET_DELAY_MS / self.frame_ms,
            MAX_TARGET_DELAY_MS / self.frame_ms,
        );
        self.target_delay_ms = frames * self.frame_ms;

        self.last_seq = seq;
        self.last_timestamp_48k = timestamp_48k;
    }

    #[cfg(test)]
    fn raw_slot(&self, idx: usize) -> &[u8] {
        self.slots.slot(idx)
    }
}

impl Zeroize for JitterBuffer {
    fn zeroize(&mut self) {
        self.reset();
    }
}

impl Drop for JitterBuffer {
    fn drop(&mut self) {
        self.slots.volatile_zeroize_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn arena_backing_uses_16_slots_and_rejects_invalid_args() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let before = arena.remaining_bytes();

        assert_eq!(
            JitterBuffer::new(&mut arena, 15).expect_err("expected InvalidArg for 15 ms"),
            Error::InvalidArg
        );

        let mut jb = JitterBuffer::new(&mut arena, 10).expect("JitterBuffer::new failed");
        assert_eq!(jb.slots.slot_count(), JITTER_SLOTS);
        assert!(jb.slots.slot_stride() >= MAX_PACKET_BYTES);
        assert!(arena.remaining_bytes() < before);
        assert_eq!(jb.target_delay_ms(), 20);
        assert_eq!(jb.target_fill_frames(), 2);
        assert_eq!(jb.target_fill_samples_48k(), 960);

        assert_eq!(jb.push_packet(0, 0, 0, &[]), Err(Error::InvalidArg));
        let oversized = vec![0xAB_u8; MAX_PACKET_BYTES + 1];
        assert_eq!(
            jb.push_packet(0, 0, 0, &oversized),
            Err(Error::BufferTooSmall)
        );
    }

    #[test]
    fn out_of_order_insertion_and_duplicate_suppression() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let mut jb = JitterBuffer::new(&mut arena, 10).expect("JitterBuffer::new failed");

        assert_eq!(jb.push_packet(10, 4800, 100_000, &[0x10; 80]), Ok(true));
        // Still buffering until target_fill_frames (2) is reached.
        let mut called = false;
        assert_eq!(
            jb.pop_frame_with(|_, _| {
                called = true;
                Ok(480)
            }),
            Ok(PopOutcome::Buffering)
        );
        assert!(!called);
        assert!(!jb.is_primed());

        // Out-of-order insertion inside [next_playout_seq .. next_playout_seq + 16).
        assert_eq!(jb.push_packet(12, 5760, 120_000, &[0x12; 80]), Ok(true));
        assert_eq!(jb.push_packet(11, 5280, 130_000, &[0x11; 80]), Ok(true));

        // Duplicate must be suppressed without overwriting slot 11's valid bytes.
        assert_eq!(jb.push_packet(11, 5280, 131_000, &[0xFF; 80]), Ok(false));
        assert_eq!(jb.duplicate_drops(), 1);
        assert_eq!(jb.buffered_frames(), 3);

        // Stale and far-ahead packets must be rejected.
        assert_eq!(jb.push_packet(9, 4320, 132_000, &[0x09; 80]), Ok(false));
        assert_eq!(jb.late_drops(), 1);
        assert_eq!(jb.push_packet(30, 14400, 133_000, &[0x30; 80]), Ok(false));
        assert_eq!(jb.ahead_drops(), 1);

        // Pop in strict sequence order: 10, 11, 12.
        let mut popped_bytes = Vec::new();
        for expected_byte in [0x10_u8, 0x11_u8, 0x12_u8] {
            let out = jb
                .pop_frame_with(|pkt, is_fec| {
                    assert!(!is_fec);
                    let p = pkt.expect("expected packet");
                    assert_eq!(p.len(), 80);
                    popped_bytes.push(p[0]);
                    Ok(480)
                })
                .expect("pop failed");
            assert_eq!(out, PopOutcome::Decoded(480));
            assert_eq!(popped_bytes.last().copied(), Some(expected_byte));
        }
        assert!(jb.is_primed());
        assert_eq!(jb.buffered_frames(), 0);
        assert_eq!(jb.next_playout_seq(), 13);
    }

    #[test]
    fn sequence_wraparound_across_u32_max() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let mut jb = JitterBuffer::new(&mut arena, 20).expect("JitterBuffer::new failed");

        let seqs = [u32::MAX - 2, u32::MAX - 1, u32::MAX, 0_u32, 1_u32, 2_u32];
        // Insert with out-of-order pair across wrap boundary.
        let order = [0usize, 1, 3, 2, 5, 4];
        for &i in &order {
            let s = seqs[i];
            let ts = s.wrapping_mul(960);
            let arr = (i as u64) * 20_000;
            let payload = [(i as u8) + 1; 64];
            assert_eq!(jb.push_packet(s, ts, arr, &payload), Ok(true));
        }
        // Stale packet prior to u32::MAX - 2 must still be detected across wraparound.
        assert_eq!(
            jb.push_packet(u32::MAX - 3, 0, 200_000, &[0xEE; 64]),
            Ok(false)
        );
        assert_eq!(jb.late_drops(), 1);

        for (i, &s) in seqs.iter().enumerate() {
            assert_eq!(jb.next_playout_seq(), s);
            let out = jb
                .pop_frame_with(|pkt, is_fec| {
                    assert!(!is_fec);
                    let p = pkt.expect("expected wrapped packet");
                    assert_eq!(p[0], (i as u8) + 1);
                    Ok(960)
                })
                .expect("pop failed");
            assert_eq!(out, PopOutcome::Decoded(960));
        }
        assert_eq!(jb.next_playout_seq(), 3);
    }

    #[test]
    fn adaptive_watermark_responds_to_jitter_and_decays() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let mut jb = JitterBuffer::new(&mut arena, 10).expect("JitterBuffer::new failed");

        // Steady stream -> watermark stays at 20 ms (2 frames).
        for seq in 0..8_u32 {
            assert_eq!(
                jb.push_packet(seq, seq * 480, (seq as u64) * 10_000, &[0x2A; 40]),
                Ok(true)
            );
            let _ = jb.pop_frame_with(|_, _| Ok(480));
        }
        assert_eq!(jb.target_delay_ms(), 20);
        assert_eq!(jb.target_fill_frames(), 2);

        // Inject heavy 35 ms arrival jitter spikes -> watermark rises up to 80 ms.
        let mut ts = 8 * 480_u32;
        let mut arrival = 80_000_u64;
        for step in 0..32_u32 {
            let seq = 8 + step;
            let spike = if step % 2 == 0 { 35_000 } else { 0 };
            arrival += 10_000 + spike;
            ts += 480;
            assert_eq!(jb.push_packet(seq, ts, arrival, &[0x5B; 40]), Ok(true));
            let _ = jb.pop_frame_with(|_, _| Ok(480));
        }
        assert!(
            jb.target_delay_ms() >= 50 && jb.target_delay_ms() <= MAX_TARGET_DELAY_MS,
            "expected elevated watermark in 50..=80 ms, got {} ms",
            jb.target_delay_ms()
        );
        assert!(jb.target_fill_frames() >= 5 && jb.target_fill_frames() <= 8);

        // Return to steady stream -> jitter decays back toward 20 ms.
        let peak_delay = jb.target_delay_ms();
        for step in 0..128_u32 {
            let seq = 40 + step;
            arrival += 10_000;
            ts += 480;
            assert_eq!(jb.push_packet(seq, ts, arrival, &[0x1C; 40]), Ok(true));
            let _ = jb.pop_frame_with(|_, _| Ok(480));
        }
        assert!(jb.target_delay_ms() < peak_delay);
        assert_eq!(jb.target_delay_ms(), MIN_TARGET_DELAY_MS);
    }

    #[test]
    fn lbrr_fec_inspects_next_slot_without_consuming_then_plc_on_double_loss() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let mut jb = JitterBuffer::new(&mut arena, 10).expect("JitterBuffer::new failed");

        // Buffer seq 0 and seq 2 (seq 1 is lost), plus seq 3 to verify buffering count.
        assert_eq!(jb.push_packet(0, 0, 0, &[0xAA; 80]), Ok(true));
        assert_eq!(jb.push_packet(2, 960, 20_000, &[0xCC; 80]), Ok(true));
        assert_eq!(jb.current_fill_samples_48k(), 960);

        // Tick 1: seq 0 normal decode.
        assert_eq!(
            jb.pop_frame_with(|pkt, is_fec| {
                assert!(!is_fec);
                assert_eq!(pkt.expect("seq 0")[0], 0xAA);
                Ok(480)
            }),
            Ok(PopOutcome::Decoded(480))
        );
        // Slot 0 must be volatile-zeroized immediately.
        assert!(
            jb.raw_slot(JitterBuffer::slot_index(0))
                .iter()
                .all(|&b| b == 0)
        );

        // Tick 2: seq 1 is missing, seq 2 is present -> FEC inspection of seq 2 WITHOUT zeroizing seq 2!
        assert_eq!(
            jb.pop_frame_with(|pkt, is_fec| {
                assert!(is_fec);
                let p = pkt.expect("expected seq 2 for LBRR FEC");
                assert_eq!(p[0], 0xCC);
                Ok(480)
            }),
            Ok(PopOutcome::Fec(480))
        );
        assert_eq!(jb.next_playout_seq(), 2);
        assert_eq!(jb.buffered_frames(), 1);
        assert_eq!(jb.raw_slot(JitterBuffer::slot_index(2))[0], 0xCC);

        // Tick 3: seq 2 is now decoded normally and immediately volatile-zeroized!
        assert_eq!(
            jb.pop_frame_with(|pkt, is_fec| {
                assert!(!is_fec);
                assert_eq!(pkt.expect("seq 2")[0], 0xCC);
                Ok(480)
            }),
            Ok(PopOutcome::Decoded(480))
        );
        assert!(
            jb.raw_slot(JitterBuffer::slot_index(2))
                .iter()
                .all(|&b| b == 0)
        );
        assert_eq!(jb.buffered_frames(), 0);

        // Tick 4: both seq 3 and seq 4 are missing -> PLC fallback (`None`).
        assert_eq!(
            jb.pop_frame_with(|pkt, is_fec| {
                assert!(!is_fec);
                assert!(pkt.is_none());
                Ok(480)
            }),
            Ok(PopOutcome::Plc(480))
        );
        assert_eq!(jb.next_playout_seq(), 4);
    }

    #[test]
    fn consumed_evicted_and_reset_slots_are_volatile_zeroized() {
        let mut arena = ArenaPool::new().expect("ArenaPool::new failed");
        let mut jb = JitterBuffer::new(&mut arena, 10).expect("JitterBuffer::new failed");

        // Fill all 16 slots (0..16).
        for seq in 0..16_u32 {
            assert_eq!(jb.push_packet(seq, seq * 480, 0, &[0x7E; 120]), Ok(true));
        }
        assert_eq!(jb.buffered_frames(), JITTER_SLOTS);

        // Pushing seq 16 while full evicts seq 0 and overwrites slot 0 with 0x9D.
        assert_eq!(jb.push_packet(16, 16 * 480, 0, &[0x9D; 64]), Ok(true));
        assert_eq!(jb.evicted_packets(), 1);
        assert_eq!(jb.next_playout_seq(), 1);
        // Tail bytes [64..120] from old seq 0 must have been volatile-zeroized on eviction.
        assert!(jb.raw_slot(0)[64..].iter().all(|&b| b == 0));

        // Consume seq 1 and verify full slot 1 volatile zeroization.
        assert_eq!(
            jb.pop_frame_with(|pkt, _| {
                assert_eq!(pkt.expect("seq 1").len(), 120);
                Ok(480)
            }),
            Ok(PopOutcome::Decoded(480))
        );
        assert!(jb.raw_slot(1).iter().all(|&b| b == 0));

        // Reset must volatile-zeroize every remaining occupied slot.
        jb.reset();
        assert_eq!(jb.buffered_frames(), 0);
        assert!(!jb.is_primed());
        for idx in 0..JITTER_SLOTS {
            assert!(jb.raw_slot(idx).iter().all(|&b| b == 0));
        }
    }
}
