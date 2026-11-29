use zeroize::Zeroize;

use crate::CodecError;

const EC_SYM_BITS: u32 = 8;
const EC_CODE_BITS: u32 = 32;
const EC_SYM_MAX: u32 = (1 << EC_SYM_BITS) - 1;
const EC_CODE_TOP: u32 = 1 << (EC_CODE_BITS - 1); // 0x8000_0000
const EC_CODE_BOT: u32 = EC_CODE_TOP >> EC_SYM_BITS; // 0x0080_0000
const EC_CODE_SHIFT: u32 = EC_CODE_BITS - EC_SYM_BITS - 1; // 23
const EC_CODE_EXTRA: u32 = (EC_CODE_BITS - 2) % EC_SYM_BITS + 1; // 7
const EC_UINT_BITS: u32 = 8;

/// Bit-length (`floor(log2(v)) + 1`, or `0` when `v == 0`).
#[inline]
pub const fn ilog_u32(v: u32) -> u32 {
    32 - v.leading_zeros()
}

/// RFC 6716 Section 4.1 entropy range encoder operating directly on a caller-provided
/// `&mut [u8]` buffer with zero heap allocations.
pub struct RangeEncoder<'a> {
    buf: &'a mut [u8],
    offs: usize,
    end_offs: usize,
    end_window: u32,
    nend_bits: u32,
    nbits_total: i32,
    val: u32,
    rng: u32,
    rem: i32,
    ext: u32,
    error: bool,
}

impl<'a> RangeEncoder<'a> {
    /// Creates a new `RangeEncoder` targeting `buf`.
    #[inline]
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            offs: 0,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            nbits_total: (EC_CODE_BITS + 1) as i32,
            val: 0,
            rng: EC_CODE_TOP,
            rem: -1,
            ext: 0,
            error: false,
        }
    }

    /// Returns the total buffer capacity in bytes.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` if the encoder overflowed the output slice.
    #[inline]
    pub const fn has_error(&self) -> bool {
        self.error
    }

    /// Returns the exact number of bits consumed so far (range-coded + raw tail bits).
    #[inline]
    pub fn tell_bits(&self) -> u32 {
        (self.nbits_total - ilog_u32(self.rng) as i32).max(0) as u32
    }

    #[inline]
    fn write_front_byte(&mut self, b: u8) -> bool {
        if self.offs + self.end_offs >= self.buf.len() {
            self.error = true;
            return false;
        }
        self.buf[self.offs] = b;
        self.offs += 1;
        true
    }

    #[inline]
    fn write_back_byte(&mut self, b: u8) -> bool {
        if self.offs + self.end_offs >= self.buf.len() {
            self.error = true;
            return false;
        }
        self.end_offs += 1;
        let idx = self.buf.len() - self.end_offs;
        self.buf[idx] = b;
        true
    }

    fn carry_out(&mut self, c: i32) {
        if c != EC_SYM_MAX as i32 {
            let carry = c >> EC_SYM_BITS;
            if self.rem >= 0 && !self.write_front_byte((self.rem + carry) as u8) {
                return;
            }
            if self.ext > 0 {
                let sym = if carry != 0 { 0_u8 } else { 0xFF_u8 };
                while self.ext > 0 {
                    if !self.write_front_byte(sym) {
                        return;
                    }
                    self.ext -= 1;
                }
            }
            self.rem = c & (EC_SYM_MAX as i32);
        } else {
            self.ext += 1;
        }
    }

    #[inline]
    fn normalize(&mut self) {
        if self.rng == 0 {
            self.error = true;
            return;
        }
        while self.rng <= EC_CODE_BOT {
            self.carry_out((self.val >> EC_CODE_SHIFT) as i32);
            self.val = (self.val << EC_SYM_BITS) & (EC_CODE_TOP - 1);
            self.rng <<= EC_SYM_BITS;
            self.nbits_total += EC_SYM_BITS as i32;
            if self.rng == 0 {
                self.error = true;
                return;
            }
        }
    }

    /// Encodes a symbol in `[fl, fh)` out of total frequency `ft` (`0 <= fl < fh <= ft`).
    #[inline]
    pub fn encode(&mut self, fl: u32, fh: u32, ft: u32) {
        if self.error || ft == 0 || fl >= fh || fh > ft {
            self.error = true;
            return;
        }
        let r = self.rng / ft;
        if r == 0 {
            self.error = true;
            return;
        }
        if fl > 0 {
            self.val = self.val.wrapping_add(self.rng.wrapping_sub(r * (ft - fl)));
            self.rng = r * (fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(r * (ft - fh));
        }
        self.normalize();
    }

    /// Encodes a symbol using a power-of-two total `1 << bits` (`1 <= bits <= 16`).
    #[inline]
    pub fn encode_bin(&mut self, fl: u32, fh: u32, bits: u32) {
        if self.error || bits == 0 || bits > 16 {
            self.error = true;
            return;
        }
        let ft = 1_u32 << bits;
        if fl >= fh || fh > ft {
            self.error = true;
            return;
        }
        let r = self.rng >> bits;
        if r == 0 {
            self.error = true;
            return;
        }
        if fl > 0 {
            self.val = self.val.wrapping_add(self.rng.wrapping_sub(r * (ft - fl)));
            self.rng = r * (fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(r * (ft - fh));
        }
        self.normalize();
    }

    /// Encodes a symbol index `s` from a cumulative distribution `cdf` where `cdf[0] == 0`
    /// and `cdf[cdf.len() - 1] == ft`.
    #[inline]
    pub fn encode_symbol(&mut self, s: usize, cdf: &[u32]) {
        if s + 1 >= cdf.len() {
            self.error = true;
            return;
        }
        let ft = cdf[cdf.len() - 1];
        self.encode(cdf[s], cdf[s + 1], ft);
    }

    /// Encodes a boolean flag (`0` with probability `1 - 2^-logp`, `1` with probability `2^-logp`).
    #[inline]
    pub fn encode_bit_logp(&mut self, val: i32, logp: u32) {
        if self.error || logp == 0 || logp >= 24 {
            self.error = true;
            return;
        }
        let mut r = self.rng;
        let l = self.val;
        let s = r >> logp;
        if s == 0 || r <= s {
            self.error = true;
            return;
        }
        r -= s;
        if val != 0 {
            self.val = l.wrapping_add(r);
            self.rng = s;
        } else {
            self.rng = r;
        }
        self.normalize();
    }

    /// Encodes `bits` raw bits (`0 <= bits <= 32`) at the tail of the packet per RFC 6716 4.1.4.
    pub fn encode_bits(&mut self, fl: u32, bits: u32) {
        if self.error || bits > 32 {
            self.error = true;
            return;
        }
        if bits == 0 {
            return;
        }
        if bits > 25 {
            self.encode_bits(fl & 0xFFFF, 16);
            self.encode_bits(fl >> 16, bits - 16);
            return;
        }
        let mut window = self.end_window;
        let mut used = self.nend_bits;
        let masked = fl & ((1_u32 << bits) - 1);
        if used + bits > EC_CODE_BITS {
            while used >= EC_SYM_BITS {
                if !self.write_back_byte((window & EC_SYM_MAX) as u8) {
                    return;
                }
                window >>= EC_SYM_BITS;
                used -= EC_SYM_BITS;
            }
        }
        window |= masked << used;
        used += bits;
        while used >= EC_SYM_BITS {
            if !self.write_back_byte((window & EC_SYM_MAX) as u8) {
                return;
            }
            window >>= EC_SYM_BITS;
            used -= EC_SYM_BITS;
        }
        self.end_window = window;
        self.nend_bits = used;
        self.nbits_total += bits as i32;
    }

    /// Encodes a uniformly distributed unsigned integer `fl` in `[0, ft)` per RFC 6716 4.1.5.
    pub fn encode_uint(&mut self, fl: u32, ft: u32) {
        if ft <= 1 {
            return;
        }
        if fl >= ft {
            self.error = true;
            return;
        }
        let ftm1 = ft - 1;
        let ftb = ilog_u32(ftm1);
        if ftb > EC_UINT_BITS {
            let extra = ftb - EC_UINT_BITS;
            let top = (ftm1 >> extra) + 1;
            let fl_top = fl >> extra;
            self.encode(fl_top, fl_top + 1, top);
            self.encode_bits(fl & ((1_u32 << extra) - 1), extra);
        } else {
            self.encode(fl, fl + 1, ft);
        }
    }

    /// Encodes a signed integer using a discrete Laplace model (`fs` = prob of 0 in `1..=32766`,
    /// `decay` in `0..16384`).
    pub fn encode_laplace(&mut self, val: i32, fs: u32, decay: u32) {
        let fs0 = fs.clamp(1, 32766);
        let decay = decay.min(16383);
        if val == 0 {
            self.encode_bin(0, fs0, 15);
            return;
        }
        let mut fl = fs0;
        let mut fs_cur = (((32768 - fs0) * (16384 - decay)) >> 15).max(1);
        let mut v = val.unsigned_abs();
        let sign = if val < 0 { 1_u32 } else { 0_u32 };

        while v > 1 && fl + 2 * fs_cur < 32768 {
            fl += 2 * fs_cur;
            fs_cur = ((fs_cur * decay) >> 14).max(1);
            v -= 1;
        }

        if fl + 2 * fs_cur < 32768 {
            let start = fl + sign * fs_cur;
            self.encode_bin(start, start + fs_cur, 15);
        } else {
            // Escape bin [fl, 32768) + sign + remaining magnitude.
            self.encode_bin(fl, 32768, 15);
            self.encode_bin(sign, sign + 1, 1);
            let rem = (v - 1).min(255);
            self.encode_uint(rem, 256);
        }
    }

    fn flush_terminal(&mut self) -> Result<(), CodecError> {
        if self.error {
            return Err(CodecError::BufferTooSmall);
        }

        // RFC 6716 Section 4.1.4 termination
        let mut l = EC_CODE_BITS as i32 - ilog_u32(self.rng) as i32;
        let mut msk = (EC_CODE_TOP - 1) >> l.max(0);
        let mut end = self.val.wrapping_add(msk) & !msk;
        if (end | msk) >= self.val.wrapping_add(self.rng) {
            l += 1;
            msk >>= 1;
            end = self.val.wrapping_add(msk) & !msk;
        }
        while l > 0 {
            self.carry_out((end >> EC_CODE_SHIFT) as i32);
            end = (end << EC_SYM_BITS) & (EC_CODE_TOP - 1);
            l -= EC_SYM_BITS as i32;
        }
        if self.rem >= 0 || self.ext > 0 {
            self.carry_out(0);
        }

        // Flush any remaining partial byte in end_window.
        if self.nend_bits > 0 {
            if !self.write_back_byte((self.end_window & EC_SYM_MAX) as u8) {
                return Err(CodecError::BufferTooSmall);
            }
            self.end_window = 0;
            self.nend_bits = 0;
        }

        if self.error || self.offs + self.end_offs > self.buf.len() {
            return Err(CodecError::BufferTooSmall);
        }
        Ok(())
    }

    /// Finalizes the range stream per RFC 6716 Section 4.1.4, flushing all pending carries
    /// and tail raw bits, and returns the exact compacted byte length written to `buf`.
    pub fn finish(mut self) -> Result<usize, CodecError> {
        self.flush_terminal()?;

        let len = self.buf.len();
        if self.end_offs > 0 && self.offs + self.end_offs < len {
            let tail_start = len - self.end_offs;
            self.buf.copy_within(tail_start..len, self.offs);
            self.buf[self.offs + self.end_offs..len].zeroize();
        }

        let total = self.offs + self.end_offs;
        Ok(total)
    }

    /// Finalizes the range stream across the entire `buf` capacity without compacting
    /// the unused middle gap, returning `buf.len()` (exact fixed-budget CBR framing).
    pub fn finish_exact(mut self) -> Result<usize, CodecError> {
        self.flush_terminal()?;
        let len = self.buf.len();
        if self.offs + self.end_offs < len {
            self.buf[self.offs..len - self.end_offs].zeroize();
        }
        Ok(len)
    }
}

impl Zeroize for RangeEncoder<'_> {
    #[inline]
    fn zeroize(&mut self) {
        self.offs = 0;
        self.end_offs = 0;
        self.end_window.zeroize();
        self.nend_bits.zeroize();
        self.nbits_total.zeroize();
        self.val.zeroize();
        self.rng.zeroize();
        self.rem.zeroize();
        self.ext.zeroize();
        self.error = false;
    }
}

impl Drop for RangeEncoder<'_> {
    #[inline]
    fn drop(&mut self) {
        self.zeroize();
    }
}

/// RFC 6716 Section 4.1 entropy range decoder operating directly on a `&[u8]` slice
/// with zero heap allocations.
pub struct RangeDecoder<'a> {
    buf: &'a [u8],
    offs: usize,
    end_offs: usize,
    end_window: u32,
    nend_bits: u32,
    nbits_total: i32,
    dif: u32,
    rng: u32,
    rem: u32,
    error: bool,
}

impl<'a> RangeDecoder<'a> {
    /// Initializes a `RangeDecoder` over `buf`.
    pub fn new(buf: &'a [u8]) -> Self {
        let mut dec = Self {
            buf,
            offs: 0,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            nbits_total: (EC_CODE_BITS + 1) as i32
                - (((EC_CODE_BITS - EC_CODE_EXTRA) / EC_SYM_BITS) * EC_SYM_BITS) as i32,
            dif: 0,
            rng: 1 << EC_CODE_EXTRA,
            rem: 0,
            error: false,
        };
        dec.rem = dec.read_front_byte() as u32;
        dec.dif = dec.rng - 1 - (dec.rem >> (EC_SYM_BITS - EC_CODE_EXTRA));
        dec.normalize();
        dec
    }

    /// Returns `true` if a bounds error occurred while reading raw tail bits.
    #[inline]
    pub const fn has_error(&self) -> bool {
        self.error
    }

    /// Returns the exact number of bits read so far.
    #[inline]
    pub fn tell_bits(&self) -> u32 {
        (self.nbits_total - ilog_u32(self.rng) as i32).max(0) as u32
    }

    #[inline]
    fn read_front_byte(&mut self) -> u8 {
        if self.offs < self.buf.len() {
            let b = self.buf[self.offs];
            self.offs += 1;
            b
        } else {
            0
        }
    }

    #[inline]
    fn read_back_byte(&mut self) -> u8 {
        if self.end_offs < self.buf.len() {
            self.end_offs += 1;
            self.buf[self.buf.len() - self.end_offs]
        } else {
            self.error = true;
            0
        }
    }

    #[inline]
    fn normalize(&mut self) {
        if self.rng == 0 {
            self.error = true;
            return;
        }
        while self.rng <= EC_CODE_BOT {
            self.nbits_total += EC_SYM_BITS as i32;
            self.rng <<= EC_SYM_BITS;
            let sym_prev = self.rem;
            self.rem = self.read_front_byte() as u32;
            let sym = ((sym_prev << EC_SYM_BITS) | self.rem) >> (EC_SYM_BITS - EC_CODE_EXTRA);
            self.dif = (self.dif << EC_SYM_BITS) + (EC_SYM_MAX - (sym & EC_SYM_MAX));
            if self.rng == 0 {
                self.error = true;
                return;
            }
        }
    }

    /// Decodes a cumulative frequency `fs` in `[0, ft)` without updating state yet.
    #[inline]
    pub fn decode(&self, ft: u32) -> u32 {
        if ft == 0 {
            return 0;
        }
        let r = self.rng / ft;
        if r == 0 {
            return 0;
        }
        let step = (self.dif / r).saturating_add(1);
        ft - step.min(ft)
    }

    /// Updates decoder range after resolving the symbol interval `[fl, fh)` out of `ft`.
    #[inline]
    pub fn update(&mut self, fl: u32, fh: u32, ft: u32) {
        if ft == 0 || fl >= fh || fh > ft {
            self.error = true;
            return;
        }
        let r = self.rng / ft;
        if r == 0 {
            self.error = true;
            return;
        }
        let s = r * (ft - fh);
        self.dif = self.dif.saturating_sub(s);
        if fl > 0 {
            self.rng = r * (fh - fl);
        } else {
            self.rng = self.rng.saturating_sub(s);
        }
        self.normalize();
    }

    /// Decodes a power-of-two `ft = 1 << bits` cumulative frequency (`1 <= bits <= 16`).
    #[inline]
    pub fn decode_bin(&mut self, bits: u32) -> u32 {
        if bits == 0 || bits > 16 {
            self.error = true;
            return 0;
        }
        let ft = 1_u32 << bits;
        let r = self.rng >> bits;
        if r == 0 {
            self.error = true;
            return 0;
        }
        let step = (self.dif / r).saturating_add(1);
        ft - step.min(ft)
    }

    /// Updates decoder state for a power-of-two `ft = 1 << bits` symbol `[fl, fh)`.
    #[inline]
    pub fn update_bin(&mut self, fl: u32, fh: u32, bits: u32) {
        if bits == 0 || bits > 16 {
            self.error = true;
            return;
        }
        let ft = 1_u32 << bits;
        if fl >= fh || fh > ft {
            self.error = true;
            return;
        }
        let r = self.rng >> bits;
        if r == 0 {
            self.error = true;
            return;
        }
        let s = r * (ft - fh);
        self.dif = self.dif.saturating_sub(s);
        if fl > 0 {
            self.rng = r * (fh - fl);
        } else {
            self.rng = self.rng.saturating_sub(s);
        }
        self.normalize();
    }

    /// Decodes a symbol index from cumulative frequency table `cdf` (`cdf[0] == 0`, `cdf.last() == ft`).
    pub fn decode_symbol(&mut self, cdf: &[u32]) -> usize {
        if cdf.len() < 2 {
            self.error = true;
            return 0;
        }
        let ft = cdf[cdf.len() - 1];
        let fs = self.decode(ft);
        let mut s = 0usize;
        while s + 1 < cdf.len() - 1 && cdf[s + 1] <= fs {
            s += 1;
        }
        self.update(cdf[s], cdf[s + 1], ft);
        s
    }

    /// Decodes a boolean flag coded with `encode_bit_logp`.
    #[inline]
    pub fn decode_bit_logp(&mut self, logp: u32) -> i32 {
        if logp == 0 || logp >= 24 {
            self.error = true;
            return 0;
        }
        let mut r = self.rng;
        let d = self.dif;
        let s = r >> logp;
        if s == 0 || r <= s {
            self.error = true;
            return 0;
        }
        r -= s;
        let val = if d < s { 1 } else { 0 };
        if val != 0 {
            self.rng = s;
        } else {
            self.dif = d - s;
            self.rng = r;
        }
        self.normalize();
        val
    }

    /// Reads `bits` raw bits (`0 <= bits <= 32`) from the tail of the packet.
    pub fn decode_bits(&mut self, bits: u32) -> u32 {
        if bits > 32 {
            self.error = true;
            return 0;
        }
        if bits == 0 {
            return 0;
        }
        if bits > 25 {
            let lo = self.decode_bits(16);
            let hi = self.decode_bits(bits - 16);
            return lo | (hi << 16);
        }
        let mut window = self.end_window;
        let mut available = self.nend_bits;
        while available < bits {
            let b = self.read_back_byte() as u32;
            window |= b << available;
            available += EC_SYM_BITS;
        }
        let ret = window & ((1_u32 << bits) - 1);
        window >>= bits;
        available -= bits;
        self.end_window = window;
        self.nend_bits = available;
        self.nbits_total += bits as i32;
        ret
    }

    /// Decodes a uniformly distributed unsigned integer in `[0, ft)`.
    pub fn decode_uint(&mut self, ft: u32) -> u32 {
        if ft <= 1 {
            return 0;
        }
        let ftm1 = ft - 1;
        let ftb = ilog_u32(ftm1);
        if ftb > EC_UINT_BITS {
            let extra = ftb - EC_UINT_BITS;
            let top = (ftm1 >> extra) + 1;
            let fl_top = self.decode(top);
            self.update(fl_top, fl_top + 1, top);
            let lo = self.decode_bits(extra);
            let val = (fl_top << extra) | lo;
            val.min(ftm1)
        } else {
            let fl = self.decode(ft);
            self.update(fl, fl + 1, ft);
            fl
        }
    }

    /// Decodes a discrete Laplace-encoded signed integer matching [`RangeEncoder::encode_laplace`].
    pub fn decode_laplace(&mut self, fs: u32, decay: u32) -> i32 {
        let fs0 = fs.clamp(1, 32766);
        let decay = decay.min(16383);
        let fm = self.decode_bin(15);
        if fm < fs0 {
            self.update_bin(0, fs0, 15);
            return 0;
        }
        let mut fl = fs0;
        let mut fs_cur = (((32768 - fs0) * (16384 - decay)) >> 15).max(1);
        let mut k = 1_i32;

        while fl + 2 * fs_cur < 32768 {
            if fm < fl + fs_cur {
                self.update_bin(fl, fl + fs_cur, 15);
                return k;
            }
            if fm < fl + 2 * fs_cur {
                self.update_bin(fl + fs_cur, fl + 2 * fs_cur, 15);
                return -k;
            }
            fl += 2 * fs_cur;
            fs_cur = ((fs_cur * decay) >> 14).max(1);
            k += 1;
        }

        // Escape bin [fl, 32768)
        self.update_bin(fl, 32768, 15);
        let sign_fm = self.decode_bin(1);
        self.update_bin(sign_fm, sign_fm + 1, 1);
        let rem = self.decode_uint(256) as i32;
        let mag = k + rem;
        if sign_fm != 0 {
            -mag
        } else {
            mag
        }
    }
}

impl Zeroize for RangeDecoder<'_> {
    #[inline]
    fn zeroize(&mut self) {
        self.offs = 0;
        self.end_offs = 0;
        self.end_window.zeroize();
        self.nend_bits.zeroize();
        self.nbits_total.zeroize();
        self.dif.zeroize();
        self.rng.zeroize();
        self.rem.zeroize();
        self.error = false;
    }
}

impl Drop for RangeDecoder<'_> {
    #[inline]
    fn drop(&mut self) {
        self.zeroize();
    }
}