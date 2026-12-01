use crate::{CodecError, CodecMode};

/// RFC 6716 Table 2 Fullband TOC byte representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TocByte {
    /// 5-bit configuration number (`0..=31`).
    /// - `14`: Hybrid FB 10 ms
    /// - `15`: Hybrid FB 20 ms
    /// - `29`: CELT FB 5 ms (accepted gracefully on decode)
    /// - `30`: CELT FB 10 ms
    /// - `31`: CELT FB 20 ms
    pub config: u8,
    /// Stereo flag (`true` = 2 channels, `false` = mono).
    pub stereo: bool,
    /// Frame count code (`0` = 1 frame, `3` = arbitrary count / padded).
    pub code: u8,
}

impl TocByte {
    /// Constructs a `TocByte` for the given codec mode, frame duration (`10 | 20`),
    /// stereo flag, and frame-count code (`0..=3`).
    pub fn for_config(
        mode: CodecMode,
        frame_ms: u8,
        stereo: bool,
        code: u8,
    ) -> Result<Self, CodecError> {
        if code > 3 {
            return Err(CodecError::InvalidConfig);
        }
        let config = match (mode, frame_ms) {
            (CodecMode::CeltOnly, 10) => 30,
            (CodecMode::CeltOnly, 20) => 31,
            (CodecMode::Hybrid, 10) => 14,
            (CodecMode::Hybrid, 20) => 15,
            _ => return Err(CodecError::InvalidConfig),
        };
        Ok(Self {
            config,
            stereo,
            code,
        })
    }

    /// Serializes this `TocByte` into the RFC 6716 wire byte `(config << 3) | (s << 2) | c`.
    #[inline]
    pub const fn to_byte(self) -> u8 {
        ((self.config & 0x1F) << 3) | ((self.stereo as u8) << 2) | (self.code & 0x03)
    }

    /// Parses an RFC 6716 wire TOC byte.
    #[inline]
    pub const fn from_byte(byte: u8) -> Self {
        Self {
            config: byte >> 3,
            stereo: ((byte >> 2) & 0x01) != 0,
            code: byte & 0x03,
        }
    }

    /// Returns the frame duration in milliseconds (`10` or `20`), accepting config `29`
    /// gracefully as 10 ms FB CELT when encountered.
    #[inline]
    pub const fn frame_ms(self) -> Result<u8, CodecError> {
        match self.config {
            14 | 29 | 30 => Ok(10),
            15 | 31 => Ok(20),
            _ => Err(CodecError::UnsupportedFeature),
        }
    }

    /// Returns `true` if this TOC header indicates Hybrid FB mode (`14` or `15`).
    #[inline]
    pub const fn is_hybrid(self) -> bool {
        matches!(self.config, 14 | 15)
    }

    /// Returns `true` if this TOC header indicates CELT-only FB mode (`29`, `30`, or `31`).
    #[inline]
    pub const fn is_celt(self) -> bool {
        matches!(self.config, 29..=31)
    }
}

/// RFC 6716 Section 3.2.1 & 3.2.5 compliant constant-size packet framer and padder.
///
/// When `fixed_packet_bytes > 0`, every emitted packet is padded with RFC 6716
/// `c = 3` (`p = 1`) zero-padding so its wire length equals `fixed_packet_bytes`
/// identically on both active speech and pure silence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstantSizePadder {
    fixed_packet_bytes: usize,
}

impl ConstantSizePadder {
    /// Creates a `ConstantSizePadder`.
    /// - `fixed_packet_bytes == 0`: unpadded CBR (`c = 0`).
    /// - `fixed_packet_bytes >= 4`: exact fixed-size padded packets.
    pub fn new(fixed_packet_bytes: usize) -> Result<Self, CodecError> {
        if fixed_packet_bytes != 0 && fixed_packet_bytes < 4 {
            return Err(CodecError::InvalidConfig);
        }
        Ok(Self { fixed_packet_bytes })
    }

    /// Returns the configured fixed packet byte size (`0` if unpadded CBR).
    #[inline]
    pub const fn fixed_packet_bytes(&self) -> usize {
        self.fixed_packet_bytes
    }

    /// Returns the maximum compressed payload byte budget available before framing/padding.
    #[inline]
    pub fn max_payload_bytes(&self, target_cbr_bytes: usize) -> usize {
        if self.fixed_packet_bytes == 0 {
            target_cbr_bytes.max(4)
        } else {
            let max_padded = self.fixed_packet_bytes.saturating_sub(3);
            target_cbr_bytes.min(max_padded).max(1)
        }
    }

    /// Frames `payload` with `toc_base` and applies RFC 6716 Section 3.2.1 padding
    /// into `out_packet`, returning total wire packet length (`== fixed_packet_bytes` when `> 0`).
    ///
    /// Executes with zero heap allocations.
    pub fn frame_and_pad(
        &self,
        toc_base: TocByte,
        payload: &[u8],
        out_packet: &mut [u8],
    ) -> Result<usize, CodecError> {
        if self.fixed_packet_bytes == 0 {
            let total = 1 + payload.len();
            if out_packet.len() < total {
                return Err(CodecError::BufferTooSmall);
            }
            out_packet[0] = TocByte {
                code: 0,
                ..toc_base
            }
            .to_byte();
            out_packet[1..total].copy_from_slice(payload);
            return Ok(total);
        }

        let target = self.fixed_packet_bytes;
        if out_packet.len() < target {
            return Err(CodecError::BufferTooSmall);
        }

        if 1 + payload.len() == target {
            out_packet[0] = TocByte {
                code: 0,
                ..toc_base
            }
            .to_byte();
            out_packet[1..target].copy_from_slice(payload);
            return Ok(target);
        }

        if 2 + payload.len() == target {
            // Exact 2-byte c = 3 header (v = 0, p = 0, M = 1) with 0 padding bytes.
            out_packet[0] = TocByte {
                code: 3,
                ..toc_base
            }
            .to_byte();
            out_packet[1] = 0x01;
            out_packet[2..target].copy_from_slice(payload);
            return Ok(target);
        }

        if payload.len() + 3 > target {
            return Err(CodecError::BufferTooSmall);
        }

        // RFC 6716 Section 3.2.1 & 3.2.5: c = 3, count byte = 0x41 (v=0, p=1, M=1)
        let available = target - 2 - payload.len(); // >= 1
        let rem_total = available - 1;
        let count_255 = rem_total / 255;
        let rem = rem_total % 255;
        let header_pad_bytes = count_255 + 1;
        let trailing_zeros = count_255 * 254 + rem;

        if 2 + header_pad_bytes + payload.len() + trailing_zeros != target {
            return Err(CodecError::InvalidConfig);
        }

        out_packet[0] = TocByte {
            code: 3,
            ..toc_base
        }
        .to_byte();
        out_packet[1] = 0x41; // v=0 (CBR), p=1 (padding flag bit 6), M=1 (1 frame)

        let mut idx = 2;
        for _ in 0..count_255 {
            out_packet[idx] = 255;
            idx += 1;
        }
        out_packet[idx] = rem as u8;
        idx += 1;

        out_packet[idx..idx + payload.len()].copy_from_slice(payload);
        idx += payload.len();

        out_packet[idx..target].fill(0x00);
        Ok(target)
    }

    /// Validates and strips RFC 6716 framing and padding, returning `(TocByte, payload_slice)`.
    pub fn unframe_and_depad(packet: &[u8]) -> Result<(TocByte, &[u8]), CodecError> {
        if packet.is_empty() {
            return Err(CodecError::CorruptPacket);
        }

        let toc = TocByte::from_byte(packet[0]);
        let _ = toc.frame_ms()?;

        match toc.code {
            0 => Ok((toc, &packet[1..])),
            3 => {
                if packet.len() < 2 {
                    return Err(CodecError::CorruptPacket);
                }
                let count_byte = packet[1];
                let v = (count_byte & 0x80) != 0;
                let p = (count_byte & 0x40) != 0;
                let m = count_byte & 0x3F;
                if v || m != 1 {
                    return Err(CodecError::CorruptPacket);
                }

                let mut idx = 2usize;
                let mut pad_bytes = 0usize;
                if p {
                    loop {
                        if idx >= packet.len() {
                            return Err(CodecError::CorruptPacket);
                        }
                        let b = packet[idx];
                        idx += 1;
                        if b == 255 {
                            pad_bytes = pad_bytes
                                .checked_add(254)
                                .ok_or(CodecError::CorruptPacket)?;
                        } else {
                            pad_bytes = pad_bytes
                                .checked_add(b as usize)
                                .ok_or(CodecError::CorruptPacket)?;
                            break;
                        }
                    }
                }

                if idx
                    .checked_add(pad_bytes)
                    .is_none_or(|end| end > packet.len())
                {
                    return Err(CodecError::CorruptPacket);
                }

                let payload_end = packet.len() - pad_bytes;
                Ok((toc, &packet[idx..payload_end]))
            }
            _ => Err(CodecError::UnsupportedFeature),
        }
    }
}
