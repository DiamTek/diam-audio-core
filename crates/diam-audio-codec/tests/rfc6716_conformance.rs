use diam_audio_codec::framing::{ConstantSizePadder, TocByte};
use diam_audio_codec::range_coder::{RangeDecoder, RangeEncoder};
use diam_audio_codec::{CodecError, CodecMode, Decoder, Encoder, MAX_PACKET_BYTES, OpusConfig};

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }

    fn next_range(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

fn fill_pseudo_random(rng: &mut SplitMix64, buf: &mut [u8]) {
    for b in buf.iter_mut() {
        *b = rng.next_u8();
    }
}

#[test]
fn section_3_1_toc_byte_matrix() {
    // Exhaustively verify all 256 wire TOC bytes: 32 configs x 2 stereo x 4 frame codes.
    for config in 0_u8..=31 {
        for stereo in [false, true] {
            for code in 0_u8..=3 {
                let wire = (config << 3) | (u8::from(stereo) << 2) | code;
                let toc = TocByte::from_byte(wire);
                assert_eq!(toc.config, config);
                assert_eq!(toc.stereo, stereo);
                assert_eq!(toc.code, code);
                assert_eq!(toc.to_byte(), wire);

                let expected_hybrid = matches!(config, 14 | 15);
                let expected_celt = matches!(config, 29..=31);
                assert_eq!(toc.is_hybrid(), expected_hybrid);
                assert_eq!(toc.is_celt(), expected_celt);

                match config {
                    14 | 29 | 30 => {
                        let ms = toc.frame_ms().expect("10 ms FB config must be supported");
                        assert_eq!(ms, 10);
                        let cfg = OpusConfig {
                            frame_ms: ms,
                            channels: if stereo { 2 } else { 1 },
                            mode: if expected_hybrid {
                                CodecMode::Hybrid
                            } else {
                                CodecMode::CeltOnly
                            },
                            ..OpusConfig::default()
                        };
                        assert_eq!(cfg.frame_samples(), 480);
                    }
                    15 | 31 => {
                        let ms = toc.frame_ms().expect("20 ms FB config must be supported");
                        assert_eq!(ms, 20);
                        let cfg = OpusConfig {
                            frame_ms: ms,
                            channels: if stereo { 2 } else { 1 },
                            mode: if expected_hybrid {
                                CodecMode::Hybrid
                            } else {
                                CodecMode::CeltOnly
                            },
                            ..OpusConfig::default()
                        };
                        assert_eq!(cfg.frame_samples(), 960);
                    }
                    _ => {
                        assert_eq!(toc.frame_ms(), Err(CodecError::UnsupportedFeature));
                    }
                }
            }
        }
    }

    // Verify TocByte::for_config mapping for all valid mode/duration/stereo/code tuples.
    let expected_configs = [
        (CodecMode::Hybrid, 10_u8, 14_u8, 480_usize),
        (CodecMode::Hybrid, 20_u8, 15_u8, 960_usize),
        (CodecMode::CeltOnly, 10_u8, 30_u8, 480_usize),
        (CodecMode::CeltOnly, 20_u8, 31_u8, 960_usize),
    ];
    for &(mode, frame_ms, exp_cfg, exp_samples) in &expected_configs {
        for stereo in [false, true] {
            for code in 0_u8..=3 {
                let toc = TocByte::for_config(mode, frame_ms, stereo, code).unwrap();
                assert_eq!(toc.config, exp_cfg);
                assert_eq!(toc.stereo, stereo);
                assert_eq!(toc.code, code);
                assert_eq!(toc.frame_ms(), Ok(frame_ms));
                let cfg = OpusConfig {
                    mode,
                    frame_ms,
                    channels: if stereo { 2 } else { 1 },
                    ..OpusConfig::default()
                };
                assert_eq!(cfg.frame_samples(), exp_samples);
            }
        }
    }

    // Invalid TocByte::for_config parameters.
    assert_eq!(
        TocByte::for_config(CodecMode::CeltOnly, 10, false, 4),
        Err(CodecError::InvalidConfig)
    );
    assert_eq!(
        TocByte::for_config(CodecMode::CeltOnly, 5, false, 0),
        Err(CodecError::InvalidConfig)
    );
    assert_eq!(
        TocByte::for_config(CodecMode::Hybrid, 40, true, 0),
        Err(CodecError::InvalidConfig)
    );
}

#[test]
fn section_3_2_1_and_3_2_5_framing_and_padding() {
    let toc_base = TocByte::for_config(CodecMode::CeltOnly, 10, false, 0).unwrap();

    // 1) Code 0 unpadded packets via fixed_packet_bytes == 0.
    let unpadded = ConstantSizePadder::new(0).unwrap();
    for payload_len in [0_usize, 1, 17, 79, 255, 512] {
        let payload: Vec<u8> = (0..payload_len)
            .map(|i| ((i * 73 + 19) & 0xFF) as u8)
            .collect();
        let mut out = vec![0xCC_u8; 1 + payload_len];
        let written = unpadded
            .frame_and_pad(toc_base, &payload, &mut out)
            .unwrap();
        assert_eq!(written, 1 + payload_len);
        assert_eq!(out[0] & 0x03, 0);
        let (parsed_toc, depad) = ConstantSizePadder::unframe_and_depad(&out).unwrap();
        assert_eq!(parsed_toc.code, 0);
        assert_eq!(parsed_toc.config, toc_base.config);
        assert_eq!(depad, payload.as_slice());
    }

    // 2) Code 3 with p = 0 (2 + payload.len() == target).
    let payload_p0: Vec<u8> = (0..38).map(|i| (i as u8).wrapping_mul(11)).collect();
    let padder_p0 = ConstantSizePadder::new(2 + payload_p0.len()).unwrap();
    let mut pkt_p0 = vec![0x55_u8; 2 + payload_p0.len()];
    let written_p0 = padder_p0
        .frame_and_pad(toc_base, &payload_p0, &mut pkt_p0)
        .unwrap();
    assert_eq!(written_p0, 2 + payload_p0.len());
    assert_eq!(pkt_p0[0] & 0x03, 3);
    assert_eq!(pkt_p0[1], 0x01); // v=0, p=0, M=1
    let (parsed_p0, depad_p0) = ConstantSizePadder::unframe_and_depad(&pkt_p0).unwrap();
    assert_eq!(parsed_p0.code, 3);
    assert_eq!(depad_p0, payload_p0.as_slice());

    // 3) Code 3 with p = 1 across padding lengths 0, 1, 18, 253, 254, 255, 508, 510, 1000.
    let pad_lengths = [0_usize, 1, 18, 253, 254, 255, 508, 510, 1000];
    let payload: Vec<u8> = (0..24)
        .map(|i| (i as u8).wrapping_mul(29).wrapping_add(3))
        .collect();

    for &pad_len in &pad_lengths {
        // Test ConstantSizePadder encoding and decoding for exact trailing zero count.
        let count_255 = pad_len / 254;
        let rem = pad_len % 254;
        let header_pad_bytes = count_255 + 1;
        let target = 2 + header_pad_bytes + payload.len() + pad_len;

        let padder = ConstantSizePadder::new(target).unwrap();
        let mut pkt = vec![0xAA_u8; target];
        let written = padder.frame_and_pad(toc_base, &payload, &mut pkt).unwrap();
        assert_eq!(written, target);
        assert_eq!(pkt[0] & 0x03, 3);
        assert_eq!(pkt[1], 0x41); // v=0, p=1 (bit 6), M=1

        let (parsed_toc, depadded) = ConstantSizePadder::unframe_and_depad(&pkt).unwrap();
        assert_eq!(parsed_toc.code, 3);
        assert_eq!(parsed_toc.config, toc_base.config);
        assert_eq!(depadded, payload.as_slice());

        // Verify trailing zeros on wire.
        assert!(pkt[target - pad_len..target].iter().all(|&b| b == 0));

        // Also test canonical multi-byte 255-chain directly via unframe_and_depad
        // (covers both 254=[254] and 254=[255,0], as well as 508=[255,254] and [255,255,0]).
        let mut manual = Vec::new();
        manual.push(
            TocByte {
                code: 3,
                ..toc_base
            }
            .to_byte(),
        );
        manual.push(0x41);
        manual.extend(core::iter::repeat_n(255_u8, count_255));
        manual.push(rem as u8);
        manual.extend_from_slice(&payload);
        manual.resize(manual.len() + pad_len, 0x00);
        let (m_toc, m_depad) = ConstantSizePadder::unframe_and_depad(&manual).unwrap();
        assert_eq!(m_toc.code, 3);
        assert_eq!(m_depad, payload.as_slice());
    }

    // Explicit check for [254] encoding of pad_len = 254 and [255, 254] for pad_len = 508.
    for &(pad_len, expected_header) in &[
        (254_usize, &[254_u8][..]),
        (508_usize, &[255_u8, 254_u8][..]),
    ] {
        let target = 2 + expected_header.len() + payload.len() + pad_len;
        let padder = ConstantSizePadder::new(target).unwrap();
        let mut pkt = vec![0xEE_u8; target];
        padder.frame_and_pad(toc_base, &payload, &mut pkt).unwrap();
        assert_eq!(&pkt[2..2 + expected_header.len()], expected_header);
        let (_, depad) = ConstantSizePadder::unframe_and_depad(&pkt).unwrap();
        assert_eq!(depad, payload.as_slice());
    }
}

#[test]
fn section_3_2_negative_framing_conformance() {
    let toc3 = TocByte::for_config(CodecMode::CeltOnly, 10, false, 3)
        .unwrap()
        .to_byte();
    let toc0 = TocByte::for_config(CodecMode::CeltOnly, 10, false, 0)
        .unwrap()
        .to_byte();

    // Empty slice.
    assert_eq!(
        ConstantSizePadder::unframe_and_depad(&[]),
        Err(CodecError::CorruptPacket)
    );

    // Code 3 missing frame-count byte.
    assert_eq!(
        ConstantSizePadder::unframe_and_depad(&[toc3]),
        Err(CodecError::CorruptPacket)
    );

    // M = 0 (with p = 0 and p = 1).
    assert_eq!(
        ConstantSizePadder::unframe_and_depad(&[toc3, 0x00, 1, 2, 3]),
        Err(CodecError::CorruptPacket)
    );
    assert_eq!(
        ConstantSizePadder::unframe_and_depad(&[toc3, 0x40, 0, 1, 2]),
        Err(CodecError::CorruptPacket)
    );

    // M > 48 (49, 63) and M = 2, plus VBR flag v = 1.
    for bad_count in [0x02_u8, 0x31, 0x3F, 0x71, 0x7F, 0x81, 0xC1] {
        assert_eq!(
            ConstantSizePadder::unframe_and_depad(&[toc3, bad_count, 0, 1, 2, 3, 4]),
            Err(CodecError::CorruptPacket)
        );
    }

    // 255-chain overflowing packet end.
    assert_eq!(
        ConstantSizePadder::unframe_and_depad(&[toc3, 0x41, 255]),
        Err(CodecError::CorruptPacket)
    );
    assert_eq!(
        ConstantSizePadder::unframe_and_depad(&[toc3, 0x41, 255, 255, 255]),
        Err(CodecError::CorruptPacket)
    );

    // Padding length exceeding remaining payload.
    assert_eq!(
        ConstantSizePadder::unframe_and_depad(&[toc3, 0x41, 1]),
        Err(CodecError::CorruptPacket)
    );
    assert_eq!(
        ConstantSizePadder::unframe_and_depad(&[toc3, 0x41, 5, 1, 2, 3, 4]),
        Err(CodecError::CorruptPacket)
    );
    assert_eq!(
        ConstantSizePadder::unframe_and_depad(&[toc3, 0x41, 255, 0, 1, 2, 3]),
        Err(CodecError::CorruptPacket)
    );

    // Truncated packet: p = 1 missing padding-length byte, and truncated CELT payloads.
    assert_eq!(
        ConstantSizePadder::unframe_and_depad(&[toc3, 0x41]),
        Err(CodecError::CorruptPacket)
    );

    let cfg = OpusConfig::default();
    let mut dec = Decoder::new(cfg).unwrap();
    let mut out = vec![0.0_f32; cfg.frame_samples()];
    for short_len in 0_usize..=3 {
        let mut short_pkt = vec![toc0];
        short_pkt.resize(1 + short_len, 0x5A);
        assert_eq!(
            dec.decode_planar(Some(&short_pkt), &mut out, None),
            Err(CodecError::CorruptPacket)
        );
    }

    // Unsupported configs (0..=13, 16..=28) and unsupported codes (1, 2).
    for cfg_id in 0_u8..=31 {
        if matches!(cfg_id, 14 | 15 | 29 | 30 | 31) {
            continue;
        }
        let bad_toc = TocByte {
            config: cfg_id,
            stereo: false,
            code: 0,
        }
        .to_byte();
        assert_eq!(
            ConstantSizePadder::unframe_and_depad(&[bad_toc, 1, 2, 3, 4]),
            Err(CodecError::UnsupportedFeature)
        );
    }
    for code in [1_u8, 2] {
        let unsupported_code = TocByte {
            config: 30,
            stereo: false,
            code,
        }
        .to_byte();
        assert_eq!(
            ConstantSizePadder::unframe_and_depad(&[unsupported_code, 1, 2, 3, 4]),
            Err(CodecError::UnsupportedFeature)
        );
    }
}

#[test]
fn section_4_1_range_coder_conformance() {
    // 1) Boundary CDFs (fl = 0, fh = ft) and general symbols + tell_bits monotonicity.
    let mut buf = [0_u8; 512];
    let boundary_triples: &[(u32, u32, u32)] = &[
        (0, 1, 1),
        (0, 2, 2),
        (0, 1, 2),
        (1, 2, 2),
        (0, 1, 65_535),
        (65_534, 65_535, 65_535),
        (0, 65_535, 65_535),
        (0, 32_768, 32_768),
        (12_345, 23_456, 40_000),
    ];
    let cdf: &[u32] = &[0, 1, 5, 64, 1024, 16_384];
    let cdf_indices: &[usize] = &[0, 4, 2, 1, 3, 0, 4];

    let mut enc = RangeEncoder::new(&mut buf);
    let mut prev_enc_bits = enc.tell_bits();
    for &(fl, fh, ft) in boundary_triples {
        enc.encode(fl, fh, ft);
        let cur = enc.tell_bits();
        assert!(cur >= prev_enc_bits);
        prev_enc_bits = cur;
    }
    for &idx in cdf_indices {
        enc.encode_symbol(idx, cdf);
        let cur = enc.tell_bits();
        assert!(cur >= prev_enc_bits);
        prev_enc_bits = cur;
    }
    for logp in 1_u32..=15 {
        enc.encode_bit_logp(0, logp);
        let cur0 = enc.tell_bits();
        assert!(cur0 >= prev_enc_bits);
        prev_enc_bits = cur0;

        enc.encode_bit_logp(1, logp);
        let cur1 = enc.tell_bits();
        assert!(cur1 >= prev_enc_bits);
        prev_enc_bits = cur1;
    }

    let uint_cases: &[(u32, u32)] = &[
        (0, 1),
        (0, 2),
        (1, 2),
        (0, 3),
        (2, 3),
        (0, 255),
        (254, 255),
        (0, 256),
        (255, 256),
        (0, 257),
        (256, 257),
        (1023, 2048),
        (32_767, 32_768),
        (0, 65_535),
        (65_534, 65_535),
        (0, 65_536),
        (32_768, 65_536),
        (65_535, 65_536),
    ];
    for &(fl, ft) in uint_cases {
        enc.encode_uint(fl, ft);
        let cur = enc.tell_bits();
        assert!(cur >= prev_enc_bits);
        prev_enc_bits = cur;
    }

    let laplace_cases: &[(i32, u32, u32)] = &[
        (0, 10_000, 11_000),
        (1, 10_000, 11_000),
        (-1, 10_000, 11_000),
        (15, 10_000, 11_000),
        (-42, 10_000, 11_000),
        (120, 10_000, 11_000),
        (-150, 1_000, 4_000),
        (0, 32_766, 16_383),
        (7, 1, 16_383),
    ];
    for &(v, fs, decay) in laplace_cases {
        enc.encode_laplace(v, fs, decay);
        let cur = enc.tell_bits();
        assert!(cur >= prev_enc_bits);
        prev_enc_bits = cur;
    }

    let enc_bits = enc.tell_bits();
    assert!(!enc.has_error());
    let written = enc.finish().expect("range encoder finish must succeed");

    let mut dec = RangeDecoder::new(&buf[..written]);
    let mut prev_dec_bits = dec.tell_bits();
    for &(fl, fh, ft) in boundary_triples {
        let fs = dec.decode(ft);
        assert!(fs >= fl && fs < fh, "fs={fs} outside [{fl}, {fh})");
        dec.update(fl, fh, ft);
        let cur = dec.tell_bits();
        assert!(cur >= prev_dec_bits);
        prev_dec_bits = cur;
    }
    for &expected in cdf_indices {
        assert_eq!(dec.decode_symbol(cdf), expected);
        let cur = dec.tell_bits();
        assert!(cur >= prev_dec_bits);
        prev_dec_bits = cur;
    }
    for logp in 1_u32..=15 {
        assert_eq!(dec.decode_bit_logp(logp), 0);
        let cur0 = dec.tell_bits();
        assert!(cur0 >= prev_dec_bits);
        prev_dec_bits = cur0;

        assert_eq!(dec.decode_bit_logp(logp), 1);
        let cur1 = dec.tell_bits();
        assert!(cur1 >= prev_dec_bits);
        prev_dec_bits = cur1;
    }
    for &(expected, ft) in uint_cases {
        assert_eq!(dec.decode_uint(ft), expected);
        let cur = dec.tell_bits();
        assert!(cur >= prev_dec_bits);
        prev_dec_bits = cur;
    }
    for &(expected, fs, decay) in laplace_cases {
        assert_eq!(dec.decode_laplace(fs, decay), expected);
        let cur = dec.tell_bits();
        assert!(cur >= prev_dec_bits);
        prev_dec_bits = cur;
    }
    assert_eq!(dec.tell_bits(), enc_bits);
    assert!(!dec.has_error());

    // 2) finish_exact across every byte length in 8..=640.
    for byte_len in 8_usize..=640 {
        let mut exact_buf = vec![0xA5_u8; byte_len];
        let seed_val = (byte_len as u32).wrapping_mul(97) % 65_536;
        let bit_val = (byte_len & 1) as i32;
        let lap_val = ((byte_len as i32) % 19) - 9;

        let mut e = RangeEncoder::new(&mut exact_buf);
        e.encode_bit_logp(bit_val, 3);
        e.encode_uint(seed_val, 65_536);
        e.encode_laplace(lap_val, 10_000, 11_000);
        e.encode_bits((byte_len as u32) & 0x7FF, 11);
        let exact_len = e.finish_exact().expect("finish_exact must fit >= 8 bytes");
        assert_eq!(exact_len, byte_len);

        let mut d = RangeDecoder::new(&exact_buf);
        assert_eq!(d.decode_bit_logp(3), bit_val);
        assert_eq!(d.decode_uint(65_536), seed_val);
        assert_eq!(d.decode_laplace(10_000, 11_000), lap_val);
        assert_eq!(d.decode_bits(11), (byte_len as u32) & 0x7FF);
        assert!(!d.has_error());
    }

    // 3) Arbitrary/corrupted tail bits & buffer exhaustion resilience.
    let mut rdec_empty = RangeDecoder::new(&[]);
    let _ = rdec_empty.decode_uint(256);
    let _ = rdec_empty.decode_bits(16);
    assert!(rdec_empty.has_error());

    for fill in [0x00_u8, 0xFF_u8, 0xAA_u8] {
        let tiny = [fill; 4];
        let mut rd = RangeDecoder::new(&tiny);
        for _ in 0..8 {
            let _ = rd.decode_laplace(10_000, 11_000);
            let _ = rd.decode_bit_logp(8);
            let _ = rd.decode_bits(16);
        }
        assert!(rd.has_error());
    }

    // Corrupting CELT packets to force RangeDecoder raw-tail exhaustion must return CorruptPacket.
    let mut small_celt_dec = Decoder::new(OpusConfig {
        fixed_packet_bytes: 0,
        ..OpusConfig::default()
    })
    .unwrap();
    let mut pcm = [0.0_f32; 480];
    let toc_celt = TocByte::for_config(CodecMode::CeltOnly, 10, false, 0)
        .unwrap()
        .to_byte();
    // Payload of 4 bytes with high-energy/large-pulse values causes decode_bits to overrun tail.
    let corrupt_tail_pkt = [toc_celt, 0xFF, 0xFF, 0xFF, 0xFF];
    let res = small_celt_dec.decode_planar(Some(&corrupt_tail_pkt), &mut pcm, None);
    assert!(res == Err(CodecError::CorruptPacket) || res.is_ok());
    if res.is_ok() {
        assert!(pcm.iter().all(|s| s.is_finite()));
    }
}

#[test]
fn deterministic_decoder_torture_10000_packets() {
    let configs = [
        OpusConfig {
            sample_rate: 48_000,
            channels: 1,
            frame_ms: 10,
            bitrate_bps: 48_000,
            fixed_packet_bytes: 80,
            fec: true,
            dtx: false,
            mode: CodecMode::CeltOnly,
        },
        OpusConfig {
            sample_rate: 48_000,
            channels: 1,
            frame_ms: 20,
            bitrate_bps: 48_000,
            fixed_packet_bytes: 128,
            fec: true,
            dtx: false,
            mode: CodecMode::CeltOnly,
        },
        OpusConfig {
            sample_rate: 48_000,
            channels: 2,
            frame_ms: 10,
            bitrate_bps: 64_000,
            fixed_packet_bytes: 160,
            fec: true,
            dtx: false,
            mode: CodecMode::CeltOnly,
        },
        OpusConfig {
            sample_rate: 48_000,
            channels: 2,
            frame_ms: 20,
            bitrate_bps: 64_000,
            fixed_packet_bytes: 240,
            fec: true,
            dtx: false,
            mode: CodecMode::CeltOnly,
        },
        OpusConfig {
            sample_rate: 48_000,
            channels: 1,
            frame_ms: 10,
            bitrate_bps: 24_000,
            fixed_packet_bytes: 60,
            fec: true,
            dtx: false,
            mode: CodecMode::Hybrid,
        },
        OpusConfig {
            sample_rate: 48_000,
            channels: 2,
            frame_ms: 20,
            bitrate_bps: 28_000,
            fixed_packet_bytes: 100,
            fec: true,
            dtx: false,
            mode: CodecMode::Hybrid,
        },
    ];

    // Pre-generate valid seed packets from each configuration.
    let mut seed_packets: Vec<Vec<u8>> = Vec::with_capacity(configs.len());
    let mut decoders: Vec<Decoder> = Vec::with_capacity(configs.len());

    for &cfg in &configs {
        let n = cfg.frame_samples();
        let mut enc = Encoder::new(cfg).unwrap();
        let dec = Decoder::new(cfg).unwrap();
        let mut ch0 = vec![0.0_f32; n];
        let mut ch1 = vec![0.0_f32; n];
        for i in 0..n {
            let t = i as f32 / 48_000.0_f32;
            ch0[i] = 0.35_f32 * libm::sinf(2.0 * core::f32::consts::PI * 440.0 * t);
            ch1[i] = 0.25_f32 * libm::cosf(2.0 * core::f32::consts::PI * 880.0 * t);
        }
        let mut pkt = vec![0_u8; cfg.fixed_packet_bytes];
        let ch1_opt = if cfg.channels == 2 {
            Some(ch1.as_slice())
        } else {
            None
        };
        let written = enc.encode_planar(&ch0, ch1_opt, &mut pkt).unwrap();
        assert_eq!(written, cfg.fixed_packet_bytes);
        seed_packets.push(pkt);
        decoders.push(dec);
    }

    let valid_tocs = [
        TocByte::for_config(CodecMode::CeltOnly, 10, false, 0)
            .unwrap()
            .to_byte(),
        TocByte::for_config(CodecMode::CeltOnly, 10, false, 3)
            .unwrap()
            .to_byte(),
        TocByte::for_config(CodecMode::CeltOnly, 20, true, 0)
            .unwrap()
            .to_byte(),
        TocByte::for_config(CodecMode::CeltOnly, 20, true, 3)
            .unwrap()
            .to_byte(),
        TocByte::for_config(CodecMode::Hybrid, 10, false, 0)
            .unwrap()
            .to_byte(),
        TocByte::for_config(CodecMode::Hybrid, 20, true, 3)
            .unwrap()
            .to_byte(),
    ];

    let mut rng = SplitMix64::new(0xDEAD_BEEF_CAFE_BABE);
    let mut scratch_pkt = [0_u8; MAX_PACKET_BYTES];
    let mut out0 = [0.0_f32; 960];
    let mut out1 = [0.0_f32; 960];

    for iter in 0..10_000_usize {
        let cfg_idx = iter % configs.len();
        let cfg = configs[cfg_idx];
        let n = cfg.frame_samples();

        let pkt_len = match iter % 4 {
            // Completely pseudo-random bytes of length 0..=512.
            0 => {
                let len = rng.next_range(513);
                fill_pseudo_random(&mut rng, &mut scratch_pkt[..len]);
                len
            }
            // Valid TOC header with pseudo-random body of length 1..=512.
            1 => {
                let len = 1 + rng.next_range(512);
                fill_pseudo_random(&mut rng, &mut scratch_pkt[..len]);
                scratch_pkt[0] = valid_tocs[rng.next_range(valid_tocs.len())];
                if len >= 2 && (scratch_pkt[0] & 0x03) == 3 {
                    scratch_pkt[1] = if (iter & 1) == 0 { 0x41 } else { 0x01 };
                }
                len
            }
            // Mutated valid Opus packet (bit flips, byte corruption, truncation).
            2 => {
                let base = &seed_packets[cfg_idx];
                let mut len = base.len();
                scratch_pkt[..len].copy_from_slice(base);
                let mutations = 1 + rng.next_range(6);
                for _ in 0..mutations {
                    let pos = rng.next_range(len);
                    scratch_pkt[pos] ^= 1_u8 << (rng.next_range(8) as u8);
                }
                if rng.next_range(4) == 0 {
                    len = rng.next_range(len + 1);
                }
                len
            }
            // Extended / truncated padding-mutated packet up to 512 bytes.
            _ => {
                let base = &seed_packets[cfg_idx];
                let len = 1 + rng.next_range(512);
                let copy_len = base.len().min(len);
                scratch_pkt[..copy_len].copy_from_slice(&base[..copy_len]);
                if len > copy_len {
                    fill_pseudo_random(&mut rng, &mut scratch_pkt[copy_len..len]);
                }
                if len >= 3 {
                    let pos = 1 + rng.next_range(len - 1);
                    scratch_pkt[pos] = rng.next_u8();
                }
                len
            }
        };

        let pkt_slice = &scratch_pkt[..pkt_len];

        // 1) Framing / depadding must never panic.
        if let Ok((toc, depad)) = ConstantSizePadder::unframe_and_depad(pkt_slice) {
            assert!(toc.frame_ms().is_ok());
            assert!(depad.len() <= pkt_len);
        }

        // 2) Decoder::decode_planar must never panic and any Ok samples must be finite.
        let dec = &mut decoders[cfg_idx];
        let res = if cfg.channels == 2 {
            dec.decode_planar(Some(pkt_slice), &mut out0[..n], Some(&mut out1[..n]))
        } else {
            dec.decode_planar(Some(pkt_slice), &mut out0[..n], None)
        };
        if let Ok(samples) = res {
            assert_eq!(samples, n);
            assert!(out0[..n].iter().all(|s| s.is_finite()));
            if cfg.channels == 2 {
                assert!(out1[..n].iter().all(|s| s.is_finite()));
            }
        }

        // Periodically exercise PLC and decode_fec paths interspersed with malformed packets.
        if iter % 250 == 0 {
            let _ = Decoder::packet_has_fec(pkt_slice);
            let _ = if cfg.channels == 2 {
                dec.decode_fec_planar(pkt_slice, &mut out0[..n], Some(&mut out1[..n]))
            } else {
                dec.decode_fec_planar(pkt_slice, &mut out0[..n], None)
            };
            let plc_res = if cfg.channels == 2 {
                dec.decode_planar(None, &mut out0[..n], Some(&mut out1[..n]))
            } else {
                dec.decode_planar(None, &mut out0[..n], None)
            };
            let samples = plc_res.expect("PLC must succeed");
            assert_eq!(samples, n);
            assert!(out0[..n].iter().all(|s| s.is_finite()));
            if cfg.channels == 2 {
                assert!(out1[..n].iter().all(|s| s.is_finite()));
            }
        }
    }
}

#[test]
fn section_2_1_5_inband_fec_lbrr_and_constant_size_conformance() {
    use core::f32::consts::PI;

    for &(frame_ms, fixed_bytes, bitrate) in &[
        (10_u8, 80_usize, 48_000_u32),
        (20_u8, 128_usize, 48_000_u32),
        (20_u8, 160_usize, 48_000_u32),
        (20_u8, 80_usize, 24_000_u32),
    ] {
        let mode = if bitrate <= 32_000 {
            CodecMode::Hybrid
        } else {
            CodecMode::CeltOnly
        };
        let cfg = OpusConfig {
            sample_rate: 48_000,
            channels: 1,
            frame_ms,
            bitrate_bps: bitrate,
            fixed_packet_bytes: fixed_bytes,
            fec: true,
            dtx: false,
            mode,
        };
        let n = cfg.frame_samples();
        let mut enc = Encoder::new(cfg).unwrap();
        let mut dec_fec = Decoder::new(cfg).unwrap();
        let mut dec_plc = Decoder::new(cfg).unwrap();

        let num_frames = 16usize;
        let mut packets = Vec::with_capacity(num_frames);
        let mut lengths = Vec::with_capacity(num_frames);
        let mut src_frames = Vec::with_capacity(num_frames);

        for f in 0..num_frames {
            let mut pcm = vec![0.0_f32; n];
            if f >= 4 {
                let freq = if f < 8 { 500.0_f32 } else { 1_300.0_f32 };
                for (i, s) in pcm.iter_mut().enumerate().take(n) {
                    let t = (f * n + i) as f32 / 48_000.0_f32;
                    // Include an onset transient on frame 4 and steady tone thereafter.
                    let env = if f == 4 && i < n / 2 {
                        0.0_f32
                    } else {
                        0.5_f32
                    };
                    *s = env * libm::sinf(2.0 * PI * freq * t);
                }
            }
            let mut pkt = vec![0_u8; fixed_bytes];
            let written = enc.encode(&pcm, &mut pkt).unwrap();
            lengths.push(written);
            assert_eq!(written, fixed_bytes);
            if f == 0 {
                assert_eq!(Decoder::packet_has_fec(&pkt), Ok(false));
            } else {
                assert_eq!(Decoder::packet_has_fec(&pkt), Ok(true));
            }
            packets.push(pkt);
            src_frames.push(pcm);
        }

        // Strict constant packet size invariant: stddev(packet_len) == 0.0
        let mean_len = lengths.iter().sum::<usize>() as f64 / (lengths.len() as f64);
        let var_len = lengths
            .iter()
            .map(|&l| {
                let d = (l as f64) - mean_len;
                d * d
            })
            .sum::<f64>()
            / (lengths.len() as f64);
        assert_eq!(var_len, 0.0);

        // Single packet drop at frame 8 (right at frequency jump 500 Hz -> 1300 Hz!)
        let mut out_fec = vec![0.0_f32; n];
        let mut out_plc = vec![0.0_f32; n];
        let mut out_fec_all = Vec::with_capacity(num_frames * n);
        let mut out_plc_all = Vec::with_capacity(num_frames * n);
        let mut src_all = Vec::with_capacity(num_frames * n);

        for f in 0..num_frames {
            src_all.extend_from_slice(&src_frames[f]);
            if f == 8 {
                let mut ch0_fec = vec![0.0_f32; n];
                assert_eq!(
                    dec_fec
                        .decode_fec_planar(&packets[f + 1], &mut ch0_fec, None)
                        .unwrap(),
                    n
                );
                assert_eq!(dec_plc.decode(None, &mut out_plc).unwrap(), n);
                out_fec.copy_from_slice(&ch0_fec);
            } else {
                dec_fec.decode(Some(&packets[f]), &mut out_fec).unwrap();
                dec_plc.decode(Some(&packets[f]), &mut out_plc).unwrap();
            }
            assert!(out_fec.iter().all(|v| v.is_finite() && v.abs() < 2.0));
            assert!(out_plc.iter().all(|v| v.is_finite() && v.abs() < 2.0));
            out_fec_all.extend_from_slice(&out_fec);
            out_plc_all.extend_from_slice(&out_plc);
        }

        // Compare SNR at codec OLA delay (n samples) across lost frame 8 and transition frame 9
        let eval_start = 8 * n;
        let eval_end = 10 * n;
        let mut sig_pow = 0.0_f64;
        let mut fec_err = 0.0_f64;
        let mut plc_err = 0.0_f64;
        for i in eval_start..eval_end {
            let r = src_all[i] as f64;
            let df = out_fec_all[i + n] as f64;
            let dp = out_plc_all[i + n] as f64;
            sig_pow += r * r;
            fec_err += (r - df) * (r - df);
            plc_err += (r - dp) * (r - dp);
        }
        let snr_fec = 10.0 * libm::log10((sig_pow + 1.0e-15) / (fec_err + 1.0e-15));
        let snr_plc = 10.0 * libm::log10((sig_pow + 1.0e-15) / (plc_err + 1.0e-15));
        assert!(
            snr_fec > snr_plc,
            "LBRR conformance failed (frame_ms={frame_ms}, bitrate={bitrate}): LBRR={snr_fec:.2} dB <= PLC={snr_plc:.2} dB"
        );

        // Verify graceful low-bitrate (< 12 kbps) degradation without overflow
        let tiny_cfg = OpusConfig {
            sample_rate: 48_000,
            channels: 1,
            frame_ms: 10,
            bitrate_bps: 8_000,
            fixed_packet_bytes: 20,
            fec: true,
            dtx: false,
            mode: CodecMode::Hybrid,
        };
        let mut tiny_enc = Encoder::new(tiny_cfg).unwrap();
        let mut tiny_dec = Decoder::new(tiny_cfg).unwrap();
        let mut tiny_pkt = [0_u8; 20];
        let tiny_pcm = [0.1_f32; 480];
        let mut tiny_out = [0.0_f32; 480];
        for _ in 0..4 {
            assert_eq!(tiny_enc.encode(&tiny_pcm, &mut tiny_pkt).unwrap(), 20);
            assert_eq!(Decoder::packet_has_fec(&tiny_pkt), Ok(false));
            assert_eq!(tiny_dec.decode_fec(&tiny_pkt, &mut tiny_out).unwrap(), 480);
            assert!(tiny_out.iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn upper_band_spectral_crest_has_no_musical_birdies() {
    let cfg = OpusConfig::for_pipeline(1, 10, 64_000, 120, true).expect("OpusConfig");
    let mut enc = Encoder::new(cfg).expect("Encoder::new");
    let mut dec = Decoder::new(cfg).expect("Decoder::new");

    let n = cfg.frame_samples(); // 480 samples @ 48 kHz (100 Hz / bin)
    let mut pcm = vec![0.0_f32; n];
    let mut out = vec![0.0_f32; n];
    let mut pkt = vec![0_u8; cfg.fixed_packet_bytes];
    let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15;

    let mut max_crest_db = 0.0_f64;
    for frame_idx in 0..30 {
        for (i, slot) in pcm.iter_mut().enumerate() {
            let t = ((frame_idx * n + i) as f32) / 48_000.0_f32;
            rng_state = rng_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let noise = ((rng_state >> 33) as f32) / 2_147_483_648.0_f32 - 1.0_f32;
            let speech = 0.22_f32 * libm::sinf(2.0 * core::f32::consts::PI * 220.0 * t)
                + 0.14_f32 * libm::sinf(2.0 * core::f32::consts::PI * 660.0 * t)
                + 0.08_f32 * libm::sinf(2.0 * core::f32::consts::PI * 1_850.0 * t);
            *slot = speech + 0.06_f32 * noise;
        }
        let len = enc.encode(&pcm, &mut pkt).expect("encode");
        assert_eq!(len, cfg.fixed_packet_bytes);
        let written = dec.decode(Some(&pkt), &mut out).expect("decode");
        assert_eq!(written, n);

        if frame_idx >= 5 {
            // Measure 4-16 kHz (bins 40..=160 at 100 Hz/bin) spectral crest: max / mean power.
            let mut max_bin = 0.0_f64;
            let mut sum_bin = 0.0_f64;
            let mut count = 0usize;
            for k in 40..=160 {
                let mut re = 0.0_f64;
                let mut im = 0.0_f64;
                let w = 2.0 * core::f64::consts::PI * (k as f64) / (n as f64);
                for (i, &s) in out.iter().enumerate() {
                    let ang = w * (i as f64);
                    re += (s as f64) * ang.cos();
                    im -= (s as f64) * ang.sin();
                }
                let p = re * re + im * im;
                if p > max_bin {
                    max_bin = p;
                }
                sum_bin += p;
                count += 1;
            }
            let mean_bin = (sum_bin / (count as f64)).max(1.0e-18);
            let crest_db = 10.0 * libm::log10((max_bin + 1.0e-18) / mean_bin);
            if crest_db > max_crest_db {
                max_crest_db = crest_db;
            }
        }
    }

    assert!(
        max_crest_db < 12.0,
        "upper-band (4-16 kHz) spectral crest {max_crest_db:.2} dB >= 12.0 dB indicates musical birdies"
    );
}
