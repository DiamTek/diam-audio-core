use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::f32::consts::PI;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use diam_audio_core::{
    DiamPipeline, PipelineConfig, STATUS_MLOCK_ACTIVE, STATUS_MLOCK_DEGRADED, STATUS_PRIVACY_STRICT,
};

struct CountingAlloc;

static IN_RT_SECTION: AtomicBool = AtomicBool::new(false);
static RT_ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static TOTAL_ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static RT_TEST_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static IN_RT_THREAD: Cell<bool> = const { Cell::new(false) };
}

#[inline]
fn check_rt_alloc(kind: &str, size: usize, align: usize) {
    TOTAL_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
    if IN_RT_SECTION.load(Ordering::Relaxed)
        && IN_RT_THREAD.try_with(|flag| flag.get()).unwrap_or(false)
    {
        RT_ALLOC_COUNT.fetch_add(1, Ordering::SeqCst);
        IN_RT_SECTION.store(false, Ordering::SeqCst);
        let _ = IN_RT_THREAD.try_with(|flag| flag.set(false));
        panic!("FORBIDDEN {kind} inside real-time audio path: size={size}, align={align}");
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        check_rt_alloc("alloc", layout.size(), layout.align());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        check_rt_alloc("alloc_zeroed", layout.size(), layout.align());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        check_rt_alloc("realloc", new_size, layout.align());
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

struct RtSectionGuard;

impl RtSectionGuard {
    fn enter() -> Self {
        RT_ALLOC_COUNT.store(0, Ordering::SeqCst);
        IN_RT_THREAD.with(|flag| flag.set(true));
        IN_RT_SECTION.store(true, Ordering::SeqCst);
        Self
    }
}

impl Drop for RtSectionGuard {
    fn drop(&mut self) {
        IN_RT_SECTION.store(false, Ordering::SeqCst);
        let _ = IN_RT_THREAD.try_with(|flag| flag.set(false));
    }
}

#[test]
fn zero_alloc_100k_encode_decode_frames() {
    let _lock = RT_TEST_LOCK.lock().unwrap();

    // 1. Primary 100,000-frame zero-allocation proof (48 kHz, 10 ms, mono, strict privacy)
    let cfg = PipelineConfig {
        input_sample_rate: 48_000,
        channels: 1,
        frame_ms: 10,
        bitrate_bps: 48_000,
        fixed_packet_bytes: 80,
        privacy_strict: true,
        bypass_vocal_eq: false,
    };
    let mut pipeline = DiamPipeline::new(cfg).expect("pipeline create");
    let flags = pipeline.diag_flags();
    assert_ne!(flags & STATUS_PRIVACY_STRICT, 0);
    assert!(
        (flags & STATUS_MLOCK_ACTIVE) != 0 || (flags & STATUS_MLOCK_DEGRADED) != 0,
        "mlock status flag must be reported"
    );

    let mut near_pcm = [0.0_f32; 480];
    let mut out_pcm = [0.0_f32; 480];
    let mut pkt = [0_u8; 80];

    {
        let _rt = RtSectionGuard::enter();
        for frame in 0..100_000_usize {
            let amp = if (frame & 1) == 0 { 0.35_f32 } else { 0.15_f32 };
            for (i, slot) in near_pcm.iter_mut().enumerate() {
                let t = ((frame % 100) * 480 + i) as f32 / 48_000.0_f32;
                *slot = amp * libm::sinf(2.0 * PI * 1_000.0 * t);
            }
            let pkt_len = pipeline
                .process_encode(&mut near_pcm, None, &mut pkt)
                .expect("rt encode");
            assert_eq!(pkt_len, 80);

            let dec_samples = pipeline
                .process_decode(Some(&mut pkt[..pkt_len]), false, &mut out_pcm)
                .expect("rt decode");
            assert_eq!(dec_samples, 480);
        }
        assert_eq!(RT_ALLOC_COUNT.load(Ordering::SeqCst), 0);
    }

    // 2. Additional zero-alloc proof with far-end AEC, 20 ms stereo, drift reporting, reset, and 16 kHz / 44.1 kHz resampling
    let configs = [
        cfg,
        PipelineConfig {
            input_sample_rate: 48_000,
            channels: 2,
            frame_ms: 20,
            bitrate_bps: 64_000,
            fixed_packet_bytes: 168,
            privacy_strict: true,
            bypass_vocal_eq: false,
        },
        PipelineConfig {
            input_sample_rate: 44_100,
            channels: 1,
            frame_ms: 10,
            bitrate_bps: 48_000,
            fixed_packet_bytes: 80,
            privacy_strict: true,
            bypass_vocal_eq: false,
        },
        PipelineConfig {
            input_sample_rate: 16_000,
            channels: 1,
            frame_ms: 20,
            bitrate_bps: 24_000,
            fixed_packet_bytes: 80,
            privacy_strict: true,
            bypass_vocal_eq: false,
        },
    ];

    for &c in &configs {
        let mut p = DiamPipeline::new(c).expect("pipeline create");
        let io_len = c.io_samples_per_channel() * (c.channels as usize);
        let mut near = vec![0.0_f32; io_len];
        let mut far = vec![0.0_f32; io_len];
        let mut out = vec![0.0_f32; io_len];
        let mut buf = vec![0_u8; c.fixed_packet_bytes as usize];

        let _rt = RtSectionGuard::enter();
        for f in 0..200_usize {
            for (idx, s) in near.iter_mut().enumerate() {
                *s = 0.25_f32 * libm::sinf(0.05_f32 * ((f * io_len + idx) as f32));
            }
            for (idx, s) in far.iter_mut().enumerate() {
                *s = 0.1_f32 * libm::cosf(0.03_f32 * ((f * io_len + idx) as f32));
            }
            p.report_buffer_fill(960 + (f % 17), 960).unwrap();
            let written = p.process_encode(&mut near, Some(&far), &mut buf).unwrap();
            assert_eq!(written, c.fixed_packet_bytes as usize);
            let dec = p.process_decode(Some(&mut buf), true, &mut out).unwrap();
            assert_eq!(dec, io_len);
            // PLC under RT guard
            let plc = p.process_decode(None, false, &mut out).unwrap();
            assert_eq!(plc, io_len);
        }
        p.reset().unwrap();
        assert_eq!(RT_ALLOC_COUNT.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn near_end_pcm_volatile_zeroized_after_encode() {
    let _lock = RT_TEST_LOCK.lock().unwrap();

    let cfg = PipelineConfig::default();
    let mut pipeline = DiamPipeline::new(cfg).expect("pipeline create");

    let mut near_pcm = [0.0_f32; 480];
    for (i, s) in near_pcm.iter_mut().enumerate() {
        *s = 0.42_f32 * libm::sinf(2.0 * PI * 1_000.0 * (i as f32) / 48_000.0) + 0.01_f32;
        assert_ne!(s.to_bits(), 0);
    }

    let mut pkt = [0_u8; 120];
    let written = pipeline
        .process_encode(&mut near_pcm, None, &mut pkt)
        .expect("encode ok");
    assert_eq!(written, cfg.fixed_packet_bytes as usize);

    // Every single byte of near_end_pcm must be 0x00 (including -0.0 checks)
    let raw_bytes: &[u8] = bytemuck::cast_slice(&near_pcm);
    assert!(
        raw_bytes.iter().all(|&b| b == 0x00),
        "near_end_pcm was not completely volatile-zeroized after process_encode"
    );

    // Also verify scrub_input_packet zeroizes packet on process_decode
    let mut out_pcm = [0.0_f32; 480];
    pipeline
        .process_decode(Some(&mut pkt), true, &mut out_pcm)
        .expect("decode ok");
    assert!(
        pkt.iter().all(|&b| b == 0x00),
        "in_packet was not zeroized when scrub_input_packet = true"
    );
}

#[test]
fn constant_size_1000_packets_mixed_speech_and_silence() {
    let _lock = RT_TEST_LOCK.lock().unwrap();

    for &(frame_ms, fixed_bytes) in &[(10_u32, 80_u32), (20_u32, 160_u32)] {
        let cfg = PipelineConfig {
            input_sample_rate: 48_000,
            channels: 1,
            frame_ms,
            bitrate_bps: 48_000,
            fixed_packet_bytes: fixed_bytes,
            privacy_strict: true,
            bypass_vocal_eq: false,
        };
        let mut pipeline = DiamPipeline::new(cfg).expect("pipeline create");
        let n = cfg.io_samples_per_channel();
        let mut near_pcm = vec![0.0_f32; n];
        let mut pkt = vec![0_u8; fixed_bytes as usize];
        let mut lengths = Vec::with_capacity(1000);

        for frame in 0..1000_usize {
            if (frame / 25) % 2 == 0 {
                // Active synthetic speech segment
                for (i, slot) in near_pcm.iter_mut().enumerate().take(n) {
                    let t = (frame * n + i) as f32 / 48_000.0_f32;
                    *slot = 0.35_f32 * libm::sinf(2.0 * PI * 180.0 * t)
                        + 0.25_f32 * libm::sinf(2.0 * PI * 540.0 * t)
                        + 0.12_f32 * libm::sinf(2.0 * PI * 1_420.0 * t);
                }
            } else {
                // Digital silence segment
                near_pcm.fill(0.0_f32);
            }
            let written = pipeline
                .process_encode(&mut near_pcm, None, &mut pkt)
                .expect("encode ok");
            lengths.push(written);
        }

        let min_len = *lengths.iter().min().unwrap();
        let max_len = *lengths.iter().max().unwrap();
        let mean = lengths.iter().sum::<usize>() as f64 / lengths.len() as f64;
        let var = lengths
            .iter()
            .map(|&l| {
                let d = l as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / lengths.len() as f64;
        let stddev = libm::sqrt(var);

        assert_eq!(min_len, fixed_bytes as usize);
        assert_eq!(max_len, fixed_bytes as usize);
        assert_eq!(stddev, 0.0);
    }
}

#[test]
fn pipeline_end_to_end_ultrasonic_cut_and_roundtrip() {
    let _lock = RT_TEST_LOCK.lock().unwrap();

    let cfg = PipelineConfig {
        input_sample_rate: 48_000,
        channels: 1,
        frame_ms: 10,
        bitrate_bps: 48_000,
        fixed_packet_bytes: 80,
        privacy_strict: true,
        bypass_vocal_eq: false,
    };
    let mut pipeline = DiamPipeline::new(cfg).expect("pipeline create");

    let mut near_pcm = [0.0_f32; 480];
    let mut out_pcm = [0.0_f32; 480];
    let mut pkt = [0_u8; 80];

    // 1. Feed 1 kHz passband tone + 21.5 kHz ultrasonic tracking beacon (0.5 amplitude each)
    let mut decoded_all = Vec::new();
    for f in 0..40_usize {
        for (i, slot) in near_pcm.iter_mut().enumerate() {
            let t = (f * 480 + i) as f32 / 48_000.0_f32;
            *slot = 0.35_f32 * libm::sinf(2.0 * PI * 1_000.0 * t)
                + 0.35_f32 * libm::sinf(2.0 * PI * 21_500.0 * t);
        }
        let written = pipeline
            .process_encode(&mut near_pcm, None, &mut pkt)
            .expect("encode ok");
        assert_eq!(written, 80);
        let dec = pipeline
            .process_decode(Some(&mut pkt), false, &mut out_pcm)
            .expect("decode ok");
        assert_eq!(dec, 480);
        decoded_all.extend_from_slice(&out_pcm);
    }

    // Measure 1 kHz vs 21.5 kHz Goertzel DFT power on settled tail (last 20 frames = 9600 samples)
    let tail = &decoded_all[20 * 480..];
    let goertzel_rms = |freq_hz: f32| -> f32 {
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        for (n, &x) in tail.iter().enumerate() {
            let angle = 2.0 * std::f64::consts::PI * (freq_hz as f64) * (n as f64) / 48_000.0;
            re += (x as f64) * libm::cos(angle);
            im += (x as f64) * libm::sin(angle);
        }
        (2.0 * libm::hypot(re, im) / (tail.len() as f64)) as f32
    };

    let amp_1k = goertzel_rms(1_000.0);
    let amp_21_5k = goertzel_rms(21_500.0);
    let suppression_db = 20.0 * libm::log10f((amp_1k + 1.0e-12) / (amp_21_5k + 1.0e-12));

    assert!(
        amp_1k > 0.05,
        "1 kHz tone should survive round-trip: {amp_1k}"
    );
    assert!(
        suppression_db > 65.0,
        "21.5 kHz ultrasonic beacon must be suppressed > 65 dB, got {suppression_db:.2} dB (1k={amp_1k}, 21.5k={amp_21_5k})"
    );

    // 2. Verify PLC produces finite bounded output with zero allocations
    {
        let _rt = RtSectionGuard::enter();
        for _ in 0..10 {
            let dec = pipeline
                .process_decode(None, false, &mut out_pcm)
                .expect("plc ok");
            assert_eq!(dec, 480);
            for &s in &out_pcm {
                assert!(s.is_finite() && s.abs() <= 1.5);
            }
        }
        assert_eq!(RT_ALLOC_COUNT.load(Ordering::SeqCst), 0);
    }
}
