use core::f64::consts::PI;
use std::hint::black_box;
use std::time::Instant;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use diam_audio_core::{DiamPipeline, PipelineConfig};

const FRAME_SAMPLES: usize = 480;
const PACKET_BYTES: usize = 80;

fn make_test_frame(freq_hz: f64, amp: f64) -> [f32; FRAME_SAMPLES] {
    let mut out = [0.0_f32; FRAME_SAMPLES];
    for (i, sample) in out.iter_mut().enumerate() {
        let t = (i as f64) / 48_000.0;
        *sample = (amp * (2.0 * PI * freq_hz * t).sin()) as f32;
    }
    out
}

fn pipeline_10ms_mono_strict() -> DiamPipeline {
    DiamPipeline::new(PipelineConfig {
        input_sample_rate: 48_000,
        channels: 1,
        frame_ms: 10,
        bitrate_bps: 48_000,
        fixed_packet_bytes: PACKET_BYTES as u32,
        privacy_strict: true,
        bypass_vocal_eq: false,
    })
    .expect("pipeline init")
}

fn bench_process_encode_no_aec(c: &mut Criterion) {
    let mut pipeline = pipeline_10ms_mono_strict();
    let near_template = make_test_frame(1_000.0, 0.35);
    let mut out_pkt = [0_u8; PACKET_BYTES];

    c.bench_function("process_encode_10ms_48k_mono_strict_no_aec", |b| {
        b.iter_batched(
            || near_template,
            |mut near_pcm| {
                let written = pipeline
                    .process_encode(
                        black_box(&mut near_pcm),
                        black_box(None),
                        black_box(&mut out_pkt),
                    )
                    .expect("encode");
                black_box(written);
            },
            BatchSize::SmallInput,
        );
    });
}

fn bench_process_encode_with_aec(c: &mut Criterion) {
    let mut pipeline = pipeline_10ms_mono_strict();
    let near_template = make_test_frame(1_000.0, 0.35);
    let far_ref = make_test_frame(420.0, 0.12);
    let mut out_pkt = [0_u8; PACKET_BYTES];

    c.bench_function("process_encode_10ms_48k_mono_strict_with_aec", |b| {
        b.iter_batched(
            || near_template,
            |mut near_pcm| {
                let written = pipeline
                    .process_encode(
                        black_box(&mut near_pcm),
                        black_box(Some(&far_ref)),
                        black_box(&mut out_pkt),
                    )
                    .expect("encode with aec");
                black_box(written);
            },
            BatchSize::SmallInput,
        );
    });
}

fn bench_process_decode(c: &mut Criterion) {
    let mut pipeline = pipeline_10ms_mono_strict();
    let mut near_pcm = make_test_frame(1_000.0, 0.35);
    let mut encoded_pkt = [0_u8; PACKET_BYTES];
    let written = pipeline
        .process_encode(&mut near_pcm, None, &mut encoded_pkt)
        .expect("seed packet");
    assert_eq!(written, PACKET_BYTES);

    let mut out_pcm = [0.0_f32; FRAME_SAMPLES];
    c.bench_function("process_decode_10ms_48k_mono_strict", |b| {
        b.iter_batched(
            || encoded_pkt,
            |mut pkt| {
                let decoded = pipeline
                    .process_decode(
                        black_box(Some(&mut pkt)),
                        black_box(false),
                        black_box(&mut out_pcm),
                    )
                    .expect("decode");
                black_box(decoded);
            },
            BatchSize::SmallInput,
        );
    });
}

fn bench_jitter_histogram_summary(c: &mut Criterion) {
    let mut pipeline = pipeline_10ms_mono_strict();
    let near_template = make_test_frame(1_000.0, 0.35);
    let mut near_pcm = [0.0_f32; FRAME_SAMPLES];
    let mut out_pkt = [0_u8; PACKET_BYTES];

    const HIST_ITERS: usize = 5_000;
    let mut latencies_us = Vec::with_capacity(HIST_ITERS);
    for _ in 0..100 {
        near_pcm.copy_from_slice(&near_template);
        let _ = pipeline.process_encode(&mut near_pcm, None, &mut out_pkt);
    }
    for _ in 0..HIST_ITERS {
        near_pcm.copy_from_slice(&near_template);
        let t0 = Instant::now();
        let _ = pipeline.process_encode(&mut near_pcm, None, &mut out_pkt);
        latencies_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    latencies_us.sort_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| -> f64 {
        let idx = ((latencies_us.len() - 1) as f64 * (p / 100.0)).round() as usize;
        latencies_us[idx.min(latencies_us.len() - 1)]
    };
    let under_200us = latencies_us.iter().filter(|&&v| v < 200.0).count();
    let between_200_500us = latencies_us
        .iter()
        .filter(|&&v| (200.0..500.0).contains(&v))
        .count();
    let between_500_2000us = latencies_us
        .iter()
        .filter(|&&v| (500.0..2000.0).contains(&v))
        .count();
    let over_2000us = latencies_us.iter().filter(|&&v| v >= 2000.0).count();

    eprintln!(
        "RT Jitter Histogram (n={HIST_ITERS}): min={:.2}us p50={:.2}us p99={:.2}us p99.9={:.2}us p99.99={:.2}us max={:.2}us | buckets: <200us={under_200us}, 200-500us={between_200_500us}, 500-2000us={between_500_2000us}, >=2000us={over_2000us}",
        latencies_us[0],
        pct(50.0),
        pct(99.0),
        pct(99.9),
        pct(99.99),
        latencies_us[latencies_us.len() - 1],
    );

    c.bench_function("process_encode_single_frame_instant_overhead", |b| {
        b.iter(|| {
            near_pcm.copy_from_slice(&near_template);
            let t0 = Instant::now();
            let written = pipeline
                .process_encode(&mut near_pcm, None, &mut out_pkt)
                .expect("encode");
            black_box((written, t0.elapsed()));
        });
    });
}

criterion_group!(
    rt_benches,
    bench_process_encode_no_aec,
    bench_process_encode_with_aec,
    bench_process_decode,
    bench_jitter_histogram_summary
);
criterion_main!(rt_benches);
