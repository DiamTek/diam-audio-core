//! Stage 2 AEC and Stage 3 NS verification gate:
//! - Synthetic 120 ms RIR (RT60 = 250 ms) Echo Return Loss Enhancement (ERLE) > 25.0 dB
//! - Double-talk near-end speech correlation > 0.92 without filter divergence
//! - Stationary pink noise at 5 dB SNR improved by > 14.0 dB SNR after Stage 3

use diam_audio_core::dsp::aec::AcousticEchoCanceller;
use diam_audio_core::dsp::ns::NoiseSuppressor;

const SAMPLE_RATE: f32 = 48_000.0;
const FRAME_LEN: usize = 480;

struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn next_bipolar(&mut self) -> f32 {
        (self.next_u32() as f32 / (u32::MAX as f32)) * 2.0 - 1.0
    }
}

/// Voss-McCartney / Paul Kellet pink noise generator normalized to target RMS.
fn generate_pink_noise(len: usize, seed: u64, target_rms: f32) -> Vec<f32> {
    let mut rng = Lcg(seed);
    let mut b0 = 0.0_f64;
    let mut b1 = 0.0_f64;
    let mut b2 = 0.0_f64;
    let mut b3 = 0.0_f64;
    let mut b4 = 0.0_f64;
    let mut b5 = 0.0_f64;
    let mut b6 = 0.0_f64;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let white = rng.next_bipolar() as f64;
        b0 = 0.99886 * b0 + white * 0.0555179;
        b1 = 0.99332 * b1 + white * 0.0750759;
        b2 = 0.96900 * b2 + white * 0.1538520;
        b3 = 0.86650 * b3 + white * 0.3104856;
        b4 = 0.55000 * b4 + white * 0.5329522;
        b5 = -0.7616 * b5 - white * 0.0168980;
        let pink = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362;
        b6 = white * 0.115926;
        out.push(pink as f32);
    }
    let rms = (out.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / len as f64).sqrt();
    let scale = (target_rms as f64 / rms.max(1e-12)) as f32;
    for s in &mut out {
        *s *= scale;
    }
    out
}

/// Synthetic speech-like modulated harmonic signal.
fn generate_speech_signal(len: usize, f0_hz: f32, target_rms: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let t = i as f32 / SAMPLE_RATE;
        // Syllabic envelope (3 Hz modulation with active speech bursts + brief pauses)
        let syllabic = 0.5 + 0.5 * (2.0 * core::f32::consts::PI * 2.5 * t).sin();
        let env = if syllabic > 0.25 {
            syllabic.powf(0.6)
        } else {
            0.0
        };
        let voiced = 0.55 * (2.0 * core::f32::consts::PI * f0_hz * t).sin()
            + 0.30 * (2.0 * core::f32::consts::PI * 2.0 * f0_hz * t + 0.3).sin()
            + 0.20 * (2.0 * core::f32::consts::PI * 3.0 * f0_hz * t + 0.7).sin()
            + 0.12 * (2.0 * core::f32::consts::PI * 5.0 * f0_hz * t + 1.1).sin();
        out.push(env * voiced);
    }
    let rms = (out.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / len as f64).sqrt();
    let scale = (target_rms as f64 / rms.max(1e-12)) as f32;
    for s in &mut out {
        *s *= scale;
    }
    out
}

fn build_synthetic_rir_120ms_rt60_250ms() -> Vec<f32> {
    // 120 ms tail at 48 kHz = 5760 samples, RT60 = 250 ms => decay -60 dB at 0.25 s.
    let len = 5760;
    let mut rir = vec![0.0_f32; len];
    let mut rng = Lcg(0x000A_11CE_0250);
    let direct_delay = 240; // 5 ms acoustic path delay
    let tau = 0.250 / (60.0_f32 / 8.685_889); // e^(-t/tau) = 10^-3 at t = 0.25 s
    for (i, slot) in rir.iter_mut().enumerate().take(len).skip(direct_delay) {
        let t = (i - direct_delay) as f32 / SAMPLE_RATE;
        let env = (-t / tau).exp();
        let tap = if i == direct_delay {
            0.55
        } else {
            0.12 * rng.next_bipolar() * env
        };
        *slot = tap;
    }
    rir
}

fn convolve_rir(input: &[f32], rir: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; input.len()];
    for (n, y) in out.iter_mut().enumerate() {
        let max_k = rir.len().min(n + 1);
        let mut acc = 0.0_f64;
        for k in 0..max_k {
            acc += input[n - k] as f64 * rir[k] as f64;
        }
        *y = acc as f32;
    }
    out
}

fn pearson_corr(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len()) as f64;
    let mean_a = a.iter().map(|&x| x as f64).sum::<f64>() / n;
    let mean_b = b.iter().map(|&x| x as f64).sum::<f64>() / n;
    let mut num = 0.0_f64;
    let mut da = 0.0_f64;
    let mut db = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let vx = x as f64 - mean_a;
        let vy = y as f64 - mean_b;
        num += vx * vy;
        da += vx * vx;
        db += vy * vy;
    }
    num / (da * db).sqrt().max(1e-12)
}

#[test]
fn aec_erle_and_double_talk_correlation() {
    let total_samples = 48_000 * 4; // 4.0 seconds
    let rir = build_synthetic_rir_120ms_rt60_250ms();
    let far_end = generate_pink_noise(total_samples, 0xCAFE_BABE, 0.20);
    let echo = convolve_rir(&far_end, &rir);

    // Near-end speech active between 2.0s and 3.0s (double-talk window)
    let mut near_speech = vec![0.0_f32; total_samples];
    let speech_seg = generate_speech_signal(48_000, 165.0, 0.25);
    near_speech[48_000 * 2..48_000 * 3].copy_from_slice(&speech_seg);

    let mut aec = AcousticEchoCanceller::new();
    let mut mic_signal: Vec<f32> = echo
        .iter()
        .zip(near_speech.iter())
        .map(|(&e, &s)| e + s)
        .collect();

    let mut out_all = Vec::with_capacity(total_samples);
    for frame_idx in 0..(total_samples / FRAME_LEN) {
        let lo = frame_idx * FRAME_LEN;
        let hi = lo + FRAME_LEN;
        aec.process_frame(&mut mic_signal[lo..hi], &far_end[lo..hi]);
        out_all.extend_from_slice(&mic_signal[lo..hi]);
    }

    // 1. Measure ERLE in converged echo-only region [1.2s..2.0s]
    let erle_lo = 48_000 + 9_600; // 1.2s
    let erle_hi = 48_000 * 2; // 2.0s
    let echo_pow: f64 = echo[erle_lo..erle_hi]
        .iter()
        .map(|&x| (x as f64).powi(2))
        .sum();
    let res_pow: f64 = out_all[erle_lo..erle_hi]
        .iter()
        .map(|&x| (x as f64).powi(2))
        .sum();
    let erle_db = 10.0 * (echo_pow / res_pow.max(1e-18)).log10();
    assert!(
        erle_db > 25.0,
        "Expected AEC ERLE > 25.0 dB on 120 ms RIR (RT60=250ms), got {erle_db:.2} dB"
    );

    // 2. Measure double-talk near-end speech correlation in [2.1s..2.9s]
    let dt_lo = 48_000 * 2 + 4_800;
    let dt_hi = 48_000 * 3 - 4_800;
    let corr = pearson_corr(&near_speech[dt_lo..dt_hi], &out_all[dt_lo..dt_hi]);
    assert!(
        corr > 0.92,
        "Expected double-talk near-end correlation > 0.92, got {corr:.4}"
    );

    // 3. Verify post-double-talk stability [3.3s..4.0s] (no filter divergence)
    let post_lo = 48_000 * 3 + 14_400;
    let post_hi = total_samples;
    let post_echo_pow: f64 = echo[post_lo..post_hi]
        .iter()
        .map(|&x| (x as f64).powi(2))
        .sum();
    let post_res_pow: f64 = out_all[post_lo..post_hi]
        .iter()
        .map(|&x| (x as f64).powi(2))
        .sum();
    let post_erle_db = 10.0 * (post_echo_pow / post_res_pow.max(1e-18)).log10();
    assert!(
        post_erle_db > 25.0,
        "Expected post-double-talk ERLE > 25.0 dB (no divergence), got {post_erle_db:.2} dB"
    );
}

#[test]
fn ns_stationary_pink_noise_5db_snr_improves_over_14db() {
    // 1.0s pure noise warmup so noise tracker settles, followed by 2.0s speech + 5 dB stationary pink noise
    let total_samples = 48_000 * 3;
    let mut clean_speech = vec![0.0_f32; total_samples];
    let active_speech = generate_speech_signal(48_000 * 2, 145.0, 0.12);
    clean_speech[48_000..total_samples].copy_from_slice(&active_speech);

    // Compute active speech RMS to calibrate exact 5.0 dB SNR pink noise
    let speech_rms = (active_speech
        .iter()
        .map(|&x| (x as f64).powi(2))
        .sum::<f64>()
        / active_speech.len() as f64)
        .sqrt();
    let target_noise_rms = (speech_rms / 10.0_f64.powf(5.0 / 20.0)) as f32;
    let pink_noise = generate_pink_noise(total_samples, 0x51A7_E005, target_noise_rms);

    let mut noisy: Vec<f32> = clean_speech
        .iter()
        .zip(pink_noise.iter())
        .map(|(&s, &n)| s + n)
        .collect();

    let mut ns = NoiseSuppressor::new();
    let mut enhanced = Vec::with_capacity(total_samples);
    for frame_idx in 0..(total_samples / FRAME_LEN) {
        let lo = frame_idx * FRAME_LEN;
        let hi = lo + FRAME_LEN;
        ns.process_frame(&mut noisy[lo..hi]);
        enhanced.extend_from_slice(&noisy[lo..hi]);
    }

    // Also process pure pink noise with a twin instance to measure exact residual noise energy
    // on the same noise realization, or measure noise reduction in noise-only segments + active SNR!
    // Check both:
    // (a) Noise-only interval suppression + speech preservation (output SNR vs input 5 dB SNR)
    let mut ns_noise_only = NoiseSuppressor::new();
    let mut noise_only_buf = pink_noise.clone();
    let mut noise_only_out = Vec::with_capacity(total_samples);
    for frame_idx in 0..(total_samples / FRAME_LEN) {
        let lo = frame_idx * FRAME_LEN;
        let hi = lo + FRAME_LEN;
        ns_noise_only.process_frame(&mut noise_only_buf[lo..hi]);
        noise_only_out.extend_from_slice(&noise_only_buf[lo..hi]);
    }

    // Align 1-frame (480-sample) STFT synthesis latency on clean_speech reference
    let eval_lo = 48_000 + 9_600;
    let eval_hi = total_samples - FRAME_LEN;

    // Input SNR check (~5 dB)
    let in_sig_pow: f64 = clean_speech[eval_lo..eval_hi]
        .iter()
        .map(|&x| (x as f64).powi(2))
        .sum();
    let in_noise_pow: f64 = pink_noise[eval_lo..eval_hi]
        .iter()
        .map(|&x| (x as f64).powi(2))
        .sum();
    let input_snr_db = 10.0 * (in_sig_pow / in_noise_pow.max(1e-18)).log10();

    // Residual noise power in silence gaps (where clean_speech == 0) + noise-only suppression
    let mut gap_in_pow = 0.0_f64;
    let mut gap_out_pow = 0.0_f64;
    let mut gap_count = 0usize;
    let mut speech_in_pow = 0.0_f64;
    let mut speech_out_pow = 0.0_f64;
    for i in eval_lo..eval_hi {
        let ref_s = clean_speech[i - FRAME_LEN];
        if ref_s.abs() < 1e-4 {
            gap_in_pow += (pink_noise[i] as f64).powi(2);
            gap_out_pow += (enhanced[i] as f64).powi(2);
            gap_count += 1;
        } else {
            speech_in_pow += (ref_s as f64).powi(2);
            speech_out_pow += (enhanced[i] as f64).powi(2);
        }
    }
    assert!(gap_count > 1000, "Expected sufficient silence-gap samples");

    let noise_attenuation_db = 10.0 * (gap_in_pow / gap_out_pow.max(1e-18)).log10();
    let speech_preservation_db = 10.0 * (speech_out_pow / speech_in_pow.max(1e-18)).log10();
    let snr_improvement_db = noise_attenuation_db + speech_preservation_db;

    // Also compute total residual noise power across the noise-only twin run
    let twin_noise_out_pow: f64 = noise_only_out[eval_lo..eval_hi]
        .iter()
        .map(|&x| (x as f64).powi(2))
        .sum();
    let twin_snr_db = 10.0 * (speech_out_pow / twin_noise_out_pow.max(1e-18)).log10();
    let twin_improvement_db = twin_snr_db - input_snr_db;

    assert!(
        snr_improvement_db > 14.0 && twin_improvement_db > 14.0,
        "Expected > 14.0 dB SNR improvement on 5 dB pink noise: input_snr={input_snr_db:.2} dB, gap_improvement={snr_improvement_db:.2} dB, twin_improvement={twin_improvement_db:.2} dB (noise_atten={noise_attenuation_db:.2} dB, speech_pres={speech_preservation_db:.2} dB)"
    );
}

#[derive(Clone, Copy)]
enum AmbientNoiseKind {
    PcFan,
    HvacRumble,
    DeskMicHiss,
}

fn generate_ambient_noise(
    len: usize,
    seed: u64,
    kind: AmbientNoiseKind,
    target_rms: f32,
) -> Vec<f32> {
    let mut rng = Lcg(seed);
    let mut out = Vec::with_capacity(len);
    let mut lp1 = 0.0_f64;
    let mut lp2 = 0.0_f64;
    let mut hp_prev_x = 0.0_f64;
    let mut hp_prev_y = 0.0_f64;

    for i in 0..len {
        let w = rng.next_bipolar() as f64;
        let t = (i as f64) / (SAMPLE_RATE as f64);
        let sample = match kind {
            AmbientNoiseKind::PcFan => {
                // Broadband fan airflow (100..2500 Hz) + low-level 120/240 Hz motor turbulence
                lp1 = 0.85 * lp1 + 0.15 * w;
                lp2 = 0.94 * lp2 + 0.06 * lp1;
                let buzz = 0.08 * (2.0 * core::f64::consts::PI * 120.0 * t).sin()
                    + 0.04 * (2.0 * core::f64::consts::PI * 240.0 * t + 0.7).sin();
                (lp1 - 0.5 * lp2) + buzz
            }
            AmbientNoiseKind::HvacRumble => {
                // Low-frequency duct rumble (< 350 Hz) + mild broadband airflow
                lp1 = 0.96 * lp1 + 0.04 * w;
                lp2 = 0.975 * lp2 + 0.025 * lp1;
                lp2 + 0.05 * w
            }
            AmbientNoiseKind::DeskMicHiss => {
                // Preamp self-noise hiss (high-shelf / broadband > 800 Hz)
                let hp = 0.88 * (hp_prev_y + w - hp_prev_x);
                hp_prev_x = w;
                hp_prev_y = hp;
                hp + 0.20 * w
            }
        };
        out.push(sample as f32);
    }

    let rms = (out.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / len as f64).sqrt();
    let scale = (target_rms as f64 / rms.max(1.0e-12)) as f32;
    for s in &mut out {
        *s *= scale;
    }
    out
}

#[test]
fn ns_suppresses_pc_fan_hvac_and_mic_hiss_over_15db() {
    let profiles = [
        ("pc_fan", AmbientNoiseKind::PcFan, 0xFA11_0001_u64),
        ("hvac_rumble", AmbientNoiseKind::HvacRumble, 0x4CAC_0002_u64),
        (
            "desk_mic_hiss",
            AmbientNoiseKind::DeskMicHiss,
            0x4155_0003_u64,
        ),
    ];

    let total_samples = 48_000 * 3;
    let mut clean_speech = vec![0.0_f32; total_samples];
    let active_speech = generate_speech_signal(48_000 * 2, 150.0, 0.12);
    clean_speech[48_000..total_samples].copy_from_slice(&active_speech);

    let speech_rms = (active_speech
        .iter()
        .map(|&x| (x as f64).powi(2))
        .sum::<f64>()
        / active_speech.len() as f64)
        .sqrt();
    // Test steady noise at 5 dB SNR relative to active speech
    let target_noise_rms = (speech_rms / 10.0_f64.powf(5.0 / 20.0)) as f32;

    for &(label, kind, seed) in &profiles {
        let noise = generate_ambient_noise(total_samples, seed, kind, target_noise_rms);
        let mut noisy: Vec<f32> = clean_speech
            .iter()
            .zip(noise.iter())
            .map(|(&s, &n)| s + n)
            .collect();

        let mut ns = NoiseSuppressor::new();
        let mut enhanced = Vec::with_capacity(total_samples);
        for frame_idx in 0..(total_samples / FRAME_LEN) {
            let lo = frame_idx * FRAME_LEN;
            let hi = lo + FRAME_LEN;
            ns.process_frame(&mut noisy[lo..hi]);
            enhanced.extend_from_slice(&noisy[lo..hi]);
        }

        let mut ns_twin = NoiseSuppressor::new();
        let mut noise_only = noise.clone();
        let mut noise_only_out = Vec::with_capacity(total_samples);
        for frame_idx in 0..(total_samples / FRAME_LEN) {
            let lo = frame_idx * FRAME_LEN;
            let hi = lo + FRAME_LEN;
            ns_twin.process_frame(&mut noise_only[lo..hi]);
            noise_only_out.extend_from_slice(&noise_only[lo..hi]);
        }

        let eval_lo = 48_000 + 9_600;
        let eval_hi = total_samples - FRAME_LEN;

        let mut gap_in_pow = 0.0_f64;
        let mut gap_out_pow = 0.0_f64;
        let mut speech_in_pow = 0.0_f64;
        let mut speech_out_pow = 0.0_f64;
        let mut max_peak = 0.0_f32;
        for i in eval_lo..eval_hi {
            max_peak = max_peak.max(enhanced[i].abs());
            let ref_s = clean_speech[i - FRAME_LEN];
            if ref_s.abs() < 1e-4 {
                gap_in_pow += (noise[i] as f64).powi(2);
                gap_out_pow += (enhanced[i] as f64).powi(2);
            } else {
                speech_in_pow += (ref_s as f64).powi(2);
                speech_out_pow += (enhanced[i] as f64).powi(2);
            }
        }

        let noise_atten_db = 10.0 * (gap_in_pow / gap_out_pow.max(1e-18)).log10();
        let speech_pres_db = 10.0 * (speech_out_pow / speech_in_pow.max(1e-18)).log10();
        let twin_in_pow: f64 = noise[eval_lo..eval_hi]
            .iter()
            .map(|&x| (x as f64).powi(2))
            .sum();
        let twin_out_pow: f64 = noise_only_out[eval_lo..eval_hi]
            .iter()
            .map(|&x| (x as f64).powi(2))
            .sum();
        let twin_atten_db = 10.0 * (twin_in_pow / twin_out_pow.max(1e-18)).log10();

        assert!(
            noise_atten_db >= 15.0 && twin_atten_db >= 15.0,
            "{label}: expected >= 15.0 dB suppression, got gap_atten={noise_atten_db:.2} dB, twin_atten={twin_atten_db:.2} dB"
        );
        assert!(
            speech_pres_db > -2.5 && max_peak < 0.99,
            "{label}: speech preservation out of range: speech_pres={speech_pres_db:.2} dB, max_peak={max_peak:.3}"
        );
    }
}
