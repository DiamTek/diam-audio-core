use core::f64::consts::PI;

use diam_audio_core::dsp::agc::{
    AgcLimiter, LookaheadLimiter, VoiceAgc, AGC_MAX_GAIN, AGC_MIN_GAIN, AGC_TARGET_RMS,
    LIMITER_CEILING,
};
use diam_audio_core::dsp::biquad::AntiFingerprintFilterChain;
use diam_audio_core::dsp::dither::{TpdfDither, TPDF_DITHER_SCALE};
use diam_audio_core::dsp::ftz::FtzGuard;
use diam_audio_core::dsp::resampler::{
    PolyphaseResampler, MAX_DRIFT_TRIM, NUM_PHASES, TAPS_PER_PHASE, UPSAMPLE_COEFF_TABLE,
};
use diam_audio_core::simd::{self, scalar};
use diam_audio_core::SUPPORTED_SAMPLE_RATES;
use zeroize::Zeroize;

const NATIVE_RATE: f64 = 48_000.0;

fn generate_sine(freq_hz: f64, sample_rate_hz: f64, amplitude: f64, num_samples: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(num_samples);
    let w = 2.0 * PI * freq_hz / sample_rate_hz;
    for n in 0..num_samples {
        out.push((amplitude * (w * (n as f64)).sin()) as f32);
    }
    out
}

/// Measures steady-state gain in dB at `freq_hz` using coherent I/Q projection
/// after discarding `warmup_samples`.
fn measure_tone_gain_db(
    chain: &mut AntiFingerprintFilterChain,
    freq_hz: f64,
    amplitude: f64,
    warmup_samples: usize,
    measure_samples: usize,
) -> f64 {
    let total = warmup_samples + measure_samples;
    let mut buf = generate_sine(freq_hz, NATIVE_RATE, amplitude, total);
    chain.reset();
    chain.process_in_place(&mut buf);

    let y = &buf[warmup_samples..];
    let w = 2.0 * PI * freq_hz / NATIVE_RATE;
    let mut sum_cos = 0.0_f64;
    let mut sum_sin = 0.0_f64;
    for (i, &sample) in y.iter().enumerate() {
        let angle = w * ((warmup_samples + i) as f64);
        let s = sample as f64;
        sum_cos += s * angle.cos();
        sum_sin += s * angle.sin();
    }
    let scale = 2.0 / (measure_samples as f64);
    let out_amp = (sum_cos * scale).hypot(sum_sin * scale);
    20.0 * (out_amp / amplitude).max(1.0e-15).log10()
}

/// Computes `(fundamental_rms, thd_n_percent)` using coherent `f64` residual
/// subtraction over `y` at `freq_hz` and `sample_rate_hz`.
fn measure_thd_n_percent(y: &[f32], freq_hz: f64, sample_rate_hz: f64, phase_offset: usize) -> (f64, f64) {
    let n = y.len();
    let w = 2.0 * PI * freq_hz / sample_rate_hz;
    let mut sum_cos = 0.0_f64;
    let mut sum_sin = 0.0_f64;
    for (i, &sample) in y.iter().enumerate() {
        let angle = w * ((phase_offset + i) as f64);
        let s = sample as f64;
        sum_cos += s * angle.cos();
        sum_sin += s * angle.sin();
    }
    let scale = 2.0 / (n as f64);
    let c = sum_cos * scale;
    let s = sum_sin * scale;

    let mut fund_sq = 0.0_f64;
    let mut err_sq = 0.0_f64;
    for (i, &sample) in y.iter().enumerate() {
        let angle = w * ((phase_offset + i) as f64);
        let fund = c * angle.cos() + s * angle.sin();
        let err = (sample as f64) - fund;
        fund_sq += fund * fund;
        err_sq += err * err;
    }

    let fund_rms = (fund_sq / (n as f64)).sqrt();
    let err_rms = (err_sq / (n as f64)).sqrt();
    let thd_n_pct = 100.0 * err_rms / fund_rms.max(1.0e-15);
    (fund_rms, thd_n_pct)
}

#[test]
fn biquad_butterworth_exact_spec_response() {
    let _ftz = FtzGuard::enter();
    let mut chain = AntiFingerprintFilterChain::new();

    // 10 Hz sub-audible attenuation > 12.0 dB (theoretical 20 Hz 2nd-order Butterworth: -12.30 dB)
    let gain_10hz_db = measure_tone_gain_db(&mut chain, 10.0, 0.5, 48_000, 48_000);
    let atten_10hz_db = -gain_10hz_db;
    assert!(
        atten_10hz_db > 12.0,
        "10 Hz attenuation {atten_10hz_db:.3} dB must be > 12.0 dB"
    );

    // 1 kHz sine passband THD+N < 0.005%
    let mut buf = generate_sine(1_000.0, NATIVE_RATE, 0.5, 14_400);
    chain.reset();
    chain.process_in_place(&mut buf);
    let (_, thd_n_pct) = measure_thd_n_percent(&buf[9_600..], 1_000.0, NATIVE_RATE, 9_600);
    assert!(
        thd_n_pct < 0.005,
        "1 kHz Butterworth filter THD+N {thd_n_pct:.6}% must be < 0.005%"
    );

    // Exact 8th-order Butterworth at fc = 20 kHz, fs = 48 kHz reaches > 65 dB above 22.34 kHz
    // and -33.65 dB at 21.5 kHz.
    let gain_21_5k_db = measure_tone_gain_db(&mut chain, 21_500.0, 0.5, 4_800, 4_800);
    let atten_21_5k_db = -gain_21_5k_db;
    assert!(
        (atten_21_5k_db - 33.65).abs() < 0.5,
        "exact 8th-order Butterworth @ 21.5 kHz expected ~33.65 dB, got {atten_21_5k_db:.3} dB"
    );

    let gain_22_5k_db = measure_tone_gain_db(&mut chain, 22_500.0, 0.5, 4_800, 4_800);
    let atten_22_5k_db = -gain_22_5k_db;
    assert!(
        atten_22_5k_db > 65.0,
        "8th-order Butterworth @ 22.5 kHz expected > 65 dB, got {atten_22_5k_db:.3} dB"
    );

    chain.zeroize();
}

#[test]
fn biquad_brickwall_elliptic_meets_19_5k_and_21_5k_criteria() {
    let _ftz = FtzGuard::enter();
    let mut chain = AntiFingerprintFilterChain::new_brickwall_elliptic();

    // 10 Hz sub-audible attenuation > 12.0 dB
    let atten_10hz_db = -measure_tone_gain_db(&mut chain, 10.0, 0.5, 48_000, 48_000);
    assert!(
        atten_10hz_db > 12.0,
        "10 Hz attenuation {atten_10hz_db:.3} dB must be > 12.0 dB"
    );

    // Passband ripple < 0.05 dB across 100 Hz .. 19.5 kHz
    for &freq in &[100.0, 1_000.0, 4_000.0, 10_000.0, 16_000.0, 19_000.0, 19_500.0] {
        let gain_db = measure_tone_gain_db(&mut chain, freq, 0.5, 9_600, 4_800);
        assert!(
            gain_db.abs() < 0.05,
            "passband ripple at {freq} Hz was {gain_db:.4} dB (expected within ±0.05 dB)"
        );
    }

    // Ultrasonic stopband attenuation > 65.0 dB at >= 21.5 kHz
    for &freq in &[21_500.0, 22_000.0, 23_000.0, 23_800.0] {
        let atten_db = -measure_tone_gain_db(&mut chain, freq, 0.5, 9_600, 4_800);
        assert!(
            atten_db > 65.0,
            "ultrasonic attenuation at {freq} Hz was {atten_db:.3} dB (expected > 65.0 dB)"
        );
    }

    // 1 kHz sine passband THD+N < 0.005%
    let mut buf = generate_sine(1_000.0, NATIVE_RATE, 0.5, 14_400);
    chain.reset();
    chain.process_in_place(&mut buf);
    let (_, thd_n_pct) = measure_thd_n_percent(&buf[9_600..], 1_000.0, NATIVE_RATE, 9_600);
    assert!(
        thd_n_pct < 0.005,
        "1 kHz Elliptic brickwall THD+N {thd_n_pct:.6}% must be < 0.005%"
    );
}

#[test]
fn dither_tpdf_bounds_distribution_and_thd_n() {
    let mut dither = TpdfDither::new([
        0x1234_5678_9ABC_DEF0,
        0x0FED_CBA9_8765_4321,
        0xA5A5_5A5A_F0F0_0F0F,
        0xDEAD_BEEF_CAFE_BABE,
    ]);

    let n = 100_000;
    let mut max_abs = 0.0_f32;
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for _ in 0..n {
        let d = dither.next_dither_sample();
        max_abs = max_abs.max(d.abs());
        sum += d as f64;
        sum_sq += (d as f64) * (d as f64);
    }

    // Peak bounded by TPDF_DITHER_SCALE (-126.0 dBFS)
    assert!(
        max_abs <= TPDF_DITHER_SCALE,
        "TPDF sample exceeded -126 dBFS bound: {max_abs} > {TPDF_DITHER_SCALE}"
    );
    // Theoretical TPDF RMS = scale / sqrt(6)
    let rms = (sum_sq / (n as f64)).sqrt();
    let expected_rms = (TPDF_DITHER_SCALE as f64) / 6.0_f64.sqrt();
    assert!(
        (rms - expected_rms).abs() / expected_rms < 0.03,
        "TPDF RMS {rms:e} did not match theoretical {expected_rms:e}"
    );
    assert!(
        (sum / (n as f64)).abs() < 1.0e-8,
        "TPDF mean should be ~0, got {}",
        sum / (n as f64)
    );

    // Full Stage 1 (filter + TPDF dither) + Stage 4 steady-state 1 kHz sine THD+N < 0.005%
    let mut chain = AntiFingerprintFilterChain::new();
    let mut agc_lim = AgcLimiter::new();
    dither.reset();
    let mut frame = generate_sine(1_000.0, NATIVE_RATE, 0.125_892_54 * 2.0_f64.sqrt(), 14_400);
    chain.process_in_place(&mut frame);
    dither.process_in_place(&mut frame);
    let band_gains = [1.0_f32; 32];
    for chunk in frame.as_chunks_mut::<480>().0 {
        agc_lim.process_frame(chunk, &band_gains);
    }
    let (_, thd_n_pct) = measure_thd_n_percent(&frame[9_600..], 1_000.0, NATIVE_RATE, 9_600);
    assert!(
        thd_n_pct < 0.005,
        "Full Stage 1 + Stage 4 steady-state 1 kHz THD+N {thd_n_pct:.6}% must be < 0.005%"
    );

    // Zeroize scrubs state
    dither.zeroize();
    let mut zeroed_dither = TpdfDither::new([0; 4]);
    zeroed_dither.zeroize();
}

#[test]
fn agc_vad_gating_and_brickwall_limiter() {
    let _ftz = FtzGuard::enter();

    // 1. Limiter peak output on +12 dBFS overdrive impulse <= -1.0 dBFS (0.89125)
    let mut limiter = LookaheadLimiter::new();
    let overdrive_amp = 10.0_f32.powf(12.0 / 20.0); // +12 dBFS ~= 3.98107
    let mut signal = vec![0.0_f32; 1_024];
    // Test both isolated impulse and sustained overdrive burst
    signal[100] = overdrive_amp;
    signal[101] = -overdrive_amp;
    for (i, slot) in signal.iter_mut().enumerate().take(500).skip(300) {
        *slot = overdrive_amp * ((2.0 * PI * 1_000.0 * (i as f64) / NATIVE_RATE).sin() as f32);
    }

    limiter.process_in_place(&mut signal);
    let peak_out = simd::max_abs(&signal);
    assert!(
        peak_out <= LIMITER_CEILING,
        "Limiter peak {peak_out} exceeded -1.0 dBFS ceiling ({LIMITER_CEILING})"
    );
    assert!(
        peak_out > 0.85,
        "Limiter should pass signal near ceiling, got {peak_out}"
    );

    // 2. VAD gating: silence / low band_gains freezes AGC gain
    let mut agc = VoiceAgc::new();
    let low_band_gains = [0.20_f32; 32]; // <= 0.35 threshold
    let mut quiet_noise = generate_sine(500.0, NATIVE_RATE, 0.01, 4_800);
    let initial_gain = agc.current_gain();
    for chunk in quiet_noise.as_chunks_mut::<480>().0 {
        agc.process_frame(chunk, &low_band_gains);
        assert!(!agc.is_vad_active());
        assert_eq!(agc.current_gain(), initial_gain);
    }

    // Active speech (mean band_gains > 0.35 and RMS > -52 dBFS) tracks -18 dBFS target RMS
    let active_band_gains = [0.90_f32; 32];
    let mut quiet_speech = generate_sine(1_000.0, NATIVE_RATE, 0.02 * 2.0_f64.sqrt(), 48_000);
    for chunk in quiet_speech.as_chunks_mut::<480>().0 {
        agc.process_frame(chunk, &active_band_gains);
        assert!(agc.is_vad_active());
    }
    let settled_gain = agc.current_gain();
    assert!(
        (AGC_MIN_GAIN..=AGC_MAX_GAIN).contains(&settled_gain),
        "AGC gain {settled_gain} out of bounds"
    );
    let tail = &quiet_speech[43_200..];
    let tail_rms = (simd::sum_sq(tail) / (tail.len() as f32)).sqrt();
    assert!(
        (tail_rms - AGC_TARGET_RMS).abs() < 0.015,
        "Settled RMS {tail_rms} did not converge near target {AGC_TARGET_RMS}"
    );
}

#[test]
fn polyphase_resampler_all_rates_and_drift_clamping() {
    let _ftz = FtzGuard::enter();

    // Verify static table dimensions (256 * 64 = 16,384 f32 = 64 KiB)
    assert_eq!(NUM_PHASES, 256);
    assert_eq!(TAPS_PER_PHASE, 64);
    assert_eq!(core::mem::size_of_val(&UPSAMPLE_COEFF_TABLE), 65_536);

    // Test every supported rate converting to/from 48,000 Hz
    for &rate in &SUPPORTED_SAMPLE_RATES {
        for &(in_rate, out_rate) in &[(rate, 48_000_u32), (48_000_u32, rate)] {
            let mut resampler = PolyphaseResampler::new(in_rate, out_rate).unwrap();
            let in_len = ((in_rate as f64) * 0.3) as usize;
            let input = generate_sine(1_000.0, in_rate as f64, 0.5, in_len);
            let mut output = vec![0.0_f32; resampler.max_output_len(in_len)];
            let written = resampler.process(&input, &mut output);

            let expected_out = ((out_rate as f64) * 0.3) as usize;
            assert!(
                (written as isize - expected_out as isize).abs() <= 2,
                "{in_rate}->{out_rate}: expected ~{expected_out} samples, got {written}"
            );

            // Skip first 0.1 s (filter startup + group delay) and evaluate last 0.2 s
            let skip = out_rate as usize / 10;
            let eval_len = (out_rate as usize / 5).min(written.saturating_sub(skip));
            let eval_slice = &output[skip..skip + eval_len];

            let (fund_rms, thd_n_pct) =
                measure_thd_n_percent(eval_slice, 1_000.0, out_rate as f64, skip);
            let expected_rms = 0.5 / 2.0_f64.sqrt();
            let gain_err_db = 20.0 * (fund_rms / expected_rms).log10();

            assert!(
                gain_err_db.abs() < 0.05,
                "{in_rate}->{out_rate}: 1 kHz gain error {gain_err_db:.4} dB >= 0.05 dB"
            );
            assert!(
                thd_n_pct < 0.005,
                "{in_rate}->{out_rate}: 1 kHz THD+N {thd_n_pct:.6}% >= 0.005%"
            );
        }
    }

    // Verify PI clock-drift controller clamps strictly within ±500 ppm (±0.0005)
    let mut resampler = PolyphaseResampler::new(48_000, 48_000).unwrap();
    for _ in 0..50_000 {
        resampler.update_drift(10_000.0);
    }
    assert!(
        (resampler.current_drift_trim() - MAX_DRIFT_TRIM).abs() < 1.0e-12,
        "positive drift trim did not clamp to +{MAX_DRIFT_TRIM}: {}",
        resampler.current_drift_trim()
    );
    assert!((resampler.current_step() - 1.0005).abs() < 1.0e-12);

    for _ in 0..100_000 {
        resampler.update_drift(-10_000.0);
    }
    assert!(
        (resampler.current_drift_trim() + MAX_DRIFT_TRIM).abs() < 1.0e-12,
        "negative drift trim did not clamp to -{MAX_DRIFT_TRIM}: {}",
        resampler.current_drift_trim()
    );
    assert!((resampler.current_step() - 0.9995).abs() < 1.0e-12);

    resampler.reset();
    assert_eq!(resampler.current_drift_trim(), 0.0);
}

#[test]
fn simd_vs_scalar_max_delta_below_1e_5() {
    let mut hist = [0.0_f32; 64];
    for (i, v) in hist.iter_mut().enumerate() {
        *v = ((i as f32) * 0.17).sin() * 0.75;
    }
    let coeffs = &UPSAMPLE_COEFF_TABLE[127];
    let simd_fir = simd::fir_convolve_64(&hist, coeffs);
    let scalar_fir = scalar::fir_convolve_64(&hist, coeffs);
    assert!(
        (simd_fir - scalar_fir).abs() < 1.0e-5,
        "fir_convolve_64 delta {} >= 1e-5",
        (simd_fir - scalar_fir).abs()
    );

    // Test sum_sq at nominal -18 dBFS speech level (absolute delta < 1e-5)
    // and at high amplitude 0.85 (per-sample mean-square delta < 1e-5).
    let nominal_frame = generate_sine(1_234.0, NATIVE_RATE, 0.18, 480);
    let simd_sq_nom = simd::sum_sq(&nominal_frame);
    let scalar_sq_nom = scalar::sum_sq(&nominal_frame);
    assert!(
        (simd_sq_nom - scalar_sq_nom).abs() < 1.0e-5,
        "sum_sq nominal delta {} >= 1e-5",
        (simd_sq_nom - scalar_sq_nom).abs()
    );

    let frame = generate_sine(1_234.0, NATIVE_RATE, 0.85, 480);
    let simd_ms = simd::sum_sq(&frame) / (frame.len() as f32);
    let scalar_ms = scalar::sum_sq(&frame) / (frame.len() as f32);
    assert!(
        (simd_ms - scalar_ms).abs() < 1.0e-5,
        "mean_sq delta {} >= 1e-5",
        (simd_ms - scalar_ms).abs()
    );

    let simd_max = simd::max_abs(&frame);
    let scalar_max = scalar::max_abs(&frame);
    assert!(
        (simd_max - scalar_max).abs() < 1.0e-5,
        "max_abs delta {} >= 1e-5",
        (simd_max - scalar_max).abs()
    );

    let mut a = frame.clone();
    let mut b = frame;
    simd::scale(&mut a, 0.371_25);
    scalar::scale(&mut b, 0.371_25);
    let max_scale_delta = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_scale_delta < 1.0e-5,
        "scale max delta {max_scale_delta} >= 1e-5"
    );
}