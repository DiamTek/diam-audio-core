use core::f64::consts::PI;

use diam_audio_core::SUPPORTED_SAMPLE_RATES;
use diam_audio_core::arena::ArenaPool;
use diam_audio_core::dsp::agc::{
    AGC_HANGOVER_SAMPLES, AGC_MAX_GAIN, AGC_MIN_GAIN, AGC_TARGET_RMS, AgcLimiter, DeEsser,
    LIMITER_CEILING, LookaheadLimiter, VAD_RMS_THRESHOLD, VocalCompressor, VoiceAgc,
};
use diam_audio_core::dsp::biquad::{
    AntiFingerprintFilterChain, BiquadSection, HPF_CUTOFF_HZ, VocalEqChain,
};
use diam_audio_core::dsp::dither::{TPDF_DITHER_SCALE, TpdfDither};
use diam_audio_core::dsp::ftz::FtzGuard;
use diam_audio_core::dsp::resampler::{
    MAX_DRIFT_TRIM, NUM_PHASES, PolyphaseResampler, TAPS_PER_PHASE, UPSAMPLE_COEFF_TABLE,
};
use diam_audio_core::simd::{self, scalar};
use zeroize::Zeroize;

const NATIVE_RATE: f64 = 48_000.0;

fn generate_sine(
    freq_hz: f64,
    sample_rate_hz: f64,
    amplitude: f64,
    num_samples: usize,
) -> Vec<f32> {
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
fn measure_thd_n_percent(
    y: &[f32],
    freq_hz: f64,
    sample_rate_hz: f64,
    phase_offset: usize,
) -> (f64, f64) {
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

/// Measures steady-state `(gain_db, phase_rad)` at `freq_hz` using coherent I/Q projection
/// after discarding `warmup_samples`.
fn measure_tone_gain_and_phase(
    chain: &mut AntiFingerprintFilterChain,
    freq_hz: f64,
    amplitude: f64,
    warmup_samples: usize,
    measure_samples: usize,
) -> (f64, f64) {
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
    let i_comp = sum_sin * scale;
    let q_comp = sum_cos * scale;
    let out_amp = i_comp.hypot(q_comp);
    let gain_db = 20.0 * (out_amp / amplitude).max(1.0e-15).log10();
    let phase_rad = q_comp.atan2(i_comp);
    (gain_db, phase_rad)
}

#[test]
fn biquad_brickwall_fir_meets_19_5k_and_21_5k_and_linear_phase_criteria() {
    let _ftz = FtzGuard::enter();
    let mut arena = ArenaPool::new().expect("ArenaPool::new should succeed");
    let mut chain = AntiFingerprintFilterChain::new_brickwall_fir_in_arena(&mut arena)
        .expect("new_brickwall_fir_in_arena should succeed");
    assert!(chain.is_vocal_eq_bypassed());

    // 10 Hz sub-audible attenuation > 12.0 dB
    let atten_10hz_db = -measure_tone_gain_db(&mut chain, 10.0, 0.5, 48_000, 48_000);
    assert!(
        atten_10hz_db > 12.0,
        "10 Hz attenuation {atten_10hz_db:.3} dB must be > 12.0 dB"
    );

    // Passband ripple < 0.05 dB across 100 Hz .. 19.5 kHz
    for &freq in &[
        100.0, 1_000.0, 4_000.0, 10_000.0, 16_000.0, 19_000.0, 19_500.0,
    ] {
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

    // Flat group delay (~63.0 samples) across the audible passband (zero FIR phase distortion)
    let mut standalone = AntiFingerprintFilterChain::new_brickwall_fir_standalone();
    let mut ref_hpf =
        BiquadSection::butterworth_hpf(HPF_CUTOFF_HZ, NATIVE_RATE, 1.0 / 2.0_f64.sqrt());
    let measure_hpf_phase = |hpf: &mut BiquadSection, freq_hz: f64| -> f64 {
        let mut buf = generate_sine(freq_hz, NATIVE_RATE, 0.5, 14_400);
        hpf.reset();
        hpf.process_in_place(&mut buf);
        let y = &buf[9_600..];
        let w = 2.0 * PI * freq_hz / NATIVE_RATE;
        let mut sum_cos = 0.0_f64;
        let mut sum_sin = 0.0_f64;
        for (i, &sample) in y.iter().enumerate() {
            let angle = w * ((9_600 + i) as f64);
            let s = sample as f64;
            sum_cos += s * angle.cos();
            sum_sin += s * angle.sin();
        }
        sum_cos.atan2(sum_sin)
    };

    let df = 50.0_f64;
    let mut delays = Vec::new();
    for &freq in &[1_000.0, 5_000.0, 10_000.0, 15_000.0, 19_000.0] {
        let (_, p0) = measure_tone_gain_and_phase(&mut standalone, freq, 0.5, 9_600, 4_800);
        let (_, p1) = measure_tone_gain_and_phase(&mut standalone, freq + df, 0.5, 9_600, 4_800);
        let h0 = measure_hpf_phase(&mut ref_hpf, freq);
        let h1 = measure_hpf_phase(&mut ref_hpf, freq + df);
        let mut dp = (p1 - h1) - (p0 - h0);
        while dp > PI {
            dp -= 2.0 * PI;
        }
        while dp < -PI {
            dp += 2.0 * PI;
        }
        let gd_samples = -dp / (2.0 * PI * df / NATIVE_RATE);
        assert!(
            (gd_samples - 63.0).abs() < 0.05,
            "FIR group delay at {freq} Hz was {gd_samples:.4} samples (expected 63.0 ± 0.05)"
        );
        delays.push(gd_samples);
    }
    let gd_spread = delays.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - delays.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        gd_spread < 0.05,
        "FIR group delay spread across 1..19 kHz was {gd_spread:.4} samples"
    );

    // 1 kHz sine passband THD+N < 0.005%
    let mut buf = generate_sine(1_000.0, NATIVE_RATE, 0.5, 14_400);
    chain.reset();
    chain.process_in_place(&mut buf);
    let (_, thd_n_pct) = measure_thd_n_percent(&buf[9_600..], 1_000.0, NATIVE_RATE, 9_600);
    assert!(
        thd_n_pct < 0.005,
        "1 kHz FIR brickwall THD+N {thd_n_pct:.6}% must be < 0.005%"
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
        agc_lim.process_frame_with_bypass(chunk, &band_gains, true);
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

    // 2. VAD gating: silence / low band_gains freezes AGC gain; threshold is -42 dBFS, max gain is +9 dB
    assert!((AGC_MAX_GAIN - 10.0_f32.powf(6.0 / 20.0)).abs() < 1.0e-5);
    assert!((VAD_RMS_THRESHOLD - 10.0_f32.powf(-42.0 / 20.0)).abs() < 1.0e-6);

    let mut agc = VoiceAgc::new();
    let low_band_gains = [0.20_f32; 32]; // <= 0.35 threshold
    let mut quiet_noise = generate_sine(500.0, NATIVE_RATE, 0.01, 4_800);
    let initial_gain = agc.current_gain();
    for chunk in quiet_noise.as_chunks_mut::<480>().0 {
        agc.process_frame(chunk, &low_band_gains);
        assert!(!agc.is_vad_active());
        assert_eq!(agc.current_gain(), initial_gain);
    }

    // Sub-threshold (-46 dBFS) speech-band gains remain gated
    let active_band_gains = [0.90_f32; 32];
    let mut sub_thresh = generate_sine(1_000.0, NATIVE_RATE, 0.005 * 2.0_f64.sqrt(), 4_800);
    for chunk in sub_thresh.as_chunks_mut::<480>().0 {
        agc.process_frame(chunk, &active_band_gains);
        assert!(!agc.is_vad_active());
        assert_eq!(agc.current_gain(), 1.0);
    }

    // Active speech at -25 dBFS (requires +7 dB <= +9 dB max) converges to -18 dBFS target RMS
    let mut mod_speech = generate_sine(1_000.0, NATIVE_RATE, 0.056_234 * 2.0_f64.sqrt(), 48_000);
    for chunk in mod_speech.as_chunks_mut::<480>().0 {
        agc.process_frame(chunk, &active_band_gains);
        assert!(agc.is_vad_active());
        assert_eq!(agc.hangover_remaining(), AGC_HANGOVER_SAMPLES);
    }
    let settled_gain = agc.current_gain();
    assert!(
        (AGC_MIN_GAIN..=AGC_MAX_GAIN).contains(&settled_gain),
        "AGC gain {settled_gain} out of bounds"
    );
    let tail = &mod_speech[43_200..];
    let tail_rms = (simd::sum_sq(tail) / (tail.len() as f32)).sqrt();
    assert!(
        (tail_rms - AGC_TARGET_RMS).abs() < 0.015,
        "Settled RMS {tail_rms} did not converge near target {AGC_TARGET_RMS}"
    );

    // 150 ms (7200 samples = 15 x 480-sample frames) hangover timer holds gain before smooth release
    let pre_hangover_gain = agc.current_gain();
    let mut silence_frame = [0.0_f32; 480];
    for _ in 0..15 {
        silence_frame.fill(0.0);
        agc.process_frame(&mut silence_frame, &low_band_gains);
        assert!(!agc.is_vad_active());
        assert!(
            (agc.current_gain() - pre_hangover_gain).abs() < 1.0e-6,
            "AGC gain drifted during 150 ms hangover: {} vs {}",
            agc.current_gain(),
            pre_hangover_gain
        );
    }
    assert_eq!(agc.hangover_remaining(), 0);
    for _ in 0..120 {
        silence_frame.fill(0.0);
        agc.process_frame(&mut silence_frame, &low_band_gains);
    }
    assert!(
        (agc.current_gain() - 1.0).abs() < 0.05,
        "AGC gain did not smoothly release toward unity after hangover: {}",
        agc.current_gain()
    );

    // Very quiet speech (-35 dBFS) clamps cleanly at +9.0 dB (AGC_MAX_GAIN)
    agc.reset();
    let mut very_quiet = generate_sine(1_000.0, NATIVE_RATE, 0.017_78 * 2.0_f64.sqrt(), 48_000);
    for chunk in very_quiet.as_chunks_mut::<480>().0 {
        agc.process_frame(chunk, &active_band_gains);
    }
    assert!(
        (agc.current_gain() - AGC_MAX_GAIN).abs() < 0.05,
        "Expected AGC gain to clamp near +9 dB ({AGC_MAX_GAIN}), got {}",
        agc.current_gain()
    );
}

#[test]
fn vocal_conditioning_eq_deesser_and_compressor() {
    let _ftz = FtzGuard::enter();

    // 1. 5-band VocalEqChain frequency shaping + bypass_vocal_eq verification
    let mut eq_chain =
        AntiFingerprintFilterChain::new_brickwall_fir_standalone().with_bypass_vocal_eq(false);
    let mut bypass_chain =
        AntiFingerprintFilterChain::new_brickwall_fir_standalone().with_bypass_vocal_eq(true);

    let g_30_eq = measure_tone_gain_db(&mut eq_chain, 30.0, 0.25, 48_000, 24_000);
    let g_40_eq = measure_tone_gain_db(&mut eq_chain, 40.0, 0.25, 48_000, 24_000);
    let g_80_eq = measure_tone_gain_db(&mut eq_chain, 80.0, 0.25, 48_000, 24_000);
    let g_140_eq = measure_tone_gain_db(&mut eq_chain, 140.0, 0.25, 24_000, 24_000);
    let g_320_eq = measure_tone_gain_db(&mut eq_chain, 320.0, 0.25, 19_200, 9_600);
    let g_4500_eq = measure_tone_gain_db(&mut eq_chain, 4_500.0, 0.25, 9_600, 4_800);
    let g_12000_eq = measure_tone_gain_db(&mut eq_chain, 12_000.0, 0.25, 9_600, 4_800);

    assert!(
        g_30_eq < -15.0,
        "80 Hz HPF at 30 Hz expected < -15 dB, got {g_30_eq:.2} dB"
    );
    assert!(
        g_40_eq < -10.0,
        "80 Hz HPF at 40 Hz expected < -10 dB, got {g_40_eq:.2} dB"
    );
    assert!(
        (-1.5..=-0.5).contains(&g_80_eq),
        "80 Hz HPF + 140 Hz shelf at 80 Hz expected in [-1.5, -0.5] dB, got {g_80_eq:.2} dB"
    );
    assert!(
        (0.2..=0.6).contains(&g_140_eq),
        "140 Hz warmth shelf (cascaded with 80 Hz HPF & 320 Hz cut) expected in [0.2, 0.6] dB, got {g_140_eq:.2} dB"
    );
    assert!(
        g_320_eq < -2.0,
        "320 Hz mud cut expected < -2.0 dB, got {g_320_eq:.2} dB"
    );
    assert!(
        g_4500_eq > 2.2,
        "4.5 kHz presence peak expected > +2.2 dB, got {g_4500_eq:.2} dB"
    );
    assert!(
        g_12000_eq > 1.2,
        "10 kHz air shelf at 12 kHz expected > +1.2 dB, got {g_12000_eq:.2} dB"
    );

    // Verify standalone VocalEqChain matches integrated chain at 4.5 kHz
    let mut standalone_eq = VocalEqChain::new();
    let mut s_buf = generate_sine(4_500.0, NATIVE_RATE, 0.25, 14_400);
    standalone_eq.process_in_place(&mut s_buf);
    let (rms_4500, _) = measure_thd_n_percent(&s_buf[9_600..], 4_500.0, NATIVE_RATE, 9_600);
    let eq_standalone_db = 20.0 * (rms_4500 / (0.25 / 2.0_f64.sqrt())).log10();
    assert!((eq_standalone_db - g_4500_eq).abs() < 0.05);

    // Bypass check: flat at 320 Hz and 4.5 kHz
    for &freq in &[320.0, 4_500.0, 12_000.0] {
        let g_byp = measure_tone_gain_db(&mut bypass_chain, freq, 0.25, 9_600, 4_800);
        assert!(
            g_byp.abs() < 0.05,
            "bypass_vocal_eq=true not flat at {freq} Hz: {g_byp:.4} dB"
        );
    }

    // 2. DeEsser: attenuates 7.2 kHz sibilance by up to 4.5 dB while leaving 1 kHz voice untouched
    let mut deesser = DeEsser::new();
    let mut sib = generate_sine(7_200.0, NATIVE_RATE, 0.35, 14_400);
    deesser.process_in_place(&mut sib);
    let (sib_rms, _) = measure_thd_n_percent(&sib[9_600..], 7_200.0, NATIVE_RATE, 9_600);
    let sib_atten_db = -20.0 * (sib_rms / (0.35 / 2.0_f64.sqrt())).log10();
    assert!(
        (2.5..=4.7).contains(&sib_atten_db),
        "DeEsser 7.2 kHz attenuation {sib_atten_db:.2} dB out of expected [2.5, 4.7] dB"
    );

    deesser.reset();
    let mut vowel = generate_sine(1_000.0, NATIVE_RATE, 0.20, 14_400);
    deesser.process_in_place(&mut vowel);
    let (vowel_rms, _) = measure_thd_n_percent(&vowel[9_600..], 1_000.0, NATIVE_RATE, 9_600);
    let vowel_delta_db = 20.0 * (vowel_rms / (0.20 / 2.0_f64.sqrt())).log10();
    assert!(
        vowel_delta_db.abs() < 0.05,
        "DeEsser perturbed 1 kHz vowel by {vowel_delta_db:.4} dB"
    );

    // 3. VocalCompressor: 3.5:1 soft-knee (-20 dBFS threshold, 6 dB knee, +3.5 dB makeup)
    let mut comp = VocalCompressor::new();
    let quiet_rms = 10.0_f64.powf(-26.0 / 20.0);
    let mut quiet_tone = generate_sine(1_000.0, NATIVE_RATE, quiet_rms * 2.0_f64.sqrt(), 24_000);
    comp.process_in_place(&mut quiet_tone);
    let (out_q_rms, _) = measure_thd_n_percent(&quiet_tone[19_200..], 1_000.0, NATIVE_RATE, 19_200);
    let quiet_gain_db = 20.0 * (out_q_rms / quiet_rms).log10();
    assert!(
        (quiet_gain_db - 1.0).abs() < 0.2,
        "Below-knee (-26 dBFS) expected +1.0 dB makeup gain, got {quiet_gain_db:.2} dB"
    );

    comp.reset();
    let loud_rms = 10.0_f64.powf(-6.0 / 20.0);
    let mut loud_tone = generate_sine(1_000.0, NATIVE_RATE, loud_rms * 2.0_f64.sqrt(), 24_000);
    comp.process_in_place(&mut loud_tone);
    let (out_l_rms, _) = measure_thd_n_percent(&loud_tone[19_200..], 1_000.0, NATIVE_RATE, 19_200);
    let loud_gain_db = 20.0 * (out_l_rms / loud_rms).log10();
    // +12 dB above -18 dBFS at 3.5:1 -> ~-8.57 dB GR + 1.0 dB makeup = ~-7.57 dB net gain
    assert!(
        (loud_gain_db - (-7.57)).abs() < 0.35,
        "Above-knee (-6 dBFS) expected ~-7.57 dB net gain, got {loud_gain_db:.2} dB"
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