#![no_main]

use core::ptr;

use diam_audio_codec::framing::ConstantSizePadder;
use diam_audio_core::{DiamPipeline, PipelineConfig};
use diamaudio::{
    DIAM_AUDIO_ABI_VERSION, DiamPipeline as FfiPipeline, DiamStatus, diam_pipeline_create,
    diam_pipeline_destroy, diam_pipeline_process_decode,
};
use libfuzzer_sys::fuzz_target;

const FIXED_PACKET_CHOICES: [u32; 8] = [0, 8, 60, 80, 120, 160, 240, 320];
const BITRATE_CHOICES: [u32; 4] = [24_000, 32_000, 48_000, 64_000];
const SAMPLE_RATE_CHOICES: [u32; 2] = [48_000, 44_100];

fuzz_target!(|data: &[u8]| {
    let ctrl = data.first().copied().unwrap_or(0);
    let extra = data.get(1).copied().unwrap_or(0);
    let payload = if data.len() >= 2 { &data[2..] } else { &[] };

    let frame_ms = if (ctrl & 0x01) != 0 { 20 } else { 10 };
    let channels = if (ctrl & 0x02) != 0 { 2 } else { 1 };
    let privacy_strict = (ctrl & 0x04) != 0;
    let scrub_input_packet = (ctrl & 0x08) != 0;

    let raw_fixed = FIXED_PACKET_CHOICES[((ctrl >> 4) & 0x07) as usize];
    let fixed_packet_bytes = if privacy_strict && raw_fixed == 0 {
        80
    } else {
        raw_fixed
    };
    let bitrate_bps = BITRATE_CHOICES[(extra & 0x03) as usize];
    let input_sample_rate = SAMPLE_RATE_CHOICES[((extra >> 2) & 0x01) as usize];
    let run_followup_plc = (extra & 0x80) != 0;

    // 1) Direct RFC 6716 framing and depadding check.
    if let Ok((toc, depadded)) = ConstantSizePadder::unframe_and_depad(payload) {
        assert!(toc.frame_ms().is_ok());
        assert!(depadded.len() <= payload.len());
    }

    // 2) Hammer DiamPipeline::process_decode in diam-audio-core.
    let cfg = PipelineConfig {
        input_sample_rate,
        channels,
        frame_ms,
        bitrate_bps,
        fixed_packet_bytes,
        privacy_strict,
        bypass_vocal_eq: false,
    };
    let mut core_pipeline = match DiamPipeline::new(cfg) {
        Ok(p) => p,
        Err(_) => return,
    };

    let expected_samples = cfg.io_samples_per_channel() * (cfg.channels as usize);
    let mut core_out = vec![0.0_f32; expected_samples];
    let mut core_pkt = payload.to_vec();

    let core_res = if payload.is_empty() {
        core_pipeline.process_decode(None, scrub_input_packet, &mut core_out)
    } else {
        core_pipeline.process_decode(Some(&mut core_pkt), scrub_input_packet, &mut core_out)
    };
    if let Ok(written) = core_res {
        assert_eq!(written, expected_samples);
        assert!(core_out[..written].iter().all(|s| s.is_finite()));
    }
    if scrub_input_packet && !payload.is_empty() {
        assert!(
            core_pkt.iter().all(|&b| b == 0),
            "core in_packet was not scrubbed"
        );
    }

    if run_followup_plc
        && !payload.is_empty()
        && let Ok(plc_written) =
            core_pipeline.process_decode(None, scrub_input_packet, &mut core_out)
    {
        assert_eq!(plc_written, expected_samples);
        assert!(core_out[..plc_written].iter().all(|s| s.is_finite()));
    }

    // 3) Hammer diam_pipeline_process_decode C11 ABI in diam-audio-ffi.
    let mut ffi_pipeline: *mut FfiPipeline = ptr::null_mut();
    let create_status = unsafe {
        diam_pipeline_create(
            DIAM_AUDIO_ABI_VERSION,
            input_sample_rate,
            channels,
            frame_ms,
            bitrate_bps,
            fixed_packet_bytes,
            u8::from(privacy_strict),
            &mut ffi_pipeline,
        )
    };
    assert_eq!(create_status, DiamStatus::DIAM_OK);
    assert!(!ffi_pipeline.is_null());

    let mut ffi_out = vec![0.0_f32; expected_samples];
    let mut ffi_pkt = payload.to_vec();
    let mut samples_written: usize = 0;

    let (pkt_ptr, pkt_len) = if payload.is_empty() {
        (ptr::null_mut(), 0)
    } else {
        (ffi_pkt.as_mut_ptr(), ffi_pkt.len())
    };

    let dec_status = unsafe {
        diam_pipeline_process_decode(
            ffi_pipeline,
            pkt_ptr,
            pkt_len,
            u8::from(scrub_input_packet),
            ffi_out.as_mut_ptr(),
            ffi_out.len(),
            &mut samples_written,
        )
    };
    assert_ne!(dec_status, DiamStatus::DIAM_ERR_INTERNAL_PANIC);
    if dec_status == DiamStatus::DIAM_OK {
        assert_eq!(samples_written, expected_samples);
        assert!(ffi_out[..samples_written].iter().all(|s| s.is_finite()));
    }
    if scrub_input_packet && !payload.is_empty() {
        assert!(
            ffi_pkt.iter().all(|&b| b == 0),
            "ffi in_packet was not scrubbed"
        );
    }

    if run_followup_plc && !payload.is_empty() {
        let mut plc_written: usize = 0;
        let plc_status = unsafe {
            diam_pipeline_process_decode(
                ffi_pipeline,
                ptr::null_mut(),
                0,
                u8::from(scrub_input_packet),
                ffi_out.as_mut_ptr(),
                ffi_out.len(),
                &mut plc_written,
            )
        };
        assert_ne!(plc_status, DiamStatus::DIAM_ERR_INTERNAL_PANIC);
        if plc_status == DiamStatus::DIAM_OK {
            assert_eq!(plc_written, expected_samples);
            assert!(ffi_out[..plc_written].iter().all(|s| s.is_finite()));
        }
    }

    unsafe {
        diam_pipeline_destroy(ffi_pipeline);
    }
});