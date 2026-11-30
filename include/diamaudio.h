#ifndef DIAMAUDIO_H
#define DIAMAUDIO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DIAM_AUDIO_ABI_VERSION 0x00010000u /* v0.1.0 */

typedef struct DiamPipeline DiamPipeline;

typedef enum {
    DIAM_OK                     =  0,
    DIAM_ERR_INVALID_ARG        = -1,
    DIAM_ERR_ALLOC_FAILED       = -2,
    DIAM_ERR_BUFFER_TOO_SMALL   = -3,
    DIAM_ERR_UNSUPPORTED_RATE   = -4,
    DIAM_ERR_CORRUPT_PACKET     = -5,
    DIAM_ERR_ABI_MISMATCH       = -6,
    DIAM_ERR_INTERNAL_PANIC     = -99
} DiamStatus;

typedef enum {
    DIAM_FLAG_MLOCK_ACTIVE      = 1u << 0,
    DIAM_FLAG_MLOCK_DEGRADED    = 1u << 1,
    DIAM_FLAG_SIMD_AVX2         = 1u << 2,
    DIAM_FLAG_SIMD_NEON         = 1u << 3,
    DIAM_FLAG_PRIVACY_STRICT    = 1u << 4
} DiamDiagFlags;

typedef enum {
    DIAM_JITTER_BUFFERING       = 0,
    DIAM_JITTER_DECODED         = 1,
    DIAM_JITTER_FEC             = 2,
    DIAM_JITTER_PLC             = 3
} DiamJitterOutcome;

/* Returns DIAM_AUDIO_ABI_VERSION so Java FFM / Python ctypes can verify binary compatibility */
uint32_t diam_abi_version(void);

/* Creates a page-locked, zeroized real-time DSP + Opus pipeline instance */
DiamStatus diam_pipeline_create(
    uint32_t abi_version,
    uint32_t input_sample_rate,
    uint32_t channels,            /* 1 = Mono, 2 = Stereo */
    uint32_t frame_ms,            /* 10 or 20 ms */
    uint32_t bitrate_bps,         /* e.g., 48000 or 64000 */
    uint32_t fixed_packet_bytes,  /* e.g., 80 (for 10ms) or 160 (for 20ms); 0 = unpadded CBR */
    uint8_t  privacy_strict,      /* 1 = enforce DTX=OFF, ultrasonic cut, TPDF dither, zeroize */
    DiamPipeline** out_pipeline
);

/* Returns bitmask of DiamDiagFlags active on this pipeline */
uint32_t diam_pipeline_diag_flags(const DiamPipeline* pipeline);

/*
 * Real-time safe encode path:
 * - Zero allocations, zero mutexes, zero syscalls.
 * - Mutates & zeroizes `near_end_pcm` in-place before returning when `privacy_strict == 1`.
 * - `far_end_ref` may be NULL if AEC is disabled for this frame.
 */
DiamStatus diam_pipeline_process_encode(
    DiamPipeline* pipeline,
    float* near_end_pcm,
    const float* far_end_ref,
    size_t num_samples_per_channel,
    uint8_t* out_packet,
    size_t out_packet_cap,
    size_t* out_bytes_written
);

/*
 * Real-time safe decode path:
 * - Decodes fixed-size padded Opus packet into planar/interleaved f32 PCM.
 * - Pass `in_packet == NULL` and `in_packet_len == 0` to invoke Packet Loss Concealment (PLC).
 * - Scrubs `in_packet` in-place if `scrub_input_packet` is non-zero.
 */
DiamStatus diam_pipeline_process_decode(
    DiamPipeline* pipeline,
    uint8_t* in_packet,
    size_t in_packet_len,
    uint8_t scrub_input_packet,
    float* out_pcm,
    size_t out_pcm_cap_samples,
    size_t* out_samples_written
);

/* Updates SPSC ring-buffer fill level telemetry for fractional clock-drift compensation */
DiamStatus diam_pipeline_report_buffer_fill(
    DiamPipeline* pipeline,
    size_t current_fill_samples,
    size_t target_fill_samples
);

/*
 * Pushes a QUIC datagram packet into the pipeline's arena-backed jitter buffer.
 * `out_accepted` may be NULL; otherwise receives 1 if buffered or 0 if duplicate/stale/dropped.
 */
DiamStatus diam_pipeline_push_jitter_packet(
    DiamPipeline* pipeline,
    uint32_t seq,
    uint32_t timestamp_48k,
    uint64_t arrival_us,
    const uint8_t* in_packet,
    size_t in_packet_len,
    uint8_t* out_accepted
);

/*
 * Pops and decodes the next playout frame from the jitter buffer (using in-band LBRR FEC
 * before falling back to PLC) and feeds queue fill depth into Stage 5 clock-drift tracking.
 * `out_outcome` may be NULL; otherwise receives a DiamJitterOutcome value.
 */
DiamStatus diam_pipeline_pop_jitter_frame(
    DiamPipeline* pipeline,
    float* out_pcm,
    size_t out_pcm_cap_samples,
    size_t* out_samples_written,
    uint32_t* out_outcome
);

/*
 * Updates capture and render hardware audio device IDs (0 = unspecified / default)
 * without resetting cryptographic, DSP filter, or codec state.
 */
DiamStatus diam_pipeline_set_audio_route_device_ids(
    DiamPipeline* pipeline,
    int32_t capture_device_id,
    int32_t render_device_id
);

/* Reads the currently configured capture and render audio route device IDs */
DiamStatus diam_pipeline_get_audio_route_device_ids(
    const DiamPipeline* pipeline,
    int32_t* out_capture_device_id,
    int32_t* out_render_device_id
);

/* Resets all filter states and scrubs intermediate scratchpads without reallocating */
DiamStatus diam_pipeline_reset(DiamPipeline* pipeline);

/* Volatile-zeroizes the entire 256 KiB arena, unlocks pages, and frees pipeline memory */
void diam_pipeline_destroy(DiamPipeline* pipeline);

#ifdef __cplusplus
}
#endif

#endif /* DIAMAUDIO_H */