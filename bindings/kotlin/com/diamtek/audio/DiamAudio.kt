package com.diamtek.audio

import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Path

/**
 * Zero-copy Kotlin/Android ART JNI binding for `libdiamaudio` (`android-jni` feature).
 *
 * All PCM and packet buffers must be off-heap direct buffers (`ByteBuffer.allocateDirect`)
 * in native byte order so ART passes pointers straight into the Rust arena without GC copies.
 */
class DiamAudio(
    sampleRate: Int = 48_000,
    channels: Int = 1,
    frameMs: Int = 10,
    bitrateBps: Int = 48_000,
    fixedPacketBytes: Int = 80,
    privacyStrict: Boolean = true,
    libraryPath: Path? = null,
) : Closeable {

    private var handle: Long = 0L

    init {
        if (libraryPath != null) {
            loadLibrary(libraryPath)
        } else {
            ensureLoaded()
        }
        val nativeAbi = nativeAbiVersion()
        if (nativeAbi != ABI_VERSION) {
            throw IllegalStateException(
                "ABI version mismatch: expected 0x${ABI_VERSION.toString(16)}, got 0x${nativeAbi.toString(16)}"
            )
        }
        val statusOut = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder())
        val ptr = nativeCreate(
            ABI_VERSION,
            sampleRate,
            channels,
            frameMs,
            bitrateBps,
            fixedPacketBytes,
            privacyStrict,
            statusOut,
        )
        val status = statusOut.getInt(0)
        if (ptr == 0L || status != DIAM_OK) {
            throw IllegalStateException("diam_pipeline_create failed with status: $status")
        }
        this.handle = ptr
    }

    fun diagFlags(): Int {
        val h = requireHandle()
        return nativeDiagFlags(h)
    }

    /**
     * Zero-copy real-time encode path.
     *
     * `nearEndPcm`, optional `farEndRef`, and `outPacket` must be direct `ByteBuffer`s.
     * Mutates and volatile-zeroizes `nearEndPcm` in-place when `privacyStrict == true`.
     */
    fun encodeFrame(
        nearEndPcm: ByteBuffer,
        farEndRef: ByteBuffer?,
        samplesPerChannel: Int,
        outPacket: ByteBuffer,
    ): Int {
        val h = requireHandle()
        val written = nativeProcessEncode(h, nearEndPcm, farEndRef, samplesPerChannel, outPacket)
        if (written < 0) {
            throw RuntimeException("diam_pipeline_process_encode failed with status: $written")
        }
        return written
    }

    /**
     * Zero-copy real-time decode path.
     *
     * Pass `inPacket == null` and `inPacketLen == 0` to invoke Packet Loss Concealment (PLC).
     */
    fun decodeFrame(
        inPacket: ByteBuffer?,
        inPacketLen: Int,
        scrubInputPacket: Boolean,
        outPcm: ByteBuffer,
    ): Int {
        val h = requireHandle()
        val samplesWritten = nativeProcessDecode(h, inPacket, inPacketLen, scrubInputPacket, outPcm)
        if (samplesWritten < 0) {
            throw RuntimeException("diam_pipeline_process_decode failed with status: $samplesWritten")
        }
        return samplesWritten
    }

    fun reportBufferFill(currentFillSamples: Int, targetFillSamples: Int) {
        val h = requireHandle()
        val status = nativeReportBufferFill(h, currentFillSamples, targetFillSamples)
        if (status != DIAM_OK) {
            throw RuntimeException("diam_pipeline_report_buffer_fill failed with status: $status")
        }
    }

    /**
     * Inserts a QUIC datagram packet into the pipeline's arena-backed jitter buffer.
     * Returns `true` if buffered, `false` if suppressed as duplicate/stale/out-of-window.
     */
    fun pushJitterPacket(
        seq: Int,
        timestamp48k: Int,
        arrivalUs: Long,
        inPacket: ByteBuffer,
        inPacketLen: Int,
    ): Boolean {
        val h = requireHandle()
        val rc = nativePushJitterPacket(h, seq, timestamp48k, arrivalUs, inPacket, inPacketLen)
        if (rc < 0) {
            throw RuntimeException("diam_pipeline_push_jitter_packet failed with status: $rc")
        }
        return rc != 0
    }

    /**
     * Pops and decodes the next playout frame from the jitter buffer (using LBRR FEC before PLC).
     * Returns samples written (`0` during pre-roll buffering). If `outMeta` is non-null (direct
     * ByteBuffer >= 8 bytes), writes `[outcome, samplesWritten]` as native-endian `int32`s.
     */
    fun popJitterFrame(outPcm: ByteBuffer, outMeta: ByteBuffer? = null): Int {
        val h = requireHandle()
        val samplesWritten = nativePopJitterFrame(h, outPcm, outMeta)
        if (samplesWritten < 0) {
            throw RuntimeException("diam_pipeline_pop_jitter_frame failed with status: $samplesWritten")
        }
        return samplesWritten
    }

    /**
     * Updates AAudio/OS hardware capture and render device IDs (`0` = unspecified/default) so
     * GrapheneOS callers can hot-swap earpiece, speakerphone, USB-C DAC, or BLE Audio devices
     * without losing `DiamPipeline` cryptographic or DSP state.
     */
    fun setAudioRouteDeviceIds(captureId: Int, renderId: Int) {
        val h = requireHandle()
        val status = nativeSetAudioRouteDeviceIds(h, captureId, renderId)
        if (status != DIAM_OK) {
            throw RuntimeException("diam_pipeline_set_audio_route_device_ids failed with status: $status")
        }
    }

    fun reset() {
        val h = requireHandle()
        val status = nativeReset(h)
        if (status != DIAM_OK) {
            throw RuntimeException("diam_pipeline_reset failed with status: $status")
        }
    }

    override fun close() {
        val h = handle
        if (h != 0L) {
            handle = 0L
            nativeDestroy(h)
        }
    }

    private fun requireHandle(): Long {
        val h = handle
        check(h != 0L) { "DiamAudio pipeline is already closed" }
        return h
    }

    private external fun nativeCreate(
        abiVersion: Int,
        sampleRate: Int,
        channels: Int,
        frameMs: Int,
        bitrateBps: Int,
        fixedPacketBytes: Int,
        privacyStrict: Boolean,
        statusOut: ByteBuffer,
    ): Long

    private external fun nativeDiagFlags(handle: Long): Int

    private external fun nativeProcessEncode(
        handle: Long,
        nearEndPcm: ByteBuffer,
        farEndRef: ByteBuffer?,
        samplesPerChannel: Int,
        outPacket: ByteBuffer,
    ): Int

    private external fun nativeProcessDecode(
        handle: Long,
        inPacket: ByteBuffer?,
        inPacketLen: Int,
        scrubInputPacket: Boolean,
        outPcm: ByteBuffer,
    ): Int

    private external fun nativeReportBufferFill(
        handle: Long,
        currentFillSamples: Int,
        targetFillSamples: Int,
    ): Int

    private external fun nativePushJitterPacket(
        handle: Long,
        seq: Int,
        timestamp48k: Int,
        arrivalUs: Long,
        inPacket: ByteBuffer,
        inPacketLen: Int,
    ): Int

    private external fun nativePopJitterFrame(
        handle: Long,
        outPcm: ByteBuffer,
        outMeta: ByteBuffer?,
    ): Int

    private external fun nativeSetAudioRouteDeviceIds(
        handle: Long,
        captureDeviceId: Int,
        renderDeviceId: Int,
    ): Int

    private external fun nativeReset(handle: Long): Int

    private external fun nativeDestroy(handle: Long)

    companion object {
        const val ABI_VERSION: Int = 0x00010000
        const val DIAM_OK: Int = 0

        const val JITTER_BUFFERING: Int = 0
        const val JITTER_DECODED: Int = 1
        const val JITTER_FEC: Int = 2
        const val JITTER_PLC: Int = 3

        const val FLAG_MLOCK_ACTIVE: Int = 1 shl 0
        const val FLAG_MLOCK_DEGRADED: Int = 1 shl 1
        const val FLAG_SIMD_AVX2: Int = 1 shl 2
        const val FLAG_SIMD_NEON: Int = 1 shl 3
        const val FLAG_PRIVACY_STRICT: Int = 1 shl 4

        @Volatile
        private var libraryLoaded: Boolean = false

        @JvmStatic
        fun loadLibrary(libraryPath: Path) {
            if (!libraryLoaded) {
                synchronized(this) {
                    if (!libraryLoaded) {
                        System.load(libraryPath.toAbsolutePath().toString())
                        libraryLoaded = true
                    }
                }
            }
        }

        private fun ensureLoaded() {
            if (!libraryLoaded) {
                synchronized(this) {
                    if (!libraryLoaded) {
                        System.loadLibrary("diamaudio")
                        libraryLoaded = true
                    }
                }
            }
        }

        @JvmStatic
        fun abiVersion(): Int {
            ensureLoaded()
            return nativeAbiVersion()
        }

        /** Allocates an off-heap, native-endian direct ByteBuffer sized for `floatCount` f32 samples. */
        @JvmStatic
        fun allocateDirectPcmBuffer(floatCount: Int): ByteBuffer =
            ByteBuffer.allocateDirect(floatCount * Float.SIZE_BYTES).order(ByteOrder.nativeOrder())

        /** Allocates an off-heap direct ByteBuffer sized for `byteCount` encoded packet bytes. */
        @JvmStatic
        fun allocateDirectPacketBuffer(byteCount: Int): ByteBuffer =
            ByteBuffer.allocateDirect(byteCount).order(ByteOrder.nativeOrder())

        @JvmStatic
        private external fun nativeAbiVersion(): Int
    }
}