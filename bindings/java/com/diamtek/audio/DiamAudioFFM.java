package com.diamtek.audio;

import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;
import static java.lang.foreign.ValueLayout.*;

public final class DiamAudioFFM implements AutoCloseable {
    public static final int ABI_VERSION = 0x00010000;

    public static final int DIAM_OK = 0;
    public static final int DIAM_ERR_INVALID_ARG = -1;
    public static final int DIAM_ERR_ALLOC_FAILED = -2;
    public static final int DIAM_ERR_BUFFER_TOO_SMALL = -3;
    public static final int DIAM_ERR_UNSUPPORTED_RATE = -4;
    public static final int DIAM_ERR_CORRUPT_PACKET = -5;
    public static final int DIAM_ERR_ABI_MISMATCH = -6;
    public static final int DIAM_ERR_INTERNAL_PANIC = -99;

    public static final int DIAM_FLAG_MLOCK_ACTIVE = 1 << 0;
    public static final int DIAM_FLAG_MLOCK_DEGRADED = 1 << 1;
    public static final int DIAM_FLAG_SIMD_AVX2 = 1 << 2;
    public static final int DIAM_FLAG_SIMD_NEON = 1 << 3;
    public static final int DIAM_FLAG_PRIVACY_STRICT = 1 << 4;

    public static final int DIAM_JITTER_BUFFERING = 0;
    public static final int DIAM_JITTER_DECODED = 1;
    public static final int DIAM_JITTER_FEC = 2;
    public static final int DIAM_JITTER_PLC = 3;

    public static final class DiamAudioException extends RuntimeException {
        private final int statusCode;

        public DiamAudioException(String message, int statusCode) {
            super(message + " (status=" + statusCode + ")");
            this.statusCode = statusCode;
        }

        public int statusCode() {
            return statusCode;
        }
    }

    private static final Linker LINKER = Linker.nativeLinker();
    private final SymbolLookup lookup;
    private final MethodHandle fnAbiVersion;
    private final MethodHandle fnCreate;
    private final MethodHandle fnDiagFlags;
    private final MethodHandle fnProcessEncode;
    private final MethodHandle fnProcessDecode;
    private final MethodHandle fnReportBufferFill;
    private final MethodHandle fnPushJitterPacket;
    private final MethodHandle fnPopJitterFrame;
    private final MethodHandle fnSetAudioRouteDeviceIds;
    private final MethodHandle fnGetAudioRouteDeviceIds;
    private final MethodHandle fnReset;
    private final MethodHandle fnDestroy;

    private final Arena sessionArena;
    private final MemorySegment pipelinePtr;
    private final MemorySegment outBytesWrittenSeg;
    private final MemorySegment outSamplesWrittenSeg;
    private final MemorySegment outAcceptedSeg;
    private final MemorySegment outOutcomeSeg;
    private final MemorySegment outCaptureIdSeg;
    private final MemorySegment outRenderIdSeg;
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private int lastJitterOutcome = DIAM_JITTER_BUFFERING;

    public DiamAudioFFM(Path libraryPath, int sampleRate, int channels, int frameMs,
                        int bitrateBps, int fixedPacketBytes, boolean privacyStrict) throws Throwable {
        Objects.requireNonNull(libraryPath, "libraryPath");
        this.sessionArena = Arena.ofShared();
        try {
            this.lookup = SymbolLookup.libraryLookup(libraryPath, sessionArena);

            this.fnAbiVersion = LINKER.downcallHandle(
                lookup.find("diam_abi_version").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT)
            );
            this.fnCreate = LINKER.downcallHandle(
                lookup.find("diam_pipeline_create").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_BYTE, ADDRESS)
            );
            this.fnDiagFlags = LINKER.downcallHandle(
                lookup.find("diam_pipeline_diag_flags").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS)
            );
            this.fnProcessEncode = LINKER.downcallHandle(
                lookup.find("diam_pipeline_process_encode").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS, JAVA_LONG, ADDRESS),
                Linker.Option.critical(true) // Zero-overhead downcall for sub-2ms RT audio frames
            );
            this.fnProcessDecode = LINKER.downcallHandle(
                lookup.find("diam_pipeline_process_decode").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG, JAVA_BYTE, ADDRESS, JAVA_LONG, ADDRESS),
                Linker.Option.critical(true)
            );
            this.fnReportBufferFill = LINKER.downcallHandle(
                lookup.find("diam_pipeline_report_buffer_fill").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, JAVA_LONG)
            );
            this.fnPushJitterPacket = LINKER.downcallHandle(
                lookup.find("diam_pipeline_push_jitter_packet").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT, JAVA_INT, JAVA_LONG, ADDRESS, JAVA_LONG, ADDRESS),
                Linker.Option.critical(true)
            );
            this.fnPopJitterFrame = LINKER.downcallHandle(
                lookup.find("diam_pipeline_pop_jitter_frame").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG, ADDRESS, ADDRESS),
                Linker.Option.critical(true)
            );
            this.fnSetAudioRouteDeviceIds = LINKER.downcallHandle(
                lookup.find("diam_pipeline_set_audio_route_device_ids").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_INT, JAVA_INT)
            );
            this.fnGetAudioRouteDeviceIds = LINKER.downcallHandle(
                lookup.find("diam_pipeline_get_audio_route_device_ids").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS)
            );
            this.fnReset = LINKER.downcallHandle(
                lookup.find("diam_pipeline_reset").orElseThrow(),
                FunctionDescriptor.of(JAVA_INT, ADDRESS)
            );
            this.fnDestroy = LINKER.downcallHandle(
                lookup.find("diam_pipeline_destroy").orElseThrow(),
                FunctionDescriptor.ofVoid(ADDRESS)
            );

            int nativeAbi = (int) fnAbiVersion.invokeExact();
            if (nativeAbi != ABI_VERSION) {
                throw new IllegalStateException(
                    "ABI version mismatch: expected 0x" + Integer.toHexString(ABI_VERSION)
                        + ", got 0x" + Integer.toHexString(nativeAbi)
                );
            }

            MemorySegment outPtrHolder = sessionArena.allocate(ADDRESS);
            this.outBytesWrittenSeg = sessionArena.allocate(JAVA_LONG);
            this.outSamplesWrittenSeg = sessionArena.allocate(JAVA_LONG);
            this.outAcceptedSeg = sessionArena.allocate(JAVA_BYTE);
            this.outOutcomeSeg = sessionArena.allocate(JAVA_INT);
            this.outCaptureIdSeg = sessionArena.allocate(JAVA_INT);
            this.outRenderIdSeg = sessionArena.allocate(JAVA_INT);

            int status = (int) fnCreate.invokeExact(
                ABI_VERSION, sampleRate, channels, frameMs, bitrateBps,
                fixedPacketBytes, (byte) (privacyStrict ? 1 : 0), outPtrHolder
            );
            if (status != DIAM_OK) {
                throw new DiamAudioException("diam_pipeline_create failed", status);
            }
            MemorySegment ptr = outPtrHolder.get(ADDRESS, 0);
            if (ptr == null || ptr.equals(MemorySegment.NULL)) {
                throw new IllegalStateException("diam_pipeline_create returned NULL pipeline handle");
            }
            this.pipelinePtr = ptr;
        } catch (Throwable t) {
            sessionArena.close();
            throw t;
        }
    }

    private void ensureOpen() {
        if (closed.get()) {
            throw new IllegalStateException("DiamAudioFFM pipeline is already closed");
        }
    }

    public int diagFlags() throws Throwable {
        ensureOpen();
        return (int) fnDiagFlags.invokeExact(pipelinePtr);
    }

    public long encodeFrame(MemorySegment nearEndPcm, MemorySegment farEndRef,
                            long samplesPerChannel, MemorySegment outPacket) throws Throwable {
        ensureOpen();
        Objects.requireNonNull(nearEndPcm, "nearEndPcm");
        Objects.requireNonNull(outPacket, "outPacket");
        if (samplesPerChannel < 0) {
            throw new IllegalArgumentException("samplesPerChannel must be >= 0");
        }
        MemorySegment ref = (farEndRef == null || farEndRef.equals(MemorySegment.NULL))
            ? MemorySegment.NULL
            : farEndRef;
        int status = (int) fnProcessEncode.invokeExact(
            pipelinePtr, nearEndPcm, ref, samplesPerChannel,
            outPacket, outPacket.byteSize(), outBytesWrittenSeg
        );
        if (status != DIAM_OK) {
            throw new DiamAudioException("diam_pipeline_process_encode failed", status);
        }
        return outBytesWrittenSeg.get(JAVA_LONG, 0);
    }

    public long decodeFrame(MemorySegment inPacket, boolean scrubInputPacket,
                            MemorySegment outPcm) throws Throwable {
        ensureOpen();
        Objects.requireNonNull(outPcm, "outPcm");
        MemorySegment pkt = (inPacket == null || inPacket.equals(MemorySegment.NULL))
            ? MemorySegment.NULL
            : inPacket;
        long pktLen = pkt.equals(MemorySegment.NULL) ? 0L : pkt.byteSize();
        long outCapSamples = outPcm.byteSize() / JAVA_FLOAT.byteSize();
        return decodeFrame(pkt, pktLen, scrubInputPacket, outPcm, outCapSamples);
    }

    public long decodeFrame(MemorySegment inPacket, long inPacketLen, boolean scrubInputPacket,
                            MemorySegment outPcm, long outPcmCapSamples) throws Throwable {
        ensureOpen();
        Objects.requireNonNull(outPcm, "outPcm");
        if (inPacketLen < 0) {
            throw new IllegalArgumentException("inPacketLen must be >= 0");
        }
        if (outPcmCapSamples < 0 || outPcmCapSamples > (outPcm.byteSize() / JAVA_FLOAT.byteSize())) {
            throw new IllegalArgumentException("outPcmCapSamples exceeds outPcm segment capacity");
        }
        MemorySegment pkt = (inPacket == null || inPacket.equals(MemorySegment.NULL))
            ? MemorySegment.NULL
            : inPacket;
        if (pkt.equals(MemorySegment.NULL) && inPacketLen != 0L) {
            throw new IllegalArgumentException("inPacketLen must be 0 when inPacket is null (PLC)");
        }
        if (!pkt.equals(MemorySegment.NULL) && inPacketLen > pkt.byteSize()) {
            throw new IllegalArgumentException("inPacketLen exceeds inPacket segment capacity");
        }
        int status = (int) fnProcessDecode.invokeExact(
            pipelinePtr, pkt, inPacketLen, (byte) (scrubInputPacket ? 1 : 0),
            outPcm, outPcmCapSamples, outSamplesWrittenSeg
        );
        if (status != DIAM_OK) {
            throw new DiamAudioException("diam_pipeline_process_decode failed", status);
        }
        return outSamplesWrittenSeg.get(JAVA_LONG, 0);
    }

    public void reportBufferFill(long currentFillSamples, long targetFillSamples) throws Throwable {
        ensureOpen();
        int status = (int) fnReportBufferFill.invokeExact(pipelinePtr, currentFillSamples, targetFillSamples);
        if (status != DIAM_OK) {
            throw new DiamAudioException("diam_pipeline_report_buffer_fill failed", status);
        }
    }

    public boolean pushJitterPacket(int seq, int timestamp48k, long arrivalUs,
                                    MemorySegment inPacket, long inPacketLen) throws Throwable {
        ensureOpen();
        Objects.requireNonNull(inPacket, "inPacket");
        if (inPacketLen <= 0 || inPacketLen > inPacket.byteSize()) {
            throw new IllegalArgumentException("inPacketLen out of segment bounds");
        }
        int status = (int) fnPushJitterPacket.invokeExact(
            pipelinePtr, seq, timestamp48k, arrivalUs, inPacket, inPacketLen, outAcceptedSeg
        );
        if (status != DIAM_OK) {
            throw new DiamAudioException("diam_pipeline_push_jitter_packet failed", status);
        }
        return outAcceptedSeg.get(JAVA_BYTE, 0) != 0;
    }

    public long popJitterFrame(MemorySegment outPcm) throws Throwable {
        ensureOpen();
        Objects.requireNonNull(outPcm, "outPcm");
        long outCapSamples = outPcm.byteSize() / JAVA_FLOAT.byteSize();
        int status = (int) fnPopJitterFrame.invokeExact(
            pipelinePtr, outPcm, outCapSamples, outSamplesWrittenSeg, outOutcomeSeg
        );
        if (status != DIAM_OK) {
            throw new DiamAudioException("diam_pipeline_pop_jitter_frame failed", status);
        }
        this.lastJitterOutcome = outOutcomeSeg.get(JAVA_INT, 0);
        return outSamplesWrittenSeg.get(JAVA_LONG, 0);
    }

    public int lastJitterOutcome() {
        return lastJitterOutcome;
    }

    public void setAudioRouteDeviceIds(int captureDeviceId, int renderDeviceId) throws Throwable {
        ensureOpen();
        int status = (int) fnSetAudioRouteDeviceIds.invokeExact(pipelinePtr, captureDeviceId, renderDeviceId);
        if (status != DIAM_OK) {
            throw new DiamAudioException("diam_pipeline_set_audio_route_device_ids failed", status);
        }
    }

    public int captureRouteDeviceId() throws Throwable {
        ensureOpen();
        int status = (int) fnGetAudioRouteDeviceIds.invokeExact(pipelinePtr, outCaptureIdSeg, MemorySegment.NULL);
        if (status != DIAM_OK) {
            throw new DiamAudioException("diam_pipeline_get_audio_route_device_ids failed", status);
        }
        return outCaptureIdSeg.get(JAVA_INT, 0);
    }

    public int renderRouteDeviceId() throws Throwable {
        ensureOpen();
        int status = (int) fnGetAudioRouteDeviceIds.invokeExact(pipelinePtr, MemorySegment.NULL, outRenderIdSeg);
        if (status != DIAM_OK) {
            throw new DiamAudioException("diam_pipeline_get_audio_route_device_ids failed", status);
        }
        return outRenderIdSeg.get(JAVA_INT, 0);
    }

    public void reset() throws Throwable {
        ensureOpen();
        int status = (int) fnReset.invokeExact(pipelinePtr);
        if (status != DIAM_OK) {
            throw new DiamAudioException("diam_pipeline_reset failed", status);
        }
    }

    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) {
            return;
        }
        try {
            if (pipelinePtr != null && !pipelinePtr.equals(MemorySegment.NULL)) {
                fnDestroy.invokeExact(pipelinePtr);
            }
        } catch (Throwable t) {
            throw new RuntimeException(t);
        } finally {
            sessionArena.close();
        }
    }
}