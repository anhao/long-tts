package io.github.anhao.longtts;

import java.nio.charset.StandardCharsets;

/** Offline Mandarin synthesis. Open and synthesize on a worker thread. */
public final class LongTts implements AutoCloseable {
    public static final int SAMPLE_RATE = 24000;

    static {
        System.loadLibrary("longtts");
    }

    private long handle;

    /** Loads a model from the filesystem using 1 to 4 CPU threads. */
    public LongTts(String modelPath, int threads) {
        if (threads < 1 || threads > 4) {
            throw new IllegalArgumentException("threads must be in 1..4");
        }
        handle = nativeOpen(utf8(modelPath), threads);
    }

    /** Returns signed mono PCM16 samples without a WAV header. Style must be in 0..7. */
    public synchronized short[] synthesize(String text, int style) {
        if (handle == 0) throw new IllegalStateException("LongTts is closed");
        if (style < 0 || style > 7) {
            throw new IllegalArgumentException("style must be in 0..7");
        }
        return nativeSynthesize(handle, utf8(text), style);
    }

    /** Waits for any current call to finish. Repeated close calls are safe. */
    @Override
    public synchronized void close() {
        if (handle != 0) {
            nativeClose(handle);
            handle = 0;
        }
    }

    private static byte[] utf8(String value) {
        if (value == null || value.isEmpty() || value.indexOf('\0') >= 0
                || !StandardCharsets.UTF_8.newEncoder().canEncode(value)) {
            throw new IllegalArgumentException("Expected a non-empty UTF-8 string without NUL");
        }
        return value.getBytes(StandardCharsets.UTF_8);
    }

    // The core uses UTF-8, including four-byte characters that JNI's ThrowNew cannot decode.
    private static void throwNativeError(byte[] message) {
        throw new IllegalStateException(new String(message, StandardCharsets.UTF_8));
    }

    private static native long nativeOpen(byte[] path, int threads);
    private static native short[] nativeSynthesize(long handle, byte[] text, int style);
    private static native void nativeClose(long handle);
}
