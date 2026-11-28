package com.aura.selectiveawareness

/** Bridge to the native audio engine (passthrough.cpp). */
object NativeAudio {
    init {
        System.loadLibrary("aura_native")
    }

    /** 0 on success, otherwise an Oboe result code. */
    external fun start(): Int
    external fun stop()
    external fun setGain(gain: Float)
    external fun stats(): DoubleArray
}

/** What the phone actually granted; see stats() in passthrough.cpp. */
data class AudioStats(
    val running: Boolean,
    val disconnected: Boolean,
    val inputMs: Double,
    val outputMs: Double,
    val sampleRate: Int,
    val burst: Int,
    val exclusive: Boolean,
    val lowLatency: Boolean,
    val aaudio: Boolean,
    val xruns: Int,
    val callbacks: Long,
) {
    /** The phone's own delay, mic to ear, excluding any Bluetooth. */
    val roundTripMs: Double? get() = if (inputMs >= 0 && outputMs >= 0) inputMs + outputMs else null

    companion object {
        fun from(v: DoubleArray) = AudioStats(
            running = v[0] > 0, disconnected = v[1] > 0,
            inputMs = v[2], outputMs = v[3],
            sampleRate = v[4].toInt(), burst = v[5].toInt(),
            exclusive = v[6] > 0, lowLatency = v[7] > 0, aaudio = v[8] > 0,
            xruns = v[9].toInt(), callbacks = v[10].toLong(),
        )
    }
}
