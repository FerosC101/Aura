package com.aura.selectiveawareness

/** Bridge to the native audio engine (passthrough.cpp). */
object NativeAudio {
    init {
        System.loadLibrary("aura_native")
    }

    /**
     * 0 on success, otherwise an Oboe result code.
     * @param preset an Oboe InputPreset value, see [MicPreset]
     * @param channels 1 or 2 -- some drivers only grant fast capture in stereo
     */
    external fun start(preset: Int, channels: Int): Int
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
    val inputLowLatency: Boolean,
    val outputLowLatency: Boolean,
    val inputExclusive: Boolean,
    val outputExclusive: Boolean,
    val inputChannels: Int,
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
            inputLowLatency = v[11] > 0, outputLowLatency = v[12] > 0,
            inputExclusive = v[13] > 0, outputExclusive = v[14] > 0,
            inputChannels = v[15].toInt(),
        )
    }
}

/** Oboe's InputPreset values worth trying for live monitoring. */
enum class MicPreset(val value: Int, val label: String) {
    UNPROCESSED(9, "Unprocessed"),
    VOICE_PERFORMANCE(10, "VoicePerformance"),
    GENERIC(1, "Generic"),
    VOICE_RECOGNITION(6, "VoiceRecognition"),
    CAMCORDER(5, "Camcorder"),
}

/** One measured configuration from the sweep. */
data class SweepResult(
    val preset: MicPreset,
    val channels: Int,
    val roundTripMs: Double?,
    val inputMs: Double,
    val outputMs: Double,
    val inputFast: Boolean,
    val inputExclusive: Boolean,
    val error: Int = 0,
)
