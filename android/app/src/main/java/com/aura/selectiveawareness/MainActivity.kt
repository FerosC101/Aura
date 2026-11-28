package com.aura.selectiveawareness

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * Phase 0: the latency gate.
 *
 * Pipes the microphone to the headphones and reports how fast this phone does
 * it. AURA is hear-through, so if the phone's own delay is too long the product
 * cannot work on it, whatever the filtering does -- and that is worth knowing
 * before the engine is ported, not after.
 */
class MainActivity : ComponentActivity() {
    private var hasMic by mutableStateOf(false)
    /** False while another app is in front; Android mutes the mic for us then. */
    private var inForeground by mutableStateOf(true)

    private val askMic = registerForActivityResult(ActivityResultContracts.RequestPermission()) {
        hasMic = it
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        hasMic = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                LatencyGate(
                    hasMic = hasMic,
                    requestMic = { askMic.launch(Manifest.permission.RECORD_AUDIO) },
                    inForeground = { inForeground },
                )
            }
        }
    }

    override fun onStart() {
        super.onStart()
        inForeground = true
    }

    override fun onStop() {
        super.onStop()
        inForeground = false
        NativeAudio.stop()   // never leave the mic open in the background
    }
}

private object Palette {
    val bg = Color(0xFF14121B)
    val card = Color(0xFF221F2D)
    val text = Color(0xFFF5F3F8)
    val text2 = Color(0xFFADA7BC)
    val good = Color(0xFF6FD6CE)
    val warn = Color(0xFFF4C49B)
    val bad = Color(0xFFF2948C)
    val accent = Color(0xFFA6A4F7)
}

/** The emulator has no headphones; it starts muted so it can only prove the app runs. */
private val isEmulator: Boolean
    get() = Build.FINGERPRINT.contains("generic") || Build.HARDWARE.contains("ranchu") ||
        Build.MODEL.contains("sdk_gphone")

private enum class Output { NONE, WIRED, BLUETOOTH }

private fun currentOutput(context: Context): Output {
    val am = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
    val types = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS).map { it.type }.toSet()
    val wired = setOf(
        AudioDeviceInfo.TYPE_WIRED_HEADPHONES, AudioDeviceInfo.TYPE_WIRED_HEADSET,
        AudioDeviceInfo.TYPE_USB_HEADSET, AudioDeviceInfo.TYPE_USB_DEVICE,
    )
    val bluetooth = mutableSetOf(AudioDeviceInfo.TYPE_BLUETOOTH_A2DP, AudioDeviceInfo.TYPE_HEARING_AID)
    if (Build.VERSION.SDK_INT >= 31) bluetooth += AudioDeviceInfo.TYPE_BLE_HEADSET
    return when {
        types.any { it in wired } -> Output.WIRED
        types.any { it in bluetooth } -> Output.BLUETOOTH
        else -> Output.NONE
    }
}

@Composable
private fun LatencyGate(hasMic: Boolean, requestMic: () -> Unit, inForeground: () -> Boolean) {
    val context = androidx.compose.ui.platform.LocalContext.current
    var running by remember { mutableStateOf(false) }
    var stats by remember { mutableStateOf<AudioStats?>(null) }
    var message by remember { mutableStateOf<String?>(null) }
    var output by remember { mutableStateOf(currentOutput(context)) }
    // The fastest mic configuration found by the sweep; Unprocessed mono until then.
    // VoicePerformance until measured: it is the preset Android designed for live
    // monitoring, and on the first phone tested (Honor X9c) Unprocessed -- the
    // obvious choice for an app that does its own processing -- was the only
    // preset kept off the fast path, costing 20 ms. Once the sweep has run, the
    // phone's own fastest setting is remembered.
    val prefs = remember { context.getSharedPreferences("latency", Context.MODE_PRIVATE) }
    var best by remember {
        mutableStateOf(
            (MicPreset.entries.firstOrNull { it.value == prefs.getInt("preset", -1) }
                ?: MicPreset.VOICE_PERFORMANCE) to prefs.getInt("channels", 1)
        )
    }
    var sweeping by remember { mutableStateOf(false) }
    var sweepStep by remember { mutableStateOf("") }
    var sweepResults by remember { mutableStateOf<List<SweepResult>>(emptyList()) }
    val scope = rememberCoroutineScope()

    // Poll the native side a few times a second while running.
    LaunchedEffect(running) {
        while (true) {
            output = currentOutput(context)
            if (running) {
                val s = AudioStats.from(NativeAudio.stats())
                stats = s
                if (s.disconnected) {
                    NativeAudio.stop()
                    running = false
                    message = "Audio route changed (headphones unplugged?), so AURA stopped to avoid feedback."
                }
            }
            delay(250)
        }
    }

    Column(
        Modifier.fillMaxSize().background(Palette.bg).verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp, vertical = 48.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        Text("ΛURΛ", color = Palette.text, fontSize = 22.sp, letterSpacing = 10.sp, fontWeight = FontWeight.Light)
        Text("Latency check", color = Palette.text, fontSize = 26.sp)
        Text(
            "Pipes the microphone straight to your headphones and measures how long it takes. " +
                "AURA only works if this delay is short.",
            color = Palette.text2, fontSize = 14.sp,
        )

        Card(title = "Headphones") {
            val (label, colour) = when (output) {
                Output.WIRED -> "Wired or USB: best for this test" to Palette.good
                Output.BLUETOOTH -> "Bluetooth: works, but adds 100–200 ms this test cannot see" to Palette.warn
                Output.NONE -> (if (isEmulator) "Emulator: will start muted" else "None connected") to
                    (if (isEmulator) Palette.warn else Palette.bad)
            }
            Text(label, color = colour, fontSize = 15.sp)
        }

        val canStart = output != Output.NONE || isEmulator
        Button(
            onClick = {
                message = null
                if (!hasMic) { requestMic(); return@Button }
                if (running) {
                    NativeAudio.stop(); running = false
                } else {
                    val r = NativeAudio.start(best.first.value, best.second)
                    if (r == 0) {
                        // Muted on the emulator: its "speaker" is the Mac's, beside the Mac's mic.
                        NativeAudio.setGain(if (output == Output.NONE) 0f else 1f)
                        running = true
                    } else {
                        message = "Could not start audio (Oboe error $r)."
                    }
                }
            },
            enabled = (canStart || running) && !sweeping,
            modifier = Modifier.fillMaxWidth().height(56.dp),
            shape = RoundedCornerShape(18.dp),
            colors = ButtonDefaults.buttonColors(containerColor = Palette.accent, contentColor = Palette.bg),
        ) {
            Text(
                when {
                    !hasMic -> "Allow microphone"
                    running -> "Stop"
                    canStart -> "Start listening"
                    else -> "Connect headphones first"
                },
                fontSize = 17.sp,
            )
        }
        if (!canStart && !running) {
            Text(
                "Without headphones the microphone would hear its own output and howl.",
                color = Palette.text2, fontSize = 13.sp,
            )
        }
        message?.let { Text(it, color = Palette.warn, fontSize = 14.sp) }

        OutlinedButton(
            onClick = {
                if (!hasMic) { requestMic(); return@OutlinedButton }
                sweeping = true
                scope.launch {
                    val results = sweep(inForeground) { sweepStep = it }
                    if (results == null) {
                        message = "Sweep stopped because AURA left the screen -- Android mutes the " +
                            "microphone for background apps, so those readings would be meaningless. Run it again."
                    } else {
                        sweepResults = results
                        results.filter { it.roundTripMs != null }.minByOrNull { it.roundTripMs!! }?.let {
                            best = it.preset to it.channels
                            prefs.edit().putInt("preset", it.preset.value).putInt("channels", it.channels).apply()
                        }
                    }
                    sweeping = false
                }
            },
            enabled = canStart && !running && !sweeping,
            modifier = Modifier.fillMaxWidth().height(52.dp),
            shape = RoundedCornerShape(18.dp),
        ) {
            Text(if (sweeping) "Testing $sweepStep…" else "Find fastest setting", color = Palette.accent, fontSize = 15.sp)
        }
        Text(
            "Tries every microphone mode silently and keeps the fastest. Start listening then uses it " +
                "(now: ${best.first.label}, ${if (best.second == 2) "stereo" else "mono"}).",
            color = Palette.text2, fontSize = 12.sp,
        )
        if (sweepResults.isNotEmpty()) SweepTable(sweepResults, best)

        stats?.takeIf { running }?.let { s -> Results(s, output) }
    }
}

@Composable
private fun Results(s: AudioStats, output: Output) {
    val rt = s.roundTripMs
    val (verdict, colour, detail) = when {
        rt == null -> Triple("Measuring…", Palette.text2, "The driver has not reported a latency yet.")
        rt < 20 -> Triple("Good for AURA", Palette.good, "Hear-through will feel natural on this phone.")
        rt < 35 -> Triple("Usable", Palette.warn, "Noticeable on your own voice, fine for the room around you.")
        else -> Triple("Too slow for hear-through", Palette.bad,
            "Speech will sound doubled. AURA cannot feel right on this phone's audio path.")
    }
    Card(title = "Result") {
        Text(rt?.let { "%.1f ms".format(it) } ?: "—", color = colour, fontSize = 40.sp, fontWeight = FontWeight.Light)
        Text(verdict, color = colour, fontSize = 17.sp)
        Text(detail, color = Palette.text2, fontSize = 13.sp)
        if (output == Output.BLUETOOTH) {
            Text("Plus Bluetooth's own delay, which this number does not include.", color = Palette.warn, fontSize = 13.sp)
        }
    }
    Card(title = "What the phone granted") {
        Row2("Mic → engine", if (s.inputMs >= 0) "%.1f ms".format(s.inputMs) else "unknown")
        Row2("Engine → ear", if (s.outputMs >= 0) "%.1f ms".format(s.outputMs) else "unknown")
        Row2("Low-latency mode", if (s.lowLatency) "yes" else "NO", ok = s.lowLatency)
        Row2("Exclusive (MMAP) path", if (s.exclusive) "yes" else "no — shared, slower", ok = s.exclusive)
        Row2("Audio API", if (s.aaudio) "AAudio" else "OpenSL ES (old)", ok = s.aaudio)
        Row2("Sample rate", "${s.sampleRate} Hz")
        Row2("Burst", "${s.burst} frames (%.1f ms)".format(1000.0 * s.burst / maxOf(s.sampleRate, 1)))
        Row2("Glitches (xruns)", "${s.xruns}", ok = s.xruns == 0)
    }
    Text(
        "These are the driver's own estimates. For a measured figure, run OboeTester's round-trip test.",
        color = Palette.text2, fontSize = 12.sp,
    )
}

@Composable
private fun Card(title: String, content: @Composable ColumnScope.() -> Unit) {
    Column(
        Modifier.fillMaxWidth().background(Palette.card, RoundedCornerShape(20.dp)).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text(title.uppercase(), color = Palette.text2, fontSize = 11.sp, letterSpacing = 2.sp)
        content()
    }
}

@Composable
private fun Row2(label: String, value: String, ok: Boolean? = null) {
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically) {
        Text(label, color = Palette.text2, fontSize = 14.sp)
        Text(value, fontSize = 14.sp,
            color = when (ok) { true -> Palette.good; false -> Palette.warn; null -> Palette.text })
    }
}


/**
 * Try every mic preset in mono and stereo, silently, and measure each.
 *
 * Which combination reaches a phone's fast capture path is up to its driver and
 * is not documented anywhere, so the only reliable answer is to ask the phone.
 * Gain is zero throughout: volume has no effect on latency, and twenty restarts
 * in a row would be unpleasant to listen to.
 */
/** Returns null if the app left the foreground: its readings would be from a muted mic. */
private suspend fun sweep(stillInFront: () -> Boolean, progress: (String) -> Unit): List<SweepResult>? {
    val results = mutableListOf<SweepResult>()
    for (preset in MicPreset.entries) {
        for (channels in listOf(1, 2)) {
            if (!stillInFront()) { NativeAudio.stop(); return null }
            progress("${preset.label} ${if (channels == 2) "stereo" else "mono"}")
            val r = NativeAudio.start(preset.value, channels)
            if (r != 0) {
                results += SweepResult(preset, channels, null, -1.0, -1.0, false, false, error = r)
                continue
            }
            NativeAudio.setGain(0f)
            delay(1200)   // let the driver's latency estimate settle
            val samples = List(4) { delay(250); AudioStats.from(NativeAudio.stats()) }
            NativeAudio.stop()
            if (!stillInFront()) return null   // left mid-measurement: discard everything
            val trips = samples.mapNotNull { it.roundTripMs }.sorted()
            val last = samples.last()
            results += SweepResult(
                preset, channels, trips.getOrNull(trips.size / 2), last.inputMs, last.outputMs,
                last.inputLowLatency, last.inputExclusive,
            )
            delay(300)
        }
    }
    return results
}

@Composable
private fun SweepTable(results: List<SweepResult>, best: Pair<MicPreset, Int>) {
    Card(title = "Fastest settings on this phone") {
        val ranked = results.sortedBy { it.roundTripMs ?: Double.MAX_VALUE }
        for (r in ranked) {
            val chosen = r.preset == best.first && r.channels == best.second
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                Text(
                    "${if (chosen) "▸ " else ""}${r.preset.label} ${if (r.channels == 2) "st" else "mono"}",
                    color = if (chosen) Palette.good else Palette.text2, fontSize = 13.sp,
                )
                Text(
                    if (r.roundTripMs == null) "failed (${r.error})"
                    else "%.1f ms  (mic %.1f%s)".format(
                        r.roundTripMs, r.inputMs, if (r.inputFast) ", fast" else "",
                    ),
                    color = if (chosen) Palette.good else Palette.text, fontSize = 13.sp,
                )
            }
        }
    }
}
