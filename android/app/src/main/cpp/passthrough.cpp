// Phase 0: microphone straight to headphones, and an honest report of how
// fast the phone can do it.
//
// AURA is hear-through: the room reaches your ear through the phone. That only
// works if the delay is small -- past roughly 20-30 ms speech starts to sound
// doubled and detached, however good the filtering. iPhones are consistent at
// this; Android varies enormously by device. So before porting the engine, this
// measures whether *this* phone can do it at all.
//
// The callback copies input to output and nothing else. Every later stage adds
// cost to this floor, so the floor is the number to know first.

#include <android/log.h>
#include <jni.h>
#include <oboe/Oboe.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>

#define LOG_TAG "AuraNative"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

class Passthrough : public oboe::FullDuplexStream, public oboe::AudioStreamErrorCallback {
public:
    // Runs on the real-time audio thread: no locks, no allocation, no logging.
    oboe::DataCallbackResult onBothStreamsReady(const void *inputData, int numInputFrames,
                                                void *outputData, int numOutputFrames) override {
        auto *in = static_cast<const float *>(inputData);
        auto *out = static_cast<float *>(outputData);
        const int n = std::min(numInputFrames, numOutputFrames);
        const float g = gain.load(std::memory_order_relaxed);
        if (inChannels == 2) {
            // Some drivers only grant the fast capture path at the mic's native
            // channel count; fold stereo to mono rather than lose it.
            for (int i = 0; i < n; ++i) out[i] = 0.5f * (in[2 * i] + in[2 * i + 1]) * g;
        } else {
            for (int i = 0; i < n; ++i) out[i] = in[i] * g;
        }
        // Input can briefly lag output; pad with silence rather than replaying.
        if (numOutputFrames > n) std::memset(out + n, 0, sizeof(float) * (numOutputFrames - n));
        callbacks.fetch_add(1, std::memory_order_relaxed);
        return oboe::DataCallbackResult::Continue;
    }

    // Headphones unplugged, Bluetooth dropped, or the route changed: the
    // streams are gone. Stop rather than reopen -- reopening could land on the
    // loudspeaker, and a mic routed to a loudspeaker howls.
    void onErrorAfterClose(oboe::AudioStream *, oboe::Result error) override {
        LOGE("stream closed: %s", oboe::convertToText(error));
        disconnected.store(true);
    }

    int inChannels = 1;   // set before start, read-only in the callback
    std::atomic<float> gain{1.0f};
    std::atomic<long> callbacks{0};
    std::atomic<bool> disconnected{false};
};

std::mutex gLock;                       // guards open/close; never taken in the callback
std::shared_ptr<Passthrough> gDuplex;
std::shared_ptr<oboe::AudioStream> gIn, gOut;

void closeAll() {
    if (gDuplex) gDuplex->stop();
    if (gOut) gOut->close();
    if (gIn) gIn->close();
    gOut.reset();
    gIn.reset();
    gDuplex.reset();
}

double latencyMs(const std::shared_ptr<oboe::AudioStream> &s) {
    if (!s) return -1;
    auto r = s->calculateLatencyMillis();
    return r ? r.value() : -1;
}

}  // namespace

extern "C" {

// Returns 0 on success, or an oboe::Result code.
JNIEXPORT jint JNICALL
Java_com_aura_selectiveawareness_NativeAudio_start(JNIEnv *, jobject, jint preset, jint channels) {
    std::lock_guard<std::mutex> lock(gLock);
    closeAll();
    gDuplex = std::make_shared<Passthrough>();
    gDuplex->inChannels = channels == 2 ? 2 : 1;

    // Output first: it decides the sample rate, and the input then matches it
    // so nothing has to be resampled in the callback.
    oboe::AudioStreamBuilder out;
    out.setDirection(oboe::Direction::Output)
        ->setPerformanceMode(oboe::PerformanceMode::LowLatency)
        ->setSharingMode(oboe::SharingMode::Exclusive)   // MMAP path when the device has one
        ->setFormat(oboe::AudioFormat::Float)
        ->setChannelCount(oboe::ChannelCount::Mono)
        ->setDataCallback(gDuplex)
        ->setErrorCallback(gDuplex);
    if (auto r = out.openStream(gOut); r != oboe::Result::OK) {
        LOGE("output open failed: %s", oboe::convertToText(r));
        closeAll();
        return static_cast<jint>(r);
    }

    oboe::AudioStreamBuilder in;
    in.setDirection(oboe::Direction::Input)
        ->setPerformanceMode(oboe::PerformanceMode::LowLatency)
        ->setSharingMode(oboe::SharingMode::Exclusive)
        ->setFormat(oboe::AudioFormat::Float)
        ->setChannelCount(gDuplex->inChannels)
        ->setSampleRate(gOut->getSampleRate())
        // Which preset reaches the fast capture path is up to each phone's
        // driver. Unprocessed is what AURA wants (no automatic gain or noise
        // suppression); VoicePerformance exists for live monitoring and is
        // often the one routed fast. The app sweeps them and keeps the fastest.
        ->setInputPreset(static_cast<oboe::InputPreset>(preset))
        // Input must hold at least one output burst's worth for the duplex
        // helper to read a full block each callback.
        ->setBufferCapacityInFrames(gOut->getBufferCapacityInFrames() * 2);
    if (auto r = in.openStream(gIn); r != oboe::Result::OK) {
        LOGE("input open failed: %s", oboe::convertToText(r));
        closeAll();
        return static_cast<jint>(r);
    }

    gDuplex->setSharedInputStream(gIn);
    gDuplex->setSharedOutputStream(gOut);
    if (auto r = gDuplex->start(); r != oboe::Result::OK) {
        LOGE("start failed: %s", oboe::convertToText(r));
        closeAll();
        return static_cast<jint>(r);
    }
    LOGI("running: %d Hz, burst %d, api %s", gOut->getSampleRate(), gOut->getFramesPerBurst(),
         gOut->getAudioApi() == oboe::AudioApi::AAudio ? "AAudio" : "OpenSL ES");
    return 0;
}

JNIEXPORT void JNICALL
Java_com_aura_selectiveawareness_NativeAudio_stop(JNIEnv *, jobject) {
    std::lock_guard<std::mutex> lock(gLock);
    closeAll();
}

JNIEXPORT void JNICALL
Java_com_aura_selectiveawareness_NativeAudio_setGain(JNIEnv *, jobject, jfloat g) {
    std::lock_guard<std::mutex> lock(gLock);
    if (gDuplex) gDuplex->gain.store(std::clamp(g, 0.0f, 4.0f));
}

// What the phone actually granted, as opposed to what was asked for:
//   [0] running (1/0)            [1] disconnected (1/0)
//   [2] input latency ms         [3] output latency ms
//   [4] sample rate              [5] frames per burst
//   [6] exclusive / MMAP (1/0)   [7] low-latency mode granted (1/0)
//   [8] AAudio (1) or OpenSL (0) [9] output xruns
//   [10] callbacks so far
//   [11] input low-latency (1/0)   [12] output low-latency (1/0)
//   [13] input exclusive (1/0)     [14] output exclusive (1/0)
//   [15] input channels actually granted
// Latencies are the driver's own estimates (-1 when unavailable). They cover
// the phone's audio path but not Bluetooth, which adds 100-200 ms on top.
JNIEXPORT jdoubleArray JNICALL
Java_com_aura_selectiveawareness_NativeAudio_stats(JNIEnv *env, jobject) {
    std::lock_guard<std::mutex> lock(gLock);
    double v[16] = {0, 0, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (gDuplex && gOut && gIn) {
        v[0] = 1;
        v[1] = gDuplex->disconnected.load() ? 1 : 0;
        v[2] = latencyMs(gIn);
        v[3] = latencyMs(gOut);
        v[4] = gOut->getSampleRate();
        v[5] = gOut->getFramesPerBurst();
        v[6] = (gOut->getSharingMode() == oboe::SharingMode::Exclusive &&
                gIn->getSharingMode() == oboe::SharingMode::Exclusive) ? 1 : 0;
        v[7] = (gOut->getPerformanceMode() == oboe::PerformanceMode::LowLatency &&
                gIn->getPerformanceMode() == oboe::PerformanceMode::LowLatency) ? 1 : 0;
        v[8] = gOut->getAudioApi() == oboe::AudioApi::AAudio ? 1 : 0;
        auto x = gOut->getXRunCount();
        v[9] = x ? x.value() : -1;
        v[10] = static_cast<double>(gDuplex->callbacks.load());
        v[11] = gIn->getPerformanceMode() == oboe::PerformanceMode::LowLatency ? 1 : 0;
        v[12] = gOut->getPerformanceMode() == oboe::PerformanceMode::LowLatency ? 1 : 0;
        v[13] = gIn->getSharingMode() == oboe::SharingMode::Exclusive ? 1 : 0;
        v[14] = gOut->getSharingMode() == oboe::SharingMode::Exclusive ? 1 : 0;
        v[15] = gIn->getChannelCount();
    }
    jdoubleArray arr = env->NewDoubleArray(16);
    env->SetDoubleArrayRegion(arr, 0, 16, v);
    return arr;
}

}  // extern "C"
