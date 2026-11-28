#if canImport(SoundAnalysis)
import AVFoundation
import Foundation
import SoundAnalysis
import Synchronization

/// Sound-event recognition through Apple's built-in classifier.
///
/// The DSP classifier in `Classifier.swift` is a faithful port of the Python
/// reference and reaches 13/13 on the synthesiser it was tuned against. On real
/// recordings it reaches **19%** (`docs/BENCHMARKS.md` §1a), misses car horns
/// entirely, and raises a safety-critical category on 17% of audio containing
/// no such sound. The Python side answers this with YAMNet via ONNX, which
/// triples recall. Shipping that to iOS would mean bundling a 15 MB model and
/// an inference runtime.
///
/// `SNClassifySoundRequest` is already on the device: 303 classes trained on
/// real audio, no model file, no download, Apple-optimised. This maps it onto
/// the AURA taxonomy so the policy engine, mixer, safety guard and UI never
/// learn that it exists.
///
/// Threading
/// ---------
/// `SoundClassifier.classify` is called **on the audio render thread** and must
/// return now. `SNAudioStreamAnalyzer` is asynchronous and nowhere near
/// real-time safe: it allocates, it takes locks, and it answers on a delegate
/// roughly once per second. So the render thread only ever writes samples into
/// a lock-free ring and reads a cached answer; everything else happens on a
/// private queue. This is the same shape as the semantic worker that already
/// runs Person Lock, and the same shape as the ONNX backend's rolling window
/// in `onnx_backend.py`.
public final class SoundAnalysisClassifier: @unchecked Sendable {
    /// Apple analyses ~0.975 s at a time. Overlapping by half means a short
    /// event near a window edge still lands well inside the next one.
    static let windowSeconds = 0.975
    static let overlap = 0.5

    /// Apple's analyser wants a fixed format; 16 kHz mono is what the
    /// classifier was trained on and a quarter of the data of 48 kHz.
    static let analysisRate: Double = 16000

    private let sampleRate: Float
    private let threshold: Float
    private let queue = DispatchQueue(label: "aura.soundanalysis", qos: .userInitiated)
    private let ring: SPSCRing
    private let results = Mutex<[SoundEvent]>([])
    private let running = Atomic<Bool>(false)
    private let ready = Atomic<Bool>(false)

    private var analyzer: SNAudioStreamAnalyzer?
    private var observer: ResultObserver?
    private var format: AVAudioFormat?
    private var converter: AVAudioConverter?
    private var drain: Thread?

    /// Why the backend is not running, when it is not. Surfaced rather than
    /// swallowed: a silent fallback to the DSP classifier looks exactly like a
    /// neural model running well.
    public private(set) var unavailableReason: String?

    public var isAvailable: Bool { analyzer != nil }
    /// True once a first classification has arrived. Until then the engine
    /// keeps using the DSP result rather than reporting an empty scene.
    public var hasResult: Bool { ready.load(ordering: .acquiring) }

    public init(sampleRate: Float, threshold: Float = 0.35) {
        self.sampleRate = sampleRate
        self.threshold = threshold
        // Four analysis windows of headroom. If the consumer ever falls that
        // far behind, dropping audio is the right answer: a backlog would mean
        // reporting what the room sounded like seconds ago.
        ring = SPSCRing(capacity: Int(sampleRate * Float(Self.windowSeconds) * 4))
        setUp()
    }

    deinit { stop() }

    // MARK: - Setup

    private func setUp() {
        guard let input = AVAudioFormat(standardFormatWithSampleRate: Double(sampleRate), channels: 1),
              let analysis = AVAudioFormat(standardFormatWithSampleRate: Self.analysisRate, channels: 1)
        else {
            unavailableReason = "could not build an audio format"
            return
        }
        format = analysis
        converter = AVAudioConverter(from: input, to: analysis)
        if converter == nil {
            unavailableReason = "no converter from \(sampleRate) Hz to \(Self.analysisRate) Hz"
            return
        }

        let request: SNClassifySoundRequest
        do {
            request = try SNClassifySoundRequest(classifierIdentifier: .version1)
        } catch {
            unavailableReason = "built-in classifier unavailable: \(error.localizedDescription)"
            return
        }
        request.windowDuration = CMTime(seconds: Self.windowSeconds, preferredTimescale: 48000)
        request.overlapFactor = Self.overlap

        let analyzer = SNAudioStreamAnalyzer(format: analysis)
        let observer = ResultObserver(threshold: threshold) { [weak self] events in
            guard let self else { return }
            results.withLock { $0 = events }
            ready.store(true, ordering: .releasing)
        }
        do {
            try analyzer.add(request, withObserver: observer)
        } catch {
            unavailableReason = "could not add request: \(error.localizedDescription)"
            return
        }
        self.analyzer = analyzer
        self.observer = observer
        start()
    }

    private func start() {
        guard analyzer != nil, !running.load(ordering: .acquiring) else { return }
        running.store(true, ordering: .releasing)
        let t = Thread { [weak self] in self?.drainLoop() }
        t.name = "aura.soundanalysis.drain"
        t.qualityOfService = .userInitiated
        t.start()
        drain = t
    }

    public func stop() {
        running.store(false, ordering: .releasing)
        drain = nil
    }

    public func reset() {
        results.withLock { $0 = [] }
        ready.store(false, ordering: .releasing)
    }

    // MARK: - Render thread

    /// Hand one hop to the analyser. Never blocks, never allocates, and drops
    /// the hop rather than waiting if the consumer is behind.
    public func submit(_ samples: UnsafePointer<Float>, count: Int) {
        ring.write(samples, count)
    }

    /// The most recent classification. Safe to call from the render thread:
    /// it takes an uncontended lock around a pointer swap, never I/O.
    public func latest() -> [SoundEvent] {
        results.withLock { $0 }
    }

    // MARK: - Worker

    private func drainLoop() {
        let chunk = Int(sampleRate / 10)            // 100 ms per push
        var staging = [Float](repeating: 0, count: chunk)
        var framePosition: AVAudioFramePosition = 0

        while running.load(ordering: .acquiring) {
            guard ring.available >= chunk else {
                // Nothing to do. Sleeping beats spinning a core flat for a
                // result that only changes about once a second.
                Thread.sleep(forTimeInterval: 0.02)
                continue
            }
            let got = staging.withUnsafeMutableBufferPointer { p in
                ring.read(into: p.baseAddress!, chunk)
            }
            guard got == chunk, let analyzer, let format, let converter else { continue }

            guard let source = AVAudioPCMBuffer(pcmFormat: converter.inputFormat,
                                                frameCapacity: AVAudioFrameCount(chunk)) else { continue }
            source.frameLength = AVAudioFrameCount(chunk)
            staging.withUnsafeBufferPointer { src in
                source.floatChannelData![0].update(from: src.baseAddress!, count: chunk)
            }

            let outCapacity = AVAudioFrameCount(Double(chunk) * Self.analysisRate / Double(sampleRate)) + 16
            guard let converted = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: outCapacity) else { continue }
            var fed = false
            var error: NSError?
            converter.convert(to: converted, error: &error) { _, status in
                if fed { status.pointee = .noDataNow; return nil }
                fed = true
                status.pointee = .haveData
                return source
            }
            guard error == nil, converted.frameLength > 0 else { continue }

            analyzer.analyze(converted, atAudioFramePosition: framePosition)
            framePosition += AVAudioFramePosition(converted.frameLength)
        }
    }
}

// MARK: - Results

/// Receives Apple's classifications and translates them into AURA categories.
private final class ResultObserver: NSObject, SNResultsObserving, @unchecked Sendable {
    private let threshold: Float
    private let publish: ([SoundEvent]) -> Void

    init(threshold: Float, publish: @escaping ([SoundEvent]) -> Void) {
        self.threshold = threshold
        self.publish = publish
    }

    func request(_ request: SNRequest, didProduce result: SNResult) {
        guard let result = result as? SNClassificationResult else { return }

        // Several of Apple's classes can land on one AURA category -- `siren`,
        // `police_siren` and `ambulance_siren` are all one thing here. Take the
        // strongest rather than summing, which would invent confidence.
        var best: [SoundCategory: Float] = [:]
        for classification in result.classifications {
            guard let category = SoundCategory.fromAppleLabel(classification.identifier) else { continue }
            let confidence = Float(classification.confidence)
            if confidence > (best[category] ?? 0) { best[category] = confidence }
        }

        var events = best
            .filter { $0.value >= threshold }
            .map { SoundEvent($0.key, confidence: $0.value) }
        if events.isEmpty { events = [SoundEvent(.ambient, confidence: 0.4)] }
        events.sort { $0.confidence > $1.confidence }
        publish(events)
    }

    func request(_ request: SNRequest, didFailWithError error: Error) {}
    func requestDidComplete(_ request: SNRequest) {}
}

// MARK: - Apple's taxonomy -> AURA's

extension SoundCategory {
    /// Map one of Apple's 303 class identifiers onto an AURA category.
    ///
    /// Exact matches only, and no entry is here because its name merely looks
    /// close. Apple's list contains `church_bell`, `cowbell`, `wind_chime`,
    /// `belly_laugh` and `wind_instrument`; substring matching would file the
    /// first three under a safety-critical alarm and the last two under a laugh
    /// and the weather. The Python side learned this the expensive way -- see
    /// `resolve_alias` in `classification/taxonomy.py`, where a toothbrush
    /// raised a horn alert.
    ///
    /// Safety-critical categories are deliberately conservative: a sound only
    /// counts as an alarm, siren, horn or bell if Apple names it as one.
    static func fromAppleLabel(_ identifier: String) -> SoundCategory? {
        appleLabelMap[identifier]
    }

    static let appleLabelMap: [String: SoundCategory] = [
        // -- speech ------------------------------------------------------
        "speech": .humanSpeech,
        "shout": .humanSpeech,
        "yell": .humanSpeech,
        "whispering": .humanSpeech,
        "babble": .crowdSpeech,
        "chatter": .crowdSpeech,
        "crowd": .crowdSpeech,
        "children_shouting": .crowdSpeech,
        "applause": .crowdSpeech,

        // -- safety: only what Apple names explicitly ---------------------
        "car_horn": .vehicleHorn,
        "air_horn": .vehicleHorn,
        "siren": .emergencySiren,
        "ambulance_siren": .emergencySiren,
        "police_siren": .emergencySiren,
        "fire_engine_siren": .emergencySiren,
        "civil_defense_siren": .emergencySiren,
        "emergency_vehicle": .emergencySiren,
        "alarm_clock": .alarm,
        "smoke_detector": .alarm,
        "beep": .alarm,
        "door_bell": .alarm,
        "telephone_bell_ringing": .alarm,
        "bicycle_bell": .bicycleBell,
        "reverse_beeps": .warningSignal,
        "train_horn": .warningSignal,
        "train_whistle": .warningSignal,
        // A foghorn exists only to warn; it is named as such.
        "foghorn": .warningSignal,

        // -- vehicles -----------------------------------------------------
        "engine": .engineNoise,
        "engine_idling": .engineNoise,
        "engine_accelerating_revving": .engineNoise,
        "engine_knocking": .engineNoise,
        "engine_starting": .engineNoise,
        "traffic_noise": .generalTraffic,
        "car_passing_by": .generalTraffic,
        "bus": .generalTraffic,
        "truck": .generalTraffic,
        "motorcycle": .generalTraffic,
        "race_car": .generalTraffic,
        "vehicle_skidding": .generalTraffic,
        "train": .generalTraffic,
        "railroad_car": .generalTraffic,

        // -- machinery ----------------------------------------------------
        "air_conditioner": .mechanicalNoise,
        "mechanical_fan": .mechanicalNoise,
        "vacuum_cleaner": .mechanicalNoise,
        "chainsaw": .mechanicalNoise,
        "drill": .mechanicalNoise,
        "saw": .mechanicalNoise,
        "hammer": .mechanicalNoise,
        "sewing_machine": .mechanicalNoise,
        "blender": .mechanicalNoise,
        "microwave_oven": .mechanicalNoise,
        "power_tool": .mechanicalNoise,
        "lawn_mower": .mechanicalNoise,

        // -- music --------------------------------------------------------
        "music": .music,
        "singing": .music,
        "choir_singing": .music,
        "keyboard_musical": .music,
        "french_horn": .music,
        "guitar": .music,
        "piano": .music,
        "drum": .music,
        "violin_fiddle": .music,
        "trumpet": .music,
        "flute": .music,
        "saxophone": .music,
        "organ": .music,
        "accordion": .music,
        "banjo": .music,
        "cello": .music,
        "harmonica": .music,
        "ukulele": .music,

        // -- background ---------------------------------------------------
        "silence": .ambient,
        "wind": .ambient,
        "wind_noise_microphone": .ambient,
        "wind_rustling_leaves": .ambient,
        "rain": .ambient,
        "raindrop": .ambient,
        "stream_burbling": .ambient,
    ]
}
#endif
