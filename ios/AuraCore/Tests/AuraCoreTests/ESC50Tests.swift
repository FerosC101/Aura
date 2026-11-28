#if canImport(SoundAnalysis)
import AVFoundation
import SoundAnalysis
import XCTest
@testable import AuraCore

/// Score the on-device classifiers on real recordings.
///
/// `scripts/eval_esc50.py` does this for the Python engine and found the DSP
/// classifier at 14% clip recall on ESC-50 fold 5, raising a safety-critical
/// category on 19.7% of audio containing none. This runs the *Swift* port and
/// the Apple backend over the same held-out fold, so the three numbers are
/// directly comparable and the device story is measured rather than assumed.
///
/// Skipped unless the dataset is present:
///
///     python scripts/eval_esc50.py --download
///
/// Fold 5 only -- the same held-out set the alias mapping was never tuned on.
final class ESC50Tests: XCTestCase {

    /// ESC-50 class -> the AURA category a correct answer would produce.
    /// Identical to TARGETS in eval_esc50.py, so the numbers line up.
    static let targets: [String: SoundCategory] = [
        "siren": .emergencySiren,
        "car_horn": .vehicleHorn,
        "engine": .engineNoise,
        "clock_alarm": .alarm,
        "vacuum_cleaner": .mechanicalNoise,
        "washing_machine": .mechanicalNoise,
        "chainsaw": .mechanicalNoise,
        "hand_saw": .mechanicalNoise,
        "helicopter": .mechanicalNoise,
    ]

    static var root: URL? {
        let url = URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent(".cache/aura/esc50/ESC-50-master")
        return FileManager.default.fileExists(atPath: url.appendingPathComponent("meta/esc50.csv").path)
            ? url : nil
    }

    /// (filename, esc-50 class) for one fold.
    static func clips(fold: Int) throws -> [(String, String)] {
        guard let root else { return [] }
        let csv = try String(contentsOf: root.appendingPathComponent("meta/esc50.csv"), encoding: .utf8)
        return csv.split(separator: "\n").dropFirst().compactMap { line in
            let f = line.split(separator: ",", omittingEmptySubsequences: false).map(String.init)
            guard f.count >= 4, Int(f[1]) == fold else { return nil }
            return (f[0], f[3])
        }
    }

    static func read(_ url: URL, rate: Double) -> [Float]? {
        guard let file = try? AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32,
                                          interleaved: false),
              let outFormat = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1),
              let converter = AVAudioConverter(from: file.processingFormat, to: outFormat),
              let input = AVAudioPCMBuffer(pcmFormat: file.processingFormat,
                                           frameCapacity: AVAudioFrameCount(file.length)),
              (try? file.read(into: input)) != nil
        else { return nil }

        let capacity = AVAudioFrameCount(Double(file.length) * rate / file.processingFormat.sampleRate) + 64
        guard let out = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: capacity) else { return nil }
        var fed = false
        var error: NSError?
        converter.convert(to: out, error: &error) { _, status in
            if fed { status.pointee = .noDataNow; return nil }
            fed = true; status.pointee = .haveData; return input
        }
        guard error == nil, let ch = out.floatChannelData else { return nil }
        return Array(UnsafeBufferPointer(start: ch[0], count: Int(out.frameLength)))
    }

    /// Run one clip through the Apple backend and return everything it fired.
    func categories(for samples: [Float], rate: Float) -> [SoundCategory: Float] {
        let classifier = SoundAnalysisClassifier(sampleRate: rate)
        guard classifier.isAvailable else { return [:] }
        defer { classifier.stop() }

        let hop = Int(rate / 50)
        var offset = 0
        var best: [SoundCategory: Float] = [:]
        let deadline = Date().addingTimeInterval(10)
        while offset + hop <= samples.count, Date() < deadline {
            samples.withUnsafeBufferPointer { p in
                classifier.submit(p.baseAddress! + offset, count: hop)
            }
            offset += hop
            if classifier.hasResult {
                for e in classifier.latest() where e.confidence > (best[e.category] ?? 0) {
                    best[e.category] = e.confidence
                }
            }
            Thread.sleep(forTimeInterval: 0.001)
        }
        // Let the last window land.
        let settle = Date().addingTimeInterval(1.5)
        while Date() < settle {
            if classifier.hasResult {
                for e in classifier.latest() where e.confidence > (best[e.category] ?? 0) {
                    best[e.category] = e.confidence
                }
            }
            Thread.sleep(forTimeInterval: 0.05)
        }
        return best
    }

    func testAppleBackendOnHeldOutFold() throws {
        try XCTSkipIf(Self.root == nil,
                      "ESC-50 absent; run: python scripts/eval_esc50.py --download")
        let root = Self.root!
        let all = try Self.clips(fold: 5)
        try XCTSkipIf(all.isEmpty, "no fold-5 clips found")

        let rate: Float = 44100
        var recalled = 0, total = 0
        var falseAlarms = 0, nonSafetyClips = 0
        var perClass: [String: (hit: Int, n: Int)] = [:]

        for (file, escClass) in all {
            guard let samples = Self.read(root.appendingPathComponent("audio/\(file)"),
                                          rate: Double(rate)) else { continue }
            let fired = categories(for: samples, rate: rate)

            if let want = Self.targets[escClass] {
                total += 1
                let hit = fired[want] != nil
                if hit { recalled += 1 }
                var e = perClass[escClass] ?? (0, 0)
                e.hit += hit ? 1 : 0; e.n += 1
                perClass[escClass] = e
            }

            // False alarms: a safety category firing on audio that is not one.
            let trueCategory = Self.targets[escClass]
            if trueCategory == nil || !trueCategory!.info.safetyCritical {
                nonSafetyClips += 1
                if fired.keys.contains(where: { $0.info.safetyCritical }) { falseAlarms += 1 }
            }
        }

        try XCTSkipIf(total == 0, "no target clips scored")

        print("\n== SoundAnalysis on ESC-50 fold 5 (held out) ==")
        for (k, v) in perClass.sorted(by: { $0.key < $1.key }) {
            print(String(format: "  %-18s %d/%d", (k as NSString).utf8String!, v.hit, v.n))
        }
        let recall = Double(recalled) / Double(total) * 100
        let fa = Double(falseAlarms) / Double(max(nonSafetyClips, 1)) * 100
        print(String(format: "  clip recall            %d/%d = %.0f%%", recalled, total, recall))
        print(String(format: "  safety false alarms    %d/%d = %.1f%%", falseAlarms, nonSafetyClips, fa))
        print("  Python, same fold: DSP 14%% recall / 19.7%% false alarms;"
              + " YAMNet 50%% / 0.5%%\n")

        // The bar: beat the DSP classifier the device ships with today. If this
        // ever drops below it, the backend is not worth its complexity.
        XCTAssertGreaterThan(recall, 14.0,
                             "Apple's classifier must beat the 14% the DSP classifier scores here")
        XCTAssertLessThan(fa, 19.7,
                          "and must raise fewer false safety alerts than the 19.7% it replaces")
    }
}
#endif
