#if canImport(SoundAnalysis)
import AVFoundation
import SoundAnalysis
import XCTest
@testable import AuraCore

/// The Apple-backed classifier, on the same fixtures the DSP one is scored on.
///
/// The mapping tests are the important ones and they run everywhere. The
/// end-to-end test needs the real analyser and is tolerant about *what* it
/// finds, because Apple's model is not ours to pin: it asserts the plumbing
/// delivers results and that they are sane, not that a given clip scores a
/// given way.
final class SoundAnalysisTests: XCTestCase {

    // MARK: - The mapping

    func testEveryMappedLabelIsRealAndUnambiguous() throws {
        let request = try SNClassifySoundRequest(classifierIdentifier: .version1)
        let known = Set(request.knownClassifications)
        for (label, _) in SoundCategory.appleLabelMap {
            XCTAssertTrue(known.contains(label),
                          "'\(label)' is not one of Apple's \(known.count) classes -- a typo here "
                          + "means the category silently never fires")
        }
    }

    /// The expensive lesson from the Python side, ported.
    ///
    /// `resolve_alias` once matched on substrings and mapped a toothbrush to a
    /// vehicle horn and rain to a warning signal. Apple's list has the same
    /// traps -- `church_bell`, `cowbell`, `wind_chime`, `belly_laugh`,
    /// `wind_instrument` -- and none of them may reach a category, least of
    /// all a safety-critical one.
    func testLookalikeLabelsAreNotMapped() {
        for trap in ["bell", "church_bell", "cowbell", "wind_chime",
                     "wind_instrument", "belly_laugh", "french_horn_section"] {
            if let mapped = SoundCategory.fromAppleLabel(trap) {
                XCTAssertFalse(mapped.info.safetyCritical,
                               "'\(trap)' reaches safety-critical \(mapped.info.key)")
            }
        }
        XCTAssertNil(SoundCategory.fromAppleLabel("bell"))
        XCTAssertNil(SoundCategory.fromAppleLabel("church_bell"))
        XCTAssertNil(SoundCategory.fromAppleLabel("cowbell"))
    }

    func testSafetyCategoriesOnlyComeFromLabelsNamedAsSuch() {
        for (label, category) in SoundCategory.appleLabelMap where category.info.safetyCritical {
            let named = ["horn", "siren", "alarm", "beep", "bell", "emergency", "smoke", "whistle"]
                .contains { label.contains($0) }
            XCTAssertTrue(named, "'\(label)' maps to safety-critical \(category.info.key) "
                          + "without naming itself as one of those")
        }
    }

    func testTheCategoriesThatMatterAreReachable() {
        let reachable = Set(SoundCategory.appleLabelMap.values)
        for category in [SoundCategory.humanSpeech, .crowdSpeech, .vehicleHorn, .emergencySiren,
                         .alarm, .engineNoise, .generalTraffic, .mechanicalNoise, .music, .ambient] {
            XCTAssertTrue(reachable.contains(category),
                          "nothing Apple can say maps to \(category.info.key)")
        }
    }

    // MARK: - End to end

    func testClassifierStartsAndAnswersOnRealAudio() throws {
        let classifier = SoundAnalysisClassifier(sampleRate: 48000)
        try XCTSkipUnless(classifier.isAvailable,
                          "SoundAnalysis unavailable: \(classifier.unavailableReason ?? "?")")

        // A bundled demo scene: real enough to exercise the whole path, and the
        // same audio the DSP classifier is scored on.
        let scene = Fixture.scene("clinic")
        try XCTSkipIf(scene.isEmpty, "clinic.wav fixture missing")

        let hop = 960
        var offset = 0
        let deadline = Date().addingTimeInterval(20)
        while offset + hop <= scene.count, Date() < deadline {
            scene.withUnsafeBufferPointer { p in
                classifier.submit(p.baseAddress! + offset, count: hop)
            }
            offset += hop
            if classifier.hasResult { break }
            // Feed faster than real time but leave the worker room to run.
            Thread.sleep(forTimeInterval: 0.002)
        }

        XCTAssertTrue(classifier.hasResult,
                      "no classification after \(Double(offset) / 48000) s of audio")
        let events = classifier.latest()
        XCTAssertFalse(events.isEmpty)
        for e in events {
            XCTAssertGreaterThanOrEqual(e.confidence, 0)
            XCTAssertLessThanOrEqual(e.confidence, 1)
        }
        print("SoundAnalysis on clinic: "
              + events.map { "\($0.category.info.key) \(Int($0.confidence * 100))%" }.joined(separator: ", "))
        classifier.stop()
    }
}
#endif
#if canImport(SoundAnalysis)
import SoundAnalysis
import XCTest
@testable import AuraCore

/// The backend switch itself: on, off, and never silently half-on.
final class ClassifierSwitchTests: XCTestCase {

    func testNeuralIsOffUntilAskedFor() {
        let proc = AuraProcessor(sampleRate: 48000)
        XCTAssertNil(proc.neural, "a fresh processor must use the DSP classifier")
    }

    func testEnableAndDisable() throws {
        let proc = AuraProcessor(sampleRate: 48000)
        let reason = proc.useNeuralClassifier(true)
        try XCTSkipUnless(reason == nil, "SoundAnalysis unavailable here: \(reason!)")
        XCTAssertNotNil(proc.neural)
        XCTAssertTrue(proc.neural!.isAvailable)

        proc.useNeuralClassifier(false)
        XCTAssertNil(proc.neural, "disabling must release the analyser and its thread")
    }

    /// The scripted scenes are the demo, and they must keep the classifier that
    /// was built for them. Apple's model hears a television in the clinic scene
    /// and misses the synthesised doctor, so switching it on there would make
    /// the demo worse -- see BENCHMARKS §1a and §1b.
    func testDemoSceneStillScoresWithTheDSPClassifier() {
        let proc = AuraProcessor(sampleRate: 48000)
        XCTAssertNil(proc.neural)
        let scene = Fixture.scene("clinic")
        guard !scene.isEmpty else { return XCTFail("clinic fixture missing") }

        var fired = Set<SoundCategory>()
        let hop = proc.hop
        var out = [Float](repeating: 0, count: hop)
        var i = 0
        while i + hop <= scene.count {
            scene.withUnsafeBufferPointer { s in
                out.withUnsafeMutableBufferPointer { o in
                    proc.processHop(s.baseAddress! + i, o.baseAddress!)
                }
            }
            for c in proc.snapshot().sounds.map(\.category) { fired.insert(c) }
            i += hop
        }
        XCTAssertTrue(fired.contains(.humanSpeech),
                      "the DSP classifier must still hear the doctor in the demo scene")
    }
}
#endif
