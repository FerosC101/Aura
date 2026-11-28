import Foundation
import XCTest
@testable import AuraCore

/// The ECAPA front end must reproduce SpeechBrain's features, not approximate
/// them -- the network was trained on exactly these numbers.
///
/// The reference comes from `scripts/export_ecapa_coreml.py`, which checks its
/// own NumPy front end against SpeechBrain before writing it. When this was
/// written the Swift port matched SpeechBrain to 0.00076 dB on real speech
/// from 0.6 s to 16 s, with every frame count equal.
final class SpeakerFrontEndTests: XCTestCase {

    static var speakerDir: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("AuraApp/Resources/Speaker")
    }

    func frontEnd() throws -> SpeakerFrontEnd {
        let url = Self.speakerDir.appendingPathComponent("ecapa_fbank.bin")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: url.path),
                          "run scripts/export_ecapa_coreml.py to generate ecapa_fbank.bin")
        return try XCTUnwrap(SpeakerFrontEnd(filterbankURL: url))
    }

    func testMatchesTheReferenceClip() throws {
        let fe = try frontEnd()
        let url = Self.speakerDir.appendingPathComponent("ecapa_reference.json")
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
        let samples = (json["samples"] as! [NSNumber]).map(\.floatValue)
        let shape = json["features_shape"] as! [Int]
        let firstFrame = (json["features_first_frame"] as! [NSNumber]).map(\.floatValue)

        let (frames, values) = fe.features(samples)
        XCTAssertEqual(frames, shape[0], "frame count differs from SpeechBrain's")
        XCTAssertEqual(values.count, shape[0] * shape[1])
        for band in 0..<SpeakerFrontEnd.mels {
            XCTAssertEqual(values[band], firstFrame[band], accuracy: 0.01,
                           "band \(band) of the first frame")
        }
    }

    /// `1 + samples / hop`, as SpeechBrain's centred STFT produces.
    func testFrameCount() throws {
        let fe = try frontEnd()
        for n in [1, 159, 160, 161, 16000, 24001] {
            XCTAssertEqual(fe.features([Float](repeating: 0.1, count: n)).frames,
                           SpeakerFrontEnd.frameCount(samples: n), "for \(n) samples")
        }
        XCTAssertEqual(SpeakerFrontEnd.frameCount(samples: 16000), 101)
    }

    /// Silence floors every value at the same level, so mean normalisation
    /// leaves zeros. NaN or infinity here would poison the embedding.
    func testSilenceIsFiniteAndZero() throws {
        let (frames, values) = try frontEnd().features([Float](repeating: 0, count: 16000))
        XCTAssertEqual(frames, 101)
        XCTAssertTrue(values.allSatisfy { $0.isFinite })
        XCTAssertTrue(values.allSatisfy { abs($0) < 1e-5 })
    }

    /// Steps 6 and 7 are utterance-wide, so each band must average to zero
    /// over time.
    func testBandsAreMeanNormalised() throws {
        var rng = SystemRandomNumberGenerator()
        let x = (0..<32000).map { _ in Float.random(in: -0.3...0.3, using: &rng) }
        let (frames, values) = try frontEnd().features(x)
        for band in 0..<SpeakerFrontEnd.mels {
            let mean = stride(from: band, to: values.count, by: SpeakerFrontEnd.mels)
                .reduce(Float(0)) { $0 + values[$1] } / Float(frames)
            XCTAssertEqual(mean, 0, accuracy: 1e-3, "band \(band)")
        }
    }

    func testRejectsAWrongSizedFilterbank() {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("short_fbank.bin")
        try? Data(count: 100).write(to: url)
        XCTAssertNil(SpeakerFrontEnd(filterbankURL: url))
    }
}
