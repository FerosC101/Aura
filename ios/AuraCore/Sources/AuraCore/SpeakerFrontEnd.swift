import Accelerate
import Foundation

/// SpeechBrain's ECAPA feature front end, ported exactly.
///
/// The ECAPA speaker network (`ECAPA.mlpackage`) was converted to Core ML on
/// its own; its front end was not, because STFT does not convert reliably and
/// because one step depends on the whole utterance. This is that front end. It
/// must reproduce SpeechBrain's features, not approximate them: the network was
/// trained on exactly these numbers, and a front end that is merely "a log-mel
/// filterbank" would quietly cost the accuracy measured in BENCHMARKS.md §3c.
///
/// The specification is `frontend()` in `scripts/export_ecapa_coreml.py`,
/// itself checked against SpeechBrain to within 0.001 dB. Step for step:
///
/// 1. Pad 200 zeros each side (SpeechBrain's `center=True`, constant padding).
/// 2. Frame: 400 samples every 160 (25 ms every 10 ms at 16 kHz), times a
///    *periodic* Hamming window.
/// 3. Power spectrum: |DFT|² over 201 bins, no epsilon.
/// 4. Multiply by SpeechBrain's own 201×80 filterbank, loaded from
///    `ecapa_fbank.bin` rather than re-derived: its triangles are symmetric
///    about each centre, unlike a textbook mel filterbank, and copying the
///    matrix is the only way to be sure of matching it.
/// 5. `10 * log10(max(x, 1e-10))`.
/// 6. Floor every value at 80 dB below the loudest value in the whole input.
/// 7. Subtract each band's mean over time. No variance scaling.
///
/// Steps 6 and 7 depend on the entire input, so this is a function of an
/// utterance, not a stream: call it on the buffered window Person Lock is
/// about to score, never frame by frame. Not for the render thread -- it
/// allocates, and a 30 s input is a few megabytes of intermediate buffers.
///
/// Why not `RealFFT`: vDSP's fast DFT only takes lengths of 1, 3, 5 or 15
/// times a power of two, and 400 = 25 × 16 is none of them. Padding to 512
/// would move every bin and break the match, so the DFT is done directly as
/// one matrix multiply against precomputed cosine and sine tables -- about 16
/// million multiply-adds per second of audio, which is nothing on the worker.
public final class SpeakerFrontEnd {
    public static let sampleRate: Float = 16000
    public static let nFFT = 400            // 25 ms
    public static let hop = 160             // 10 ms
    public static let bins = nFFT / 2 + 1   // 201
    public static let mels = 80
    public static let topDB: Float = 80
    public static let amin: Float = 1e-10

    /// The network's accepted range. Fewer frames than this is too little
    /// voice to embed; more is trimmed by the caller to the most recent part.
    public static let minFrames = 50        // 0.5 s
    public static let maxFrames = 3000      // 30 s

    private let window: [Float]
    /// nFFT × bins, row-major: `cosTable[t * bins + k] = cos(2π k t / nFFT)`.
    private let cosTable: [Float]
    private let sinTable: [Float]
    /// bins × mels, row-major, exactly as SpeechBrain builds it.
    private let filterbank: [Float]

    /// - Parameter filterbank: SpeechBrain's matrix, 201 × 80 row-major.
    public init(filterbank: [Float]) {
        precondition(filterbank.count == Self.bins * Self.mels,
                     "filterbank must be \(Self.bins)×\(Self.mels), got \(filterbank.count) values")
        self.filterbank = filterbank

        let n = Self.nFFT, b = Self.bins
        // Periodic Hamming (torch.hamming_window's default), not symmetric:
        // the denominator is N, not N - 1.
        window = (0..<n).map { Float(0.54 - 0.46 * cos(2 * Double.pi * Double($0) / Double(n))) }

        // Built in Double and rounded once, so table error does not compound
        // with the angle.
        var c = [Float](repeating: 0, count: n * b)
        var s = [Float](repeating: 0, count: n * b)
        for t in 0..<n {
            for k in 0..<b {
                let angle = 2 * Double.pi * Double(k * t % n) / Double(n)
                c[t * b + k] = Float(cos(angle))
                s[t * b + k] = Float(sin(angle))
            }
        }
        cosTable = c
        sinTable = s
    }

    /// Load the matrix written by `scripts/export_ecapa_coreml.py`
    /// (`ecapa_fbank.bin`: 201 × 80 little-endian float32).
    public convenience init?(filterbankURL: URL) {
        guard let data = try? Data(contentsOf: filterbankURL),
              data.count == Self.bins * Self.mels * MemoryLayout<Float>.size else { return nil }
        let values = data.withUnsafeBytes { raw in
            (0..<(Self.bins * Self.mels)).map {
                Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)))
            }
        }
        self.init(filterbank: values)
    }

    /// Frames SpeechBrain produces for `count` samples: `1 + count / hop`.
    public static func frameCount(samples count: Int) -> Int { 1 + count / hop }

    /// Features for one utterance of 16 kHz mono audio.
    ///
    /// - Returns: `frames × 80`, row-major, frame-major -- the layout the
    ///   Core ML model takes as `(1, frames, 80)`. Empty for empty input.
    public func features(_ samples: [Float]) -> (frames: Int, values: [Float]) {
        guard !samples.isEmpty else { return (0, []) }
        let n = Self.nFFT, hop = Self.hop, b = Self.bins, m = Self.mels
        let pad = n / 2

        // 1. Centre.
        var padded = [Float](repeating: 0, count: samples.count + 2 * pad)
        padded.replaceSubrange(pad..<(pad + samples.count), with: samples)
        let frames = 1 + (padded.count - n) / hop

        // 2. Frame and window.
        var framed = [Float](repeating: 0, count: frames * n)
        padded.withUnsafeBufferPointer { src in
            framed.withUnsafeMutableBufferPointer { dst in
                for f in 0..<frames {
                    vDSP_vmul(src.baseAddress! + f * hop, 1, window, 1,
                              dst.baseAddress! + f * n, 1, vDSP_Length(n))
                }
            }
        }

        // 3. Power spectrum: (frames × 400) · (400 × 201), twice.
        var re = [Float](repeating: 0, count: frames * b)
        var im = [Float](repeating: 0, count: frames * b)
        vDSP_mmul(framed, 1, cosTable, 1, &re, 1, vDSP_Length(frames), vDSP_Length(b), vDSP_Length(n))
        vDSP_mmul(framed, 1, sinTable, 1, &im, 1, vDSP_Length(frames), vDSP_Length(b), vDSP_Length(n))
        var power = [Float](repeating: 0, count: frames * b)
        vDSP_vmma(re, 1, re, 1, im, 1, im, 1, &power, 1, vDSP_Length(frames * b))

        // 4. Filterbank: (frames × 201) · (201 × 80).
        var mel = [Float](repeating: 0, count: frames * m)
        vDSP_mmul(power, 1, filterbank, 1, &mel, 1, vDSP_Length(frames), vDSP_Length(m), vDSP_Length(b))

        // 5. dB, clamped below at amin first.
        let count = Int32(frames * m)
        var floorValue = Self.amin
        vDSP_vthr(mel, 1, &floorValue, &mel, 1, vDSP_Length(count))
        var db = [Float](repeating: 0, count: frames * m)
        var c = count
        vvlog10f(&db, mel, &c)
        var ten: Float = 10
        vDSP_vsmul(db, 1, &ten, &db, 1, vDSP_Length(count))

        // 6. Utterance-wide floor, 80 dB under the peak.
        var peak: Float = 0
        vDSP_maxv(db, 1, &peak, vDSP_Length(count))
        var dbFloor = peak - Self.topDB
        vDSP_vthr(db, 1, &dbFloor, &db, 1, vDSP_Length(count))

        // 7. Per-band mean over time, subtracted. Each band is a column, so
        //    walk it with a stride of 80.
        db.withUnsafeMutableBufferPointer { p in
            for band in 0..<m {
                var mean: Float = 0
                vDSP_meanv(p.baseAddress! + band, vDSP_Stride(m), &mean, vDSP_Length(frames))
                var negative = -mean
                vDSP_vsadd(p.baseAddress! + band, vDSP_Stride(m), &negative,
                           p.baseAddress! + band, vDSP_Stride(m), vDSP_Length(frames))
            }
        }
        return (frames, db)
    }
}
