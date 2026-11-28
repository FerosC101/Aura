"""Export the ECAPA speaker embedder for iOS, and prove the export is faithful.

The Python ECAPA backend holds an enrolled speaker 83% of the time at 5 dB on
held-out real voices, against 25% for the MFCC embedder the iPhone app runs
(docs/BENCHMARKS.md §3c). iOS has no built-in speaker model to borrow, so this
converts SpeechBrain's ECAPA-TDNN to Core ML.

Only the network is converted. SpeechBrain's front end -- a centred STFT, a
non-standard triangular filterbank, an utterance-wide 80 dB floor and sentence
mean normalisation -- is ported to Swift instead, because STFT does not convert
reliably and because the floor depends on the whole utterance. To make that
port mechanical rather than a reinterpretation, this script writes:

* ``ECAPA.mlpackage`` -- the network, float16, any length from 0.5 to 30 s.
* ``ecapa_fbank.bin`` -- SpeechBrain's exact 201x80 filterbank matrix, so the
  Swift side multiplies by the same numbers instead of re-deriving mel maths.
* ``ecapa_reference.json`` -- one clip's features and embedding, for a Swift
  test that the port reproduces them.

Then it checks, in order, everything that could make the phone worse than the
Python backend:

1. The NumPy front end below reproduces SpeechBrain's features.
2. The Core ML network reproduces PyTorch's embeddings at many lengths.
3. Front end + Core ML, end to end, scores the same as PyTorch ECAPA on
   LibriSpeech speakers the calibration never saw.

``frontend()`` is the specification the Swift port must match.

Usage::

    pip install 'aura-engine[speaker,torch]' coremltools pyarrow soundfile
    python scripts/eval_speech.py --download        # LibriSpeech, for step 3
    python scripts/export_ecapa_coreml.py
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import pathlib
import random
import sys
import warnings

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "ios" / "AuraApp" / "Resources" / "Speaker"

SR = 16000
N_FFT = 400          # 25 ms
HOP = 160            # 10 ms
N_MELS = 80
TOP_DB = 80.0
AMIN = 1e-10
MIN_FRAMES, MAX_FRAMES = 50, 3000     # 0.5 s .. 30 s


def frontend(x: np.ndarray, fbank: np.ndarray) -> np.ndarray:
    """SpeechBrain's Fbank + sentence mean normalisation, in plain NumPy.

    Returns (frames, 80). Every step is one the Swift port must reproduce:

    1. Centre: pad 200 zeros each side (``center=True``, ``pad_mode="constant"``).
    2. Frame: 400 samples every 160, times a *periodic* Hamming window.
    3. Power spectrum: |rfft|^2, 201 bins, no epsilon.
    4. Filterbank: multiply by SpeechBrain's matrix (exported, not re-derived --
       its triangles are symmetric about each centre, which a textbook mel
       filterbank is not).
    5. 10 * log10(max(x, 1e-10)).
    6. Floor everything at 80 dB below the loudest value in the *whole
       utterance*. Utterance-wide, so features depend on everything the lock
       has buffered, not on one frame.
    7. Subtract each band's mean over time (``std_norm`` is off: no scaling).
    """
    x = np.pad(np.asarray(x, dtype=np.float64), N_FFT // 2)
    n = 1 + (x.size - N_FFT) // HOP
    window = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
    frames = np.stack([x[i * HOP:i * HOP + N_FFT] for i in range(n)]) * window
    power = np.abs(np.fft.rfft(frames, n=N_FFT)) ** 2
    db = 10.0 * np.log10(np.maximum(power @ fbank, AMIN))
    db = np.maximum(db, db.max() - TOP_DB)
    return (db - db.mean(axis=0, keepdims=True)).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.reshape(-1), b.reshape(-1)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--skip-eval", action="store_true",
                    help="convert and check fidelity, but skip the LibriSpeech run")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")

    import coremltools as ct
    import torch

    from aura.speaker.ecapa import ECAPASpeakerEmbedder

    ecapa = ECAPASpeakerEmbedder(SR)
    if not ecapa.is_available:
        print(f"ECAPA unavailable: {ecapa.unavailable_reason}", file=sys.stderr)
        return 2
    mods = ecapa._model.mods

    # -- the filterbank, exactly as SpeechBrain builds it ---------------------
    fb = mods.compute_features.compute_fbanks
    cols = fb.all_freqs_mat.shape[1]
    fbank = fb._create_fbank_matrix(
        fb.f_central.repeat(cols, 1).transpose(0, 1),
        fb.band.repeat(cols, 1).transpose(0, 1),
    ).detach().numpy().astype(np.float64)
    assert fbank.shape == (N_FFT // 2 + 1, N_MELS), fbank.shape

    def speechbrain_features(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            f = mods.compute_features(torch.from_numpy(x).unsqueeze(0))
            return mods.mean_var_norm(f, torch.ones(1))[0].numpy()

    # -- convert the network --------------------------------------------------
    class Network(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, features):          # (1, T, 80) -> (1, 192)
            return self.net(features).squeeze(1)

    net = Network(mods.embedding_model.eval()).eval()
    example = torch.randn(1, 300, N_MELS)
    with contextlib.redirect_stderr(io.StringIO()):
        model = ct.convert(
            torch.jit.trace(net, example),
            inputs=[ct.TensorType(name="features",
                                  shape=(1, ct.RangeDim(MIN_FRAMES, MAX_FRAMES, default=300), N_MELS))],
            outputs=[ct.TensorType(name="embedding")],
            minimum_deployment_target=ct.target.iOS17,
            compute_precision=ct.precision.FLOAT16,
        )
    model.short_description = ("ECAPA-TDNN speaker embedding (SpeechBrain spkrec-ecapa-voxceleb). "
                               "Input: SpeechBrain Fbank features, sentence-mean normalised. "
                               "Output: 192-d embedding; L2-normalise before cosine scoring.")

    args.out.mkdir(parents=True, exist_ok=True)
    package = args.out / "ECAPA.mlpackage"
    model.save(str(package))
    fbank.astype("<f4").tofile(args.out / "ecapa_fbank.bin")
    print(f"wrote {package.relative_to(ROOT)} and ecapa_fbank.bin")

    def coreml_embed(feats: np.ndarray) -> np.ndarray:
        out = model.predict({"features": feats[None].astype(np.float32)})["embedding"]
        v = np.asarray(out, dtype=np.float32).reshape(-1)
        return v / np.linalg.norm(v)

    # -- fidelity on real speech ---------------------------------------------
    import eval_speech as ev

    if not ev.DEFAULT_DIR.exists():
        print("LibriSpeech absent -- fidelity checks need it "
              "(python scripts/eval_speech.py --download)", file=sys.stderr)
        return 2
    held_out = ev.load_clips(ev.DEFAULT_DIR, 12, 5, offset=12)

    worst_feat, worst_net, worst_end = 0.0, 1.0, 1.0
    for clips in held_out.values():
        for clip in clips[:2]:
            for secs in (1.5, 4.0, None):
                x = clip if secs is None else clip[:int(secs * SR)]
                if 1 + x.size // HOP > MAX_FRAMES:
                    x = x[:(MAX_FRAMES - 1) * HOP]
                ours, theirs = frontend(x, fbank), speechbrain_features(x)
                worst_feat = max(worst_feat, float(np.abs(ours - theirs).max()))
                with torch.no_grad():
                    ref = net(torch.from_numpy(theirs)[None]).numpy()
                worst_net = min(worst_net, cosine(coreml_embed(theirs), ref))
                worst_end = min(worst_end, cosine(coreml_embed(ours), ecapa.embed(x, SR)))

    print("\nfidelity, held-out LibriSpeech speakers, 1.5 s to 30 s:")
    print(f"  1. NumPy front end vs SpeechBrain      max diff {worst_feat:.1e} dB")
    print(f"  2. Core ML network vs PyTorch          worst cosine {worst_net:.6f}")
    print(f"  3. front end + Core ML vs Python ECAPA worst cosine {worst_end:.6f}")
    ok = worst_feat < 0.01 and worst_net > 0.9999 and worst_end > 0.9999

    # -- reference clip for the Swift test ------------------------------------
    first = next(iter(held_out.values()))[0][:int(3.0 * SR)]
    feats = frontend(first, fbank)
    (args.out / "ecapa_reference.json").write_text(json.dumps({
        "sample_rate": SR,
        "samples": [round(float(v), 7) for v in first],
        "features_first_frame": [round(float(v), 5) for v in feats[0]],
        "features_shape": list(feats.shape),
        "embedding": [round(float(v), 6) for v in coreml_embed(feats)],
    }))
    print("wrote ecapa_reference.json")

    if args.skip_eval:
        return 0 if ok else 1

    # -- the number that matters: does the phone path lock as well? ----------
    from aura.speaker.base import SpeakerIdentifier

    class CoreMLECAPA(SpeakerIdentifier):
        """What the phone will run: Swift front end + Core ML, here in Python."""
        name = "ecapa-coreml"
        dim = 192
        min_audio_seconds = 1.0
        impostor_prior = ecapa.impostor_prior
        z_threshold = ecapa.z_threshold

        def embed(self, samples, sample_rate):
            x = np.asarray(samples, dtype=np.float32).ravel()
            frames = 1 + x.size // HOP
            if frames < MIN_FRAMES:
                return None
            if frames > MAX_FRAMES:
                x = x[-(MAX_FRAMES - 1) * HOP:]
            return coreml_embed(frontend(x, fbank))

    phone = CoreMLECAPA()
    noises = ev.noise_bank(40, random.Random(7))
    for label, emb in (("PyTorch ECAPA", ecapa), ("phone path   ", phone)):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ev.person_lock(held_out, emb, noises, random.Random(7))
        rows = [r for r in buf.getvalue().splitlines() if r.startswith(("clean", "20 dB", "10 dB", "5 dB", "0 dB"))]
        print(f"\nPerson Lock, {label} (held-out speakers 13-24):")
        print("\n".join("  " + r for r in rows))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
