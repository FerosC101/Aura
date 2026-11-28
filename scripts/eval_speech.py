"""Validate the speech path on real voices.

`eval_speaker.py` scores Person Lock on four voices from `aura/demo/synth.py`
-- a source-filter model with no consonants, no room and no microphone. It
reports 4/4. `eval_esc50.py` showed what that kind of number is worth: the
classifier scored 13/13 on the synthesiser and 19% on real recordings.

Person Lock is the engine under Voice Focus, the app's flagship feature and
the one the assistive-listening positioning rests on. ESC-50 cannot test it --
it contains no speech by design -- so until now nothing had.

This uses LibriSpeech (real read speech, 40 speakers in dev-clean) and mixes
it with ESC-50 noise, because the claim is not "tell two voices apart in a
quiet room". It is "hold the person in front of you when a room is talking".

Four measurements:

1. **Embedder separability** -- same-speaker against different-speaker
   similarity over real voices, reported as an equal error rate rather than
   the overlap/no-overlap check the synthetic script uses.
2. **Person Lock, clean** -- enrol a speaker, then accept them and reject
   everyone else on held-out utterances.
3. **Person Lock in noise** -- the same, at a range of SNRs against real
   ESC-50 backgrounds. This is the number that matters.
4. **Speech detection** -- whether the classifier calls real speech
   `human_speech` at all, which ESC-50 could not tell us.

Usage::

    python scripts/eval_speech.py --download      # LibriSpeech dev-clean, 337 MB
    python scripts/eval_speech.py --speakers 12
"""
from __future__ import annotations

import argparse
import pathlib
import random
import sys
import urllib.request
from collections import defaultdict

import numpy as np
import soundfile as sf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from aura.classification.dsp_classifier import DSPSoundClassifier  # noqa: E402
from aura.speaker.person_lock import PersonLockManager  # noqa: E402
from aura.speaker.spectral_embedder import SpectralSpeakerEmbedder  # noqa: E402
from aura.types import AudioFrame  # noqa: E402

SR = 16000
HOP = 320
DATA_URL = ("https://huggingface.co/datasets/openslr/librispeech_asr/"
            "resolve/main/clean/validation/0000.parquet")
DEFAULT_DIR = pathlib.Path.home() / ".cache" / "aura" / "librispeech" / "dev-clean.parquet"
ESC50_DIR = pathlib.Path.home() / ".cache" / "aura" / "esc50" / "ESC-50-master"

#: Signal-to-noise ratios to sweep, in dB. 20 is a quiet office, 10 a busy
#: room, 5 a loud cafe, 0 a voice no louder than everything around it -- which
#: is exactly the situation the product claims to solve.
SNRS = (20, 10, 5, 0)


# --------------------------------------------------------------------------
# Corpora
# --------------------------------------------------------------------------

def fetch(dest: pathlib.Path) -> None:
    """Fetch LibriSpeech dev-clean.

    From Hugging Face rather than openslr.org: the canonical host was refusing
    connections when this was written, and the HF copy is one parquet file
    instead of a 337 MB tarball to unpack.
    """
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading LibriSpeech dev-clean (326 MB) -> {dest}")
    urllib.request.urlretrieve(DATA_URL, dest)  # noqa: S310  (fixed URL)


def load_clips(path: pathlib.Path, speakers: int, per_speaker: int, offset: int = 0
               ) -> dict[str, list[np.ndarray]]:
    """{speaker id: [waveforms]}, longest utterances first.

    Longest first because a 1.3 s "chapter two" carries far less of a voice
    than ten seconds of connected speech, and the embedder should be judged on
    material a real enrolment would plausibly use.
    """
    import io

    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["speaker_id", "audio"])
    rows: dict[str, list[bytes]] = defaultdict(list)
    for speaker, audio in zip(table["speaker_id"].to_pylist(),
                              table["audio"].to_pylist(), strict=True):
        rows[str(speaker)].append(audio["bytes"])

    out: dict[str, list[np.ndarray]] = {}
    for speaker in sorted(rows)[offset:offset + speakers]:
        blobs = sorted(rows[speaker], key=len, reverse=True)[:per_speaker]
        waves = []
        for blob in blobs:
            x, rate = sf.read(io.BytesIO(blob), dtype="float32", always_2d=False)
            if x.ndim > 1:
                x = x.mean(axis=1)
            assert rate == SR, f"expected {SR} Hz, got {rate}"
            waves.append(np.ascontiguousarray(x, dtype=np.float32))
        out[speaker] = waves
    return out


def noise_bank(limit: int, rng: random.Random) -> list[np.ndarray]:
    """Real backgrounds from ESC-50, resampled to 16 kHz.

    Deliberately not the synthesiser: mixing real speech with synthetic babble
    would only half-answer the question.
    """
    meta = ESC50_DIR / "meta" / "esc50.csv"
    if not meta.exists():
        return []
    import csv

    from scipy.signal import resample_poly
    wanted = {"crowd", "chatter", "babble", "vacuum_cleaner", "washing_machine",
              "engine", "airplane", "train", "helicopter", "rain", "wind"}
    rows = [r for r in csv.DictReader(meta.open()) if r["category"] in wanted]
    rng.shuffle(rows)
    out = []
    for r in rows[:limit]:
        x, rate = sf.read(ESC50_DIR / "audio" / r["filename"], dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        g = np.gcd(int(rate), SR)
        out.append(resample_poly(x, SR // g, int(rate) // g).astype(np.float32))
    return out


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Add noise to speech at a given SNR, measured over active speech only.

    Measuring over the whole utterance would let leading silence drag the
    speech level down and quietly make every mix noisier than it claims.
    """
    active = speech[np.abs(speech) > 0.01]
    s_rms = float(np.sqrt(np.mean(active ** 2))) if active.size else 1e-6
    if noise.size < speech.size:
        noise = np.tile(noise, int(np.ceil(speech.size / noise.size)))
    noise = noise[:speech.size]
    n_rms = float(np.sqrt(np.mean(noise ** 2))) + 1e-9
    target = s_rms / (10 ** (snr_db / 20))
    return np.clip(speech + noise * (target / n_rms), -1.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------
# 1. Embedder separability
# --------------------------------------------------------------------------

def separability(clips: dict[str, list[np.ndarray]], emb) -> None:
    vecs = {(s, i): emb.embed(c, SR) for s, cs in clips.items() for i, c in enumerate(cs)}
    same = [emb.similarity(vecs[(s, i)], vecs[(s, j)])
            for s, cs in clips.items()
            for i in range(len(cs)) for j in range(i + 1, len(cs))]
    diff = [emb.similarity(vecs[(a, i)], vecs[(b, j)])
            for a in clips for b in clips if a < b
            for i in range(len(clips[a])) for j in range(len(clips[b]))]

    eer, threshold = eer_from(same, diff)
    print("\n" + "=" * 78)
    print("1. EMBEDDER SEPARABILITY ON REAL VOICES")
    print("=" * 78)
    print(f"  same-speaker   mean {np.mean(same):.4f}   min {np.min(same):.4f}  ({len(same)} pairs)")
    print(f"  diff-speaker   mean {np.mean(diff):.4f}   max {np.max(diff):.4f}  ({len(diff)} pairs)")
    print(f"  overlap        {'NO -- cleanly separated' if np.min(same) > np.max(diff) else 'YES'}")
    print(f"  equal error    {eer:.1f}%  at similarity {threshold:.4f}")
    print("  synthetic voices in eval_speaker.py: no overlap, EER 0%")


def eer_from(same: list[float], diff: list[float]) -> tuple[float, float]:
    """Equal error rate, scanning every candidate threshold."""
    s = np.asarray(same, dtype=float)
    d = np.asarray(diff, dtype=float)
    thresholds = np.unique(np.concatenate([s, d]))
    best_gap, eer, chosen = np.inf, 50.0, 0.0
    for t in thresholds:
        far = float(np.mean(d >= t))       # impostors wrongly accepted
        frr = float(np.mean(s < t))        # genuine wrongly rejected
        gap = abs(far - frr)
        if gap < best_gap:
            best_gap, eer, chosen = gap, (far + frr) / 2 * 100, float(t)
    return eer, chosen


# --------------------------------------------------------------------------
# 2 & 3. Person Lock, clean and in noise
# --------------------------------------------------------------------------

def run_lock(mgr: PersonLockManager, signal: np.ndarray) -> bool:
    """Drive the lock over one utterance; did it end up locked?"""
    mgr.reset()
    state = None
    for i in range(0, signal.size - HOP, HOP):
        state = mgr.update(signal[i:i + HOP], True)
    return bool(state and state.active)


def person_lock(clips: dict[str, list[np.ndarray]], emb, noises: list[np.ndarray],
                rng: random.Random) -> None:
    speakers = sorted(clips)
    print("\n" + "=" * 78)
    print("2. PERSON LOCK ON REAL VOICES")
    print("=" * 78)
    print(f"{'SNR':<12}{'target locked':>16}{'impostor rejected':>20}{'accuracy':>12}")
    print("-" * 78)

    conditions: list[tuple[str, float | None]] = [("clean", None)]
    conditions += [(f"{snr} dB SNR", float(snr)) for snr in SNRS] if noises else []

    for label, snr in conditions:
        accepted = rejected = targets = impostors = 0
        for target in speakers:
            mgr = PersonLockManager(emb, SR)
            # Enrol on the two longest clips, test on the rest: never score a
            # system on the audio it was enrolled with.
            profile = mgr.enrol(target, clips[target][:2], SR)
            mgr.select(profile.id)

            for held_out in clips[target][2:]:
                sig = held_out if snr is None else mix_at_snr(held_out, rng.choice(noises), snr)
                targets += 1
                accepted += run_lock(mgr, sig)

            for other in speakers:
                if other == target:
                    continue
                sig = clips[other][2] if len(clips[other]) > 2 else clips[other][-1]
                if snr is not None:
                    sig = mix_at_snr(sig, rng.choice(noises), snr)
                impostors += 1
                rejected += not run_lock(mgr, sig)

        ta = accepted / max(targets, 1) * 100
        tr = rejected / max(impostors, 1) * 100
        acc = (accepted + rejected) / max(targets + impostors, 1) * 100
        print(f"{label:<12}{accepted}/{targets} = {ta:>5.0f}%{rejected:>9}/{impostors} = {tr:>5.0f}%"
              f"{acc:>11.0f}%")
    print("-" * 78)
    print("  eval_speaker.py, four synthetic voices, no noise: 4/4 = 100%")


# --------------------------------------------------------------------------
# 4. Does the classifier know real speech when it hears it?
# --------------------------------------------------------------------------

def speech_detection(clips: dict[str, list[np.ndarray]], noises: list[np.ndarray],
                     rng: random.Random) -> None:
    print("\n" + "=" * 78)
    print("4. SPEECH DETECTION -- the gap ESC-50 could not reach")
    print("=" * 78)
    print(f"{'condition':<14}{'human_speech':>14}{'crowd_speech':>14}   top confusion")
    print("-" * 78)

    conditions: list[tuple[str, float | None]] = [("clean", None)]
    conditions += [(f"{snr} dB SNR", float(snr)) for snr in (10, 0)] if noises else []

    for label, snr in conditions:
        tally: dict[str, int] = defaultdict(int)
        scored = 0
        for cs in clips.values():
            for clip in cs[:2]:
                sig = clip if snr is None else mix_at_snr(clip, rng.choice(noises), snr)
                clf = DSPSoundClassifier(SR)
                for i in range(0, sig.size - HOP, HOP):
                    events = clf.classify(AudioFrame(sig[i:i + HOP], SR, sequence=i // HOP))
                    if i // HOP < 25:
                        continue
                    scored += 1
                    for e in events:
                        tally[e.category] += 1
        n = max(scored, 1)
        hs = tally.get("human_speech", 0) / n * 100
        cs_ = tally.get("crowd_speech", 0) / n * 100
        other = sorted(((k, v / n * 100) for k, v in tally.items()
                        if k not in ("human_speech", "crowd_speech", "ambient")),
                       key=lambda kv: -kv[1])[:2]
        txt = ", ".join(f"{k} {v:.0f}%" for k, v in other) or "--"
        print(f"{label:<14}{hs:>13.0f}%{cs_:>13.0f}%   {txt}")
    print("-" * 78)
    print("  Frame rates, not clip recall: the share of scored frames in which")
    print("  the category fired. On the synthesiser human_speech reaches 93%.")


# --------------------------------------------------------------------------

def threshold_sweep(clips: dict[str, list[np.ndarray]], emb, noises: list[np.ndarray],
                    rng: random.Random) -> None:
    """Is the lock mis-tuned, or is the embedder simply not good enough?

    Person Lock fires on a standardised margin above the impostor
    distribution, with Z_THRESHOLD (1.5 originally, now 1.0). If accepting the enrolled speaker
    only needs a lower bar, that is a one-line fix. If no threshold gives a
    usable pair of rates, the embedder caps what any threshold can do and the
    fix is a better model, not a better number.
    """
    print("\n" + "=" * 78)
    print("3. THRESHOLD SWEEP -- tuning problem or model problem?")
    print("=" * 78)
    print(f"{'z-threshold':<14}{'target locked':>16}{'impostor rejected':>20}{'balanced':>11}")
    print("-" * 78)
    speakers = sorted(clips)
    for z in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        accepted = rejected = targets = impostors = 0
        for target in speakers:
            mgr = PersonLockManager(emb, SR, z_threshold=z)
            profile = mgr.enrol(target, clips[target][:2], SR)
            mgr.select(profile.id)
            for held_out in clips[target][2:]:
                targets += 1
                accepted += run_lock(mgr, held_out)
            for other in speakers:
                if other == target:
                    continue
                impostors += 1
                rejected += not run_lock(mgr, clips[other][2])
        ta = accepted / max(targets, 1) * 100
        tr = rejected / max(impostors, 1) * 100
        print(f"{z:<14.2f}{accepted}/{targets} = {ta:>5.0f}%{rejected:>9}/{impostors} = {tr:>5.0f}%"
              f"{(ta + tr) / 2:>10.0f}%")
    print("-" * 78)
    print("  Balanced = mean of the two rates, so rejecting everyone scores 50.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=pathlib.Path, default=DEFAULT_DIR)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--speakers", type=int, default=12)
    ap.add_argument("--offset", type=int, default=0,
                    help="skip this many speakers first -- 12 gives a set the default run never saw")
    ap.add_argument("--per-speaker", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--speaker-backend", choices=("spectral", "ecapa"), default="spectral",
                    help="embedder under Person Lock: built-in MFCC statistics, or ECAPA-TDNN")
    args = ap.parse_args()

    if args.download:
        fetch(args.dataset)
    if not args.dataset.exists():
        print(f"no LibriSpeech at {args.dataset}\nrun with --download", file=sys.stderr)
        return 2

    rng = random.Random(args.seed)
    clips = load_clips(args.dataset, args.speakers, args.per_speaker, args.offset)
    clips = {s: cs for s, cs in clips.items() if len(cs) >= 3}
    if len(clips) < 2:
        print("not enough speakers with 3+ utterances", file=sys.stderr)
        return 2

    noises = noise_bank(40, rng)
    total = sum(len(c) for c in clips.values())
    secs = sum(len(x) for cs in clips.values() for x in cs) / SR
    print(f"LibriSpeech dev-clean: {len(clips)} speakers, {total} utterances, {secs/60:.1f} min")
    print(f"ESC-50 backgrounds: {len(noises)}" if noises
          else "ESC-50 absent -- clean conditions only "
               "(python scripts/eval_esc50.py --download)")

    if args.speaker_backend == "ecapa":
        from aura.speaker.ecapa import ECAPASpeakerEmbedder
        emb = ECAPASpeakerEmbedder(SR)
        if not emb.is_available:
            print(f"ECAPA unavailable: {emb.unavailable_reason}\n"
                  "install with: pip install 'aura-engine[speaker,torch]'", file=sys.stderr)
            return 2
    else:
        emb = SpectralSpeakerEmbedder(SR)
    print(f"speaker backend: {emb.name}")
    separability(clips, emb)
    person_lock(clips, emb, noises, rng)
    threshold_sweep(clips, emb, noises, rng)
    speech_detection(clips, noises, rng)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
