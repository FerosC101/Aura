# Benchmarks

Every number in the README comes from a script in `scripts/`. All of them are
reproducible on a clean checkout with no model downloads.

Measured on an Apple M-series laptop, Python 3.12, 16 kHz / 20 ms blocks unless
stated otherwise.

```bash
python scripts/eval_classifier.py    # sound-event detection
python scripts/eval_separation.py    # stream routing + interference rejection
python scripts/eval_speaker.py       # Person Lock verification
python scripts/eval_name.py          # Name Awareness
python scripts/bench_end_to_end.py [scene]
```

## A note on the test signals

The sources are procedurally synthesized (`aura/demo/synth.py`) rather than
recorded. This is a real limitation and the numbers should be read with it in
mind — see [LIMITATIONS.md](LIMITATIONS.md). It buys three things that matter
for a reference implementation: ground truth is exact, the suite ships without
audio fixtures, and the demo is reproducible anywhere.

The synthesis is physically motivated rather than arbitrary. Speech is a
source-filter model with a jittered glottal pulse train through formant
resonators and a syllabic envelope. Sirens sweep their pitch; horns hold theirs.
Engines are a low harmonic stack with combustion noise. Words are trajectories
through vowel space, which is what makes keyword spotting testable at all.

---

## 1. Sound-event classification

`scripts/eval_classifier.py` runs each isolated source through the classifier
and reports the fraction of frames in which the true source was detected, plus
any other category firing in more than 30% of frames.

```
recall 13/13 sources   |   7 false-positive pairs above 30%
```

All 13 non-ambient categories are detected in at least 50% of frames; most
exceed 95%. Cost: **0.4 ms per frame**, about 2% of a 20 ms real-time budget.

Remaining confusions, and why they are tolerable:

| Confusion | Why |
|---|---|
| `warning_signal` / `bicycle_bell` → `ambient` | Both are duty-cycled; ambient is genuinely what is there during the gaps. |
| `warning_signal` / `bicycle_bell` → `vehicle_horn` | All are tonal events, and all three are safety-critical, so the policy outcome is identical. |
| `music` → `crowd_speech` / `engine_noise` | The synthetic chord organ is spectrally close to babble. A trained model is the fix. |

The detectors were tuned against measured feature distributions, not guessed.
Two findings drove the design:

- **Bin-wise spectral flatness is useless here** — it saturated near 0.00 for
  every source. Replaced with flatness over log-spaced band power *densities*,
  which restored a usable 0.00–0.43 spread.
- **Autocorrelation pitch tracking octave-errors on loud tones.** It reported
  *more* pitch variation for a steady horn (65 Hz) than for a sweeping siren
  (45 Hz) — the opposite of the truth. Replaced with dominant-spectral-peak
  tracking, which gives horn 50 Hz and siren 550 Hz. That single feature is
  what separates the two.

### 1a. The same classifier on real recordings

`scripts/eval_esc50.py` scores the classifier on [ESC-50][esc50]: 2000 field
recordings, 50 classes, five seconds each. Every number above is measured on
audio from `aura/demo/synth.py` — the generators the thresholds were tuned
against — so it reports self-consistency. This reports accuracy.

```bash
python scripts/eval_esc50.py --download      # ~600 MB, cached outside the repo
python scripts/eval_esc50.py --control       # methodology check, see below
```

**Clip recall: 70/360 = 19%**, against 13/13 on the synthesiser.

| ESC-50 class | AURA category | Recall | Top confusion |
|---|---|---:|---|
| `engine` | `engine_noise` | **32/40** | `general_traffic` 18/40 |
| `siren` | `emergency_siren` | **24/40** | `vehicle_horn` 13/40 |
| `hand_saw` | `mechanical_noise` | 9/40 | `general_traffic` 36/40 |
| `clock_alarm` | `alarm` | 2/40 | `emergency_siren` 22/40 |
| `chainsaw` | `mechanical_noise` | 2/40 | `music` 31/40 |
| `helicopter` | `mechanical_noise` | 1/40 | `engine_noise` 29/40 |
| `car_horn` | `vehicle_horn` | **0/40** | `engine_noise` 20/40 |
| `vacuum_cleaner` | `mechanical_noise` | 0/40 | `general_traffic` 29/40 |
| `washing_machine` | `mechanical_noise` | 0/40 | `music` 29/40 |

Only `engine_noise` and `emergency_siren` survive contact with real audio.
`car_horn` — safety-critical, and 100% recall on the synthesiser — is never
once detected in 40 real recordings.

**The false alarms are the more serious half.** On the 1880 clips that are not
a safety-critical sound, a safety category fired on **320 = 17%**:

| Real sound | Heard as | Rate |
|---|---|---:|
| `rooster` | `emergency_siren` | 38/40 |
| `crying_baby` | `emergency_siren` | 34/40 |
| `cat` | `emergency_siren` | 21/40 |
| `laughing` | `emergency_siren` | 17/40 |
| `door_wood_knock` | `approaching_vehicle` | 17/40 |
| `dog`, `hen` | `emergency_siren` | 15/40 each |

A device that misses the horn and then shouts *siren* at a crying baby is
failing in both directions at once. The pitch-peak feature that cleanly
separates horn from siren on synthetic tones (50 Hz vs 550 Hz, above) does not
survive real recordings, where animal and infant vocalisations sweep through
the same range a siren does.

**This is a classifier result, not a harness artefact.** `--control` pushes
`aura/demo/synth.py` through this script's own path — resample to 16 kHz, RMS
levelling, active-frame gating — and reproduces **13/13, levelling changing
nothing**. If that control ever drops below 13/13, fix the harness before
reading anything else on this page.

Methodology: clips are downmixed, resampled 44.1 → 16 kHz, and RMS-normalised
to −20 dBFS, because the DSP classifier reads absolute level in places and on
device an AGC does this job. Frames within 30 dB of the clip's 90th-percentile
frame are scored, so the silence ESC-50 pads clips with does not drown a
half-second horn. A clip counts as recalled when the true category fires in
≥50% of scored frames, matching `eval_classifier.py`.

**What ESC-50 cannot reach.** It contains no speech and no music by design, so
eight categories get no coverage here: `human_speech`, `crowd_speech`,
`announcement`, `music`, `general_traffic`, `approaching_vehicle`,
`bicycle_bell`, `warning_signal`. Person Lock and Name Awareness sit on the
speech path and are therefore still validated only against the synthesiser.
UrbanSound8K reaches `general_traffic` and street music; speech needs
LibriSpeech or AMI.

[esc50]: https://github.com/karolpiczak/ESC-50

### 1b. The ONNX backend on the same recordings

The DSP classifier's numbers above are what ships by default. The ONNX backend
hosts YAMNet behind the same interface:

```bash
mkdir -p ~/.cache/aura/models && cd ~/.cache/aura/models
curl -L -o yamnet.onnx https://huggingface.co/andrelgomes/yamnet-onnx/resolve/main/yamnet.onnx
curl -L -O https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv

python scripts/eval_esc50.py --backend onnx          # uses that path by default
aura live --classifier onnx --classifier-model ~/.cache/aura/models/yamnet.onnx
```

**ESC-50 fold 5, held out, identical clips through both backends:**

| | DSP (default) | YAMNet (ONNX) |
|---|---:|---:|
| Clip recall | 10/72 = **14%** | 36/72 = **50%** |
| Safety-critical false alarms | 74/376 = **19.7%** | 2/376 = **0.5%** |

Recall 3.6× better; false alerts 39× fewer. Per class, held out:

| ESC-50 class | AURA category | DSP | YAMNet |
|---|---|---:|---:|
| `clock_alarm` | `alarm` | 0/8 | **8/8** |
| `hand_saw` | `mechanical_noise` | 0/8 | **6/8** |
| `engine` | `engine_noise` | 6/8 | 5/8 |
| `siren` | `emergency_siren` | 3/8 | **5/8** |
| `vacuum_cleaner` | `mechanical_noise` | 0/8 | **5/8** |
| `chainsaw` | `mechanical_noise` | 1/8 | **4/8** |
| `car_horn` | `vehicle_horn` | 0/8 | **3/8** |
| `helicopter`, `washing_machine` | `mechanical_noise` | 0/8 | 0/8 |

**Development discipline.** Choosing which AudioSet names map onto the taxonomy
is tuning, and tuning against the set you then report is how the synthetic
numbers in §1 came to mean nothing. So the alias work was done on folds 1–4 and
fold 5 was not looked at until the mapping was frozen. Folds 1–4 score
145/288 = 50% recall at 0.5% false alarms; fold 5 scores 50% and 0.5%. The
agreement is the evidence that the mapping generalises rather than memorises.
Keep fold 5 held out for the next round too.

**What is still weak, honestly:**

- **`vehicle_horn` is the worst safety-critical class at 3/8**, usually lost to
  `engine_noise` — a horn in traffic is heard over an engine, and YAMNet
  reports the louder one. For a device whose job is to let a horn through,
  this is the number to improve next.
- `emergency_siren` also fires `alarm` on 4/8 siren clips. Both are
  safety-critical and both resolve to "keep audible", so the policy outcome is
  unchanged; it costs a correct label, not a correct action.
- `washing_machine` is 0/8 because **AudioSet has no washing-machine class** —
  no mapping can fix it, and YAMNet reasonably reports `engine_noise`.
  `helicopter` is 0/8 for the same reason in reverse: AudioSet has
  `Helicopter`, now mapped to `mechanical_noise`, but the engine-family labels
  score higher on these recordings. Both are taxonomy-boundary disputes rather
  than detection failures.

**Cost, measured in the engine at 48 kHz with 20 ms hops:**

| Backend | mean | p95 | max | over 20 ms budget |
|---|---:|---:|---:|---:|
| `dsp` | 1.39 ms | 1.69 ms | 3.80 ms | 0 / 299 |
| `onnx:yamnet` | **1.04 ms** | 3.12 ms | 3.46 ms | 0 / 299 |

The neural backend is *cheaper on average* than the heuristic one, because
inference runs on a rolling window every third hop while the DSP classifier
recomputes features on every hop. The p95 is the inference hop. Neither comes
close to the deadline on an M-series laptop — which is not the same claim as
on an iPhone, where none of this is yet ported (see
[LIMITATIONS.md](LIMITATIONS.md)).

**The synthesiser, from the other side.** `--backend onnx --control` scores
YAMNet on `aura/demo/synth.py` and gets **2/13**. A model trained on real
recordings cannot read the synthesiser, which is the §1a finding seen in a
mirror: the fixture and the real world are far apart, and a system tuned on
either alone will not survive the other.

### 1c. On the phone: Apple's built-in classifier

Neither §1a nor §1b ships on iOS. `AuraCore` had no neural backend at all, so
the device ran the DSP classifier and its 14%. Porting YAMNet would have meant
bundling a 15 MB model and an inference runtime.

`SNClassifySoundRequest` is already on every iPhone: 303 classes trained on
real audio, no model file, no download.
`AuraCore/Sources/AuraCore/SoundAnalysisClassifier.swift` maps 78 of those
classes onto the AURA taxonomy and runs them off the render thread.

**ESC-50 fold 5, held out, same clips as §1a and §1b:**

| | DSP (Python & Swift) | YAMNet / ONNX (Python) | **SoundAnalysis (Swift)** |
|---|---:|---:|---:|
| Clip recall | 10/72 = **14%** | 36/72 = 50% | 53/72 = **74%** |
| Safety-critical false alarms | 74/376 = **19.7%** | 2/376 = **0.5%** | 17/376 = 4.5% |

| ESC-50 class | AURA category | DSP | YAMNet | SoundAnalysis |
|---|---|---:|---:|---:|
| `car_horn` | `vehicle_horn` | **0/8** | 3/8 | **8/8** |
| `siren` | `emergency_siren` | 3/8 | 5/8 | **8/8** |
| `hand_saw` | `mechanical_noise` | 0/8 | 6/8 | **8/8** |
| `clock_alarm` | `alarm` | 0/8 | 8/8 | 7/8 |
| `engine` | `engine_noise` | 6/8 | 5/8 | 7/8 |
| `vacuum_cleaner` | `mechanical_noise` | 0/8 | 5/8 | 7/8 |
| `chainsaw` | `mechanical_noise` | 1/8 | 4/8 | 6/8 |
| `washing_machine` | `mechanical_noise` | 0/8 | 0/8 | 2/8 |
| `helicopter` | `mechanical_noise` | 0/8 | 0/8 | 0/8 |

`vehicle_horn` goes from **0/8 to 8/8**, and `emergency_siren` to 8/8. Those
are the two classes the Walk-mode shield icons promise, and the two the DSP
classifier was worst at. Apple raises more false alerts than YAMNet (4.5% vs
0.5%) — it is readier to call something an alarm — so the 0.35 threshold in
`SoundAnalysisClassifier` is worth revisiting if that trade matters more than
the last few points of recall.

Reproduce with `swift test --filter ESC50Tests` once ESC-50 is present
(`python scripts/eval_esc50.py --download`). The test asserts recall stays
above 14% and false alarms below 19.7% — if the backend ever stops beating the
classifier it replaces, the build fails.

**Which backend runs when.** Not a preference; it follows the audio source:

| Source | Classifier | Why |
|---|---|---|
| Demo scene | DSP | Tuned on `aura/demo/synth.py`; 5/5 on the scripted scenes |
| Live microphone | SoundAnalysis | Trained on real rooms, which is what a microphone hears |

The two are fitted to different worlds and each is poor in the other's. Apple's
classifier hears `music 65%` in the clinic scene and misses the synthesised
doctor entirely; the DSP classifier handles that scene 5/5 and finds no car
horn in forty real recordings of one. `AppModel.applyClassifier(to:)` is the
only place that decides, and it reports a reason rather than falling back
quietly.

**Measured on macOS.** iOS uses the same API and classifier identifier, but
these numbers were taken on an M-series Mac, not a phone. The 1906 s the sweep
took is harness cost — a fresh analyser per clip with a settling wait — not
runtime cost.

## 2. Source separation

`scripts/eval_separation.py`. Masks are estimated from a five-source mixture and
then applied to the known stems, which is the standard way to attribute a
mask-based separator.

**Reconstruction.** With unity masks the four streams sum back to the input at
**153 dB SNR**. This is asserted by a test; without it, bypass would not be
transparent and every gain measurement would be against a distorted baseline.

**Routing** (percentage of each isolated source's energy per stream):

| Source | primary | secondary | transient | environment |
|---|---:|---:|---:|---:|
| `human_speech` | **86.4%** | 0.4% | 0.7% | 12.5% |
| `crowd_speech` | 49.0% | 5.5% | 2.3% | 43.2% |
| `engine_noise` | 0.2% | 1.1% | 0.0% | **98.7%** |
| `general_traffic` | 0.4% | 0.0% | 0.2% | **99.4%** |
| `emergency_siren` | 0.0% | 0.0% | **100.0%** | 0.0% |

**Interference rejection** on a mixture:

| | In the mix | In its stream | Gain |
|---|---:|---:|---:|
| Speech vs engine + crowd | −6.5 dB | +7.1 dB | **+13.6 dB** |
| Horn vs rest (while sounding) | +0.5 dB | +20.2 dB | **+19.7 dB** |
| Siren vs rest (while sounding) | +2.3 dB | +31.7 dB | **+29.4 dB** |
| Engine vs rest | −0.5 dB | +9.1 dB | **+9.6 dB** |

Transient events are scored only over the window in which they sound. Measuring
the horn across the whole clip counted the siren — which occurs at a different
time — as interference, and understated it by 20 dB.

**The voicing gate.** An SNR-only speech mask forced a bad trade: a fast noise
tracker captured only 44% of speech, and slowing it pulled 79% of road noise
*into* the speech stream. Gating the mask on voicing broke the trade — speech
rose to 86% while traffic leakage fell to 0.6%.

## 3. Person Lock

`scripts/eval_speaker.py`. Four synthetic speakers, two enrolment clips each.

```
same-speaker  mean=1.0000  min=1.0000
diff-speaker  mean=0.9529  max=0.9868

speaking    locked  similarity   margin   expected
Vince         True      0.9999     2.23   lock    PASS
Maria        False      0.9389    -0.60   reject  PASS
Ben          False      0.9647     0.40   reject  PASS
Ana          False      0.9752     0.38   reject  PASS
4/4 correct
```

The margin is the cohort-normalised score, not raw similarity. A fixed
threshold does not survive contact with real microphones: absolute scores drift
with room, distance and backend, and this embedder's impostor scores cluster at
0.95 while an ECAPA network's cluster near 0.0. Each backend therefore declares
its own measured `impostor_prior`, blended with the live cohort by shrinkage.

On these synthetic voices a threshold of 1.5 sat in the gap between the enrolled
speaker at 2.2 and the nearest impostor at 0.4. Real voices moved it to 1.0 —
see §3a.

### 3a. Person Lock on real voices

The numbers above come from four voices produced by a source-filter model with
no consonants, no room and no microphone. §1a showed what that is worth: the
classifier scored 13/13 on the same synthesiser and 19% on real recordings.

`scripts/eval_speech.py` runs Person Lock on **LibriSpeech dev-clean** — 12
real speakers, 60 utterances, 18 minutes — and mixes it with **real ESC-50
backgrounds**, because the claim is not "tell two voices apart in a quiet
room" but "hold the person in front of you while a room is talking".

```bash
python scripts/eval_speech.py --download      # 326 MB
```

**The embedder does not separate real voices.**

| | synthetic | LibriSpeech |
|---|---|---|
| same-speaker similarity | min 1.0000 | min 0.9593 |
| different-speaker | max 0.9868 | max **0.9956** |
| overlap | none | **yes** |
| equal error rate | 0% | **10.7%** |

Every real score is crushed into 0.96–0.99. The MFCC-statistics embedder has
almost no dynamic range on real speech, and the highest impostor score is
*above* the lowest genuine one, so no threshold separates them cleanly.

**Person Lock, enrolled on two utterances and tested on held-out ones:**

| Condition | Target locked | Impostor rejected |
|---|---:|---:|
| clean | 16/36 = **44%** | 130/132 = 98% |
| 20 dB SNR | 7/36 = 19% | 127/132 = 96% |
| 10 dB SNR | 2/36 = 6% | 132/132 = 100% |
| 5 dB SNR | 0/36 = **0%** | 131/132 = 99% |
| 0 dB SNR | 1/36 = 3% | 132/132 = 100% |

Read the first column, not an accuracy figure. A naive accuracy looks like
78–87% only because impostors outnumber targets nearly four to one and the
system rejects almost everything: at 5 dB it rejects *every* voice including
the enrolled one. That is a degenerate classifier, not a working one. **Voice
Focus does not hold its target in noise, and misses it more than half the time
even in clean studio speech.**

**Is that tuning or the model?** Sweeping the z-threshold on clean audio:

| z-threshold | Target locked | Impostor rejected | Balanced |
|---:|---:|---:|---:|
| 0.75 | 100% | 50% | 75% |
| **1.00 (current)** | **94%** | **66%** | **80%** |
| 1.50 (original) | 44% | 98% | 71% |
| 2.00 | 0% | 100% | 50% |

Both. The original 1.5 was chosen against synthetic voices that separated
perfectly and was badly placed for real ones. **The default is now 1.0**, in
both `person_lock.py` and `Speaker.swift`. Measured again at 1.0:

| Condition | Target locked, z = 1.5 | **Target locked, z = 1.0** | Impostor rejected, z = 1.0 |
|---|---:|---:|---:|
| clean | 44% | **94%** | 66% |
| 20 dB SNR | 19% | **78%** | 66% |
| 10 dB SNR | 6% | **58%** | 80% |
| 5 dB SNR | 0% | **25%** | 92% |
| 0 dB SNR | 3% | **17%** | 95% |

The enrolled speaker is now held most of the time down to 10 dB, where before
it was almost never held at all. The cost is the other column: in clean
conditions one impostor in three is let through. For a feature whose job is
to keep a voice audible, wrongly lifting a stranger is the cheaper error than
losing the person you came to hear — but it is still an error. But even the best threshold lets **one
impostor in three** through, because a 10.7% EER embedder caps what any
threshold can reach. The real fix is the ECAPA backend
(`EngineConfig(speaker_backend="ecapa")`, `pip install 'aura-engine[speaker]'`),
whose interface and fallback reporting already exist.

### 3c. The ECAPA backend on real voices

§3a's conclusion was that the MFCC embedder, not the threshold, limits Person
Lock. The ECAPA-TDNN backend had been written but never run; this is its first
measurement, on the same LibriSpeech-plus-ESC-50 setup.

```bash
pip install 'aura-engine[speaker,torch]'
python scripts/eval_speech.py --speaker-backend ecapa
```

**Separability** — scores now actually spread out instead of crowding 0.96–0.99:

| | MFCC (built-in) | ECAPA |
|---|---:|---:|
| same-speaker similarity, mean | 0.995 | 0.82 |
| different-speaker, mean | 0.970 | 0.12 |
| equal error rate | 10.7% | **3.3%** |

**Calibration.** Like the prior, the lock threshold is now declared by each
backend instead of shared, because the two embedders want different values.
On the tuning speakers ECAPA was swept in noise:

| z | held, 5 dB | held, 0 dB | strangers rejected |
|---:|---:|---:|---:|
| 1.5 | **86%** | **64%** | 89–95% |
| 2.0 | 72% | 53% | 96–98% |
| 2.5 | 64% | 39% | 99–100% |

1.5 was chosen: in a loud room, losing the person you came to hear is the
worse error, and 1.5 still turns away about nine strangers in ten. The
`impostor_prior` was also measured, (0.125, 0.102), replacing a guess of
(0.05, 0.14).

**Held-out check.** Both numbers were chosen on speakers 1–12, so they were
then tested on speakers 13–24, which the tuning never saw
(`--offset 12`):

| Condition | MFCC, held | **ECAPA, held** | ECAPA, strangers rejected |
|---|---:|---:|---:|
| clean | 94% | **100%** | 95% |
| 20 dB SNR | 78% | **100%** | 97% |
| 10 dB SNR | 58% | **97%** | 94% |
| 5 dB SNR | 25% | **83–86%** | 97–98% |
| 0 dB SNR | 17% | **72–81%** | 98–99% |

(MFCC column: the tuning set at its own threshold of 1.0, from §3a.) The
held-out speakers separated cleanly — EER 0.0%, against 3.3% on the tuning
set — so the true figure for this corpus sits somewhere in that range; twelve
speakers per set is enough to show the gap between the backends, not to pin
the EER to a decimal.

**Ranges, not points.** The held-out run was repeated with a different draw of
ESC-50 backgrounds and gave 86% at 5 dB and 72% at 0 dB, against 83% and 81%
the first time. With 36 target clips each one is worth about three points, so
the low-SNR rows are ranges. Every comparison between backends uses the same
draw, so the gap between them is not affected.

**On the phone, nothing is lost.** `scripts/export_ecapa_coreml.py` converts
the network to Core ML (float16, 40 MB) and checks the Swift front end in
`SpeakerFrontEnd.swift` against SpeechBrain: 0.00076 dB worst case, every
frame count equal, embeddings at cosine 0.999995. Front end plus Core ML gives
**the same Person Lock result as PyTorch in every row**, on the same held-out
speakers and noise. The Swift embedder that wires the two into Person Lock is
not written yet, so the app still runs the MFCC embedder.

**What this is not.** LibriSpeech is read speech recorded close to a good
microphone, and ESC-50 backgrounds are added digitally. A phone held at arm's
length in a reverberant clinic is harder than any row here. And this is the
Python path only: iOS has no ECAPA yet.

### 3b. Does the classifier hear real speech at all?

ESC-50 contains no speech, so §1a could not test the category the whole speech
path depends on. LibriSpeech can. Frame rates, over the same clips:

| Condition | `human_speech` | `crowd_speech` | Top confusion |
|---|---:|---:|---|
| synthetic | 93% | — | — |
| clean real speech | **62%** | 44% | `engine_noise` 41%, `mechanical_noise` 21% |
| 10 dB SNR | 39% | 50% | `engine_noise` 59%, `music` 50% |
| 0 dB SNR | **5%** | 40% | `engine_noise` 58%, `music` 50% |

On clean studio recordings of a single person reading, the DSP classifier
calls it speech in 62% of frames and **engine noise in 41%** — a voice's low
harmonics read as rumble to a detector tuned on a synthesiser whose speech had
no consonants. At 0 dB it is 5%, which is to say it cannot find a voice in a
noisy room at all.

This is the same conclusion as §1c from the other direction, and it is why the
live microphone now runs Apple's classifier rather than this one.

## 4. Name Awareness

`scripts/eval_name.py`. One name enrolled from two examples.

```
target 0.186-0.212   other 0.365-0.484   margin +0.153
9/9 correct   detect(): 1.0 ms/call
```

Scoped honestly: this matches a name spoken as **its own short utterance** —
"Vince?", "Vince, over here" — which is how a name is normally used to get
someone's attention. Spotting a name buried mid-sentence in continuous speech
was measured and does **not** work reliably with template matching (the margin
collapsed to +0.001). That needs the `faster-whisper` backend.

## 5. End to end

`scripts/bench_end_to_end.py`. Full engine, five-source scene, Commute mode.

**What it heard** — 5/5 sources handled exactly as the scene scripted:

```
category                frames    conf    action     gain   expected
human_speech               186    0.65  preserve     +0.0   preserve OK
vehicle_horn                80    0.65  preserve     +0.0   preserve OK
emergency_siren            190    0.81  preserve     +0.0   preserve OK
engine_noise               550    0.91  suppress    -14.9   suppress OK
crowd_speech                48    0.61    reduce     -5.0   reduce   OK
```

**What it did to the audio:**

| Band | AURA | ANC simulation |
|---|---:|---:|
| Engine / rumble, 20–300 Hz | **−8.7 dB** | −18.4 dB |
| Speech body, 300 Hz–1 kHz | −1.3 dB | −10.4 dB |
| Speech clarity, 1–4 kHz | **+0.0 dB** | −7.8 dB |
| Horn / siren, 400–3500 Hz | **−0.6 dB** | −9.0 dB |

**Siren audibility** while it sounds (500–3000 Hz):

| | Change |
|---|---:|
| Raw | +0.0 dB |
| ANC simulation | **−8.0 dB** |
| AURA | **+0.6 dB** |

**Latency**, 20 ms blocks:

| Stage | Mean | p95 |
|---|---:|---:|
| Preprocess | 0.004 ms | 0.005 ms |
| Separation | 0.127 ms | 0.132 ms |
| Classification | 1.096 ms | 1.131 ms |
| Speaker hand-off | 0.005 ms | 0.005 ms |
| Policy | 0.016 ms | 0.019 ms |
| Mixing | 0.066 ms | 0.074 ms |
| **Total processing** | **1.31 ms** | — |
| Processing load | **6.6%** of real time | |
| Algorithmic delay (separator) | 20.0 ms | |
| Dropouts over 600 frames | **0** | |

Live, through CoreAudio, the measured end-to-end figure is **~45 ms**:
input buffer + 20 ms block + 1.3 ms processing + 20 ms overlap-add delay +
output buffer. Nothing is excluded to make the number look better.

### 5a. The low-delay path

The stream engine above adds **40 ms** of its own -- 20 ms to collect a block,
20 ms for the separator's 50% overlap. Hear-through sounds doubled past about
20 ms total, and on the first Android phone tested (Honor X9c, 11.3 ms on its
own) the stream engine would land near 51 ms.

The C++ engine in `core/` adds a second audible path, `Path::LowDelay`: the
same analysis runs on 20 ms blocks off to the side, and the microphone reaches
the ear through a 13-band zero-delay EQ whose gains follow the analysis --
the split hearing aids use. Each band's gain is set so the band's energy lands
where the stream mix would have put it. Tests in `core/tests/test_lowdelay.cpp`.

| | Stream path | **Low-delay path** |
|---|---:|---:|
| Delay the engine adds | 40 ms | **0 ms** (output aligned to input at 0 samples, measured) |
| Reaction time to a new sound | -- | 20 ms (one analysis block; the sound itself is never held) |
| Engine rumble, PSC scene, 20-300 Hz | -7.0 dB | -6.1 dB |
| Siren while sounding | +0.6 dB | +0.7 dB (ANC: -8.0) |
| Decisions | -- | identical, every snapshot of three scenes |
| Output vs. driver block size | fixed hops | bit-identical at 1, 37, 96, 480, 960, 2000 samples |
| Compute | 0.14 ms per 20 ms hop | 0.76% of real time |

**What it gives up -- measured, not assumed.** A band filter applies one gain
to everything in a band, so it cannot lift a voice and cut the babble inside
that band; only separation can. To see what that costs, the test mixes known
stems, runs each path, and applies each path's gains to every stem alone,
giving the gain each *source* received. The method checks itself: its
prediction for the mixture matches each path's actual output to within
0.6 dB. Talker over each competitor, averaged over the 500-4000 Hz bands:

| Care mode | Stream path | Low-delay path |
|---|---:|---:|
| talker + waiting room: talker over waiting room | +2.8 dB | **+3.8 dB** |
| clinic, four sources: talker over waiting room | +0.0 dB | -0.1 dB |
| clinic, four sources: talker over air-conditioning | -0.7 dB | -1.1 dB |
| clinic, four sources: talker over television | -0.6 dB | -0.6 dB |

The separation the low-delay path cannot do is separation the stream path
was not delivering: its DSP separator does not pull a voice out of babble in
the same band on these sources. With a single competitor the low-delay path
does slightly *better*, because its gains follow the talker in time -- up
while they speak, down in their pauses.

**And a finding about Care mode itself.** In the four-source clinic mix,
neither path makes the talker louder than the room: everything comes down by
about 5 dB together. The clinic scene's "5/5 as scripted" (§6) counts the
engine's *decisions*; what a listener gets is a quieter room, not a clearer
doctor. Lifting one voice out of a crowded room needs a real separation model
-- neural, or targeted on an enrolled voice via ECAPA -- on either path.

**On measurement.** Every engine test since the Python reference measures a
scene's band change with one Hann-windowed FFT of the whole clip, which
weights the middle of the clip over its ends. The per-source work exposed
this: in a 3 s clip where the engine takes ~1.5 s to settle, that method read
-10.9 dB where the uniformly weighted truth is -4.6. The headline PSC figure
moves less -- -8.7 dB windowed, -7.0 dB uniform -- and the cross-engine
comparisons stand, since all three engines are measured the same way. The
low-delay figures above are uniform.

## 6. Demo scenes

All five scenes run through the full engine, scored against their declared
expectations:

| Scene | Mode | As scripted |
|---|---|---:|
| PSC Demo | Commute | 5/5 |
| Jeepney / Bus | Commute | 5/6 |
| University Classroom | Focus | 4/4 |
| Urban Walking | Walk | 5/6 |
| Café Conversation | Social | 3/3 |

**22/24 overall.** The two misses are acoustic masking, documented in
[LIMITATIONS.md](LIMITATIONS.md): road noise beneath a louder diesel engine, and
a bicycle bell under heavy traffic.

## 7. Test suite

```
192 passed in 16.79s
```

Including an exhaustive safety matrix — every safety-critical category against
every listening mode, with a hostile user override — and tests that assert
measured properties of the output signal rather than labels.
