# tiny-voca for any language

Train [tiny-voca](https://github.com/n4ze3m/tiny-voca), a 4.5M-parameter text-to-speech model small enough for a
browser or a microcontroller, in a new language, without recording anyone.

The English tiny-voca was made from synthetic speech:
1. a large TTS model invented two voices;
2. it read thousands of sentences in them;
3. Whisper dropped the clips it could not read back;
4. the tiny model was trained from scratch on the rest.

This recipe does the same for any language. The teacher is a large open multilingual TTS model: VoxCPM2 (30
languages, voice design and cloning) or OmniVoice (600+ languages, cloning). The language's sounds come from eSpeak NG, and the sound inventory is built automatically. Everything
runs in Docker. A language is one JSON file.

## How it works

```
texts ─► profile ─► design ─► pick ─► gate ─► render ─► filter ─► dataset ─► align ─► train ─► vocoder ─► eval ─► listen ─► export
```

| stage | what it does |
|---|---|
| `texts` | Downloads the sentence sources (pinned by sha256). Keeps sentences without digits, of a sane length, in the configured alphabet. Draws validation and test sentences and holds them out for every voice. Adds number sentences from your templates (numbers, years, decimals, money), as upstream's dataset does. |
| `profile` | Reads every sentence with eSpeak NG (or your frontend) and builds the language's phone inventory, phonetic classes and aligner labels (docs/frontends.md). Drops sentences the frontend cannot read. |
| `design` | For every invented voice, voice design speaks a few sentences per written description and seed. |
| `pick` | Whisper read-back, DNSMOS, UTMOS and pitch rank the samples into a shortlist and a listening file. You listen, then run `choose` (or set `AUTO_PICK=1`). |
| `gate` | Every voice clones its reference on up to 120 held-out sentences. It must stay under the Whisper CER limit and above the DNSMOS P808 limit before any corpus is rendered. |
| `render` | Every sentence in every voice. The teacher clones ONE reference clip per voice, so the voice stays the same. Spread over all GPUs, resumable. |
| `filter` | Whisper large-v3 reads every clip back. A rejected clip is rendered once more with another seed, as upstream's generator does. |
| `dataset` | Keeps clips under `whisper.max_cer`. One dataset with all voices, split by sentence. |
| `align` | tiny-voca's features and forced alignment. The aligner's phone labels are first calibrated to what its recogniser hears in this language (docs/frontends.md). By default, clip edges are then trimmed at the aligned speech (teachers add silence) and alignment runs again. Optional `alignment` limits in the config (`max_weak_phone_fraction`, `min_token_probability`, ...) are passed to `tiny_voca.annotate`. |
| `train` | tiny-voca from scratch, the upstream command: 104k steps, GAN from step 8k. |
| `vocoder` | A neural vocoder fitted to the voice model's own output (the `neural_vocoder` extra, on by default). |
| `eval` | tiny-voca's own `evaluate` (duration and pause ratios, mel distance to the teacher). Also renders held-out sentences in every voice and reports Whisper CER/WER, DNSMOS/UTMOS and pulse locking (buzz), next to the teacher and an optional baseline. |
| `listen` | Per voice, the same sentences as teacher → model → baseline, loudness-matched. |
| `export` | ONNX and an int8 version, plus `profile.json` and `tv.py` to run the PyTorch model. |

## What you need

- Linux with Docker and the NVIDIA container runtime, and at least one NVIDIA GPU.
  - VoxCPM2 needs about 7 GB of GPU memory per stream; OmniVoice renders a batch of sentences at a time.
  - Training fits in 12 GB.
- Python 3.10+ on the host for the driver (standard library only).
- About 50 GB of disk per language for two voices and ~20,000 sentences, measured on Ukrainian (23,000
  sentences, 52 h kept):
  - renders ~10 GB and trimmed clips ~9 GB;
  - features ~0.5 MB per clip, 22 GB (the untrimmed ones are deleted once trimming is done);
  - model caches ~6 GB.

  The neural vocoder's pairs take another ~0.5 MB per training clip (17 GB) until the fit ends. The stage
  checks the free space before it starts.
- A language that the teacher speaks and that eSpeak NG supports.
  - [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) (`teacher.kind: "omnivoice"`) speaks more than 600
    languages. It clones a recording; its voice design is trained on Chinese and English only, so an invented
    voice is designed with VoxCPM2 (`design`, `pick`, `choose`) in a language VoxCPM2 speaks, or you clone a
    recording you may use.
  - VoxCPM2 (`teacher.kind: "voxcpm2"`, the default) speaks Arabic, Burmese, Chinese, Danish, Dutch, English, Finnish, French, German, Greek, Hebrew,
    Hindi, Indonesian, Italian, Japanese, Khmer, Korean, Lao, Malay, Norwegian, Polish, Portuguese, Russian,
    Spanish, Swahili, Swedish, Tagalog, Thai, Turkish and Vietnamese.
  - Where eSpeak NG is weak (lexical stress, for example), write a custom frontend (docs/frontends.md).

## Run

```bash
docker compose build                                   # engine, teacher and scoring images
cp language.template.json my-language.json             # fill it in (see below)
export STATE_ROOT=/data/tiny-voca                      # outputs and caches
python3 recipe.py my-language.json texts profile design pick
# listen to $STATE_ROOT/<lang>/design/<voice>/shortlist.wav (the order is in shortlist.txt), then for each invented voice:
python3 recipe.py my-language.json choose M1 calm-s22-0
python3 recipe.py my-language.json all                 # continues with gate ... export
python3 recipe.py my-language.json status
```

- Each stage writes `<state>/<lang>/.done/<stage>` when it finishes, and is skipped next time. Delete that file
  to run the stage again. Long stages resume where they stopped.
- Container output goes to `<state>/<lang>/logs/`.
- For long runs, detach: `setsid nohup python3 recipe.py my-language.json all > recipe.log 2>&1 &`.
- `RUN=<name>` keeps training and later stages under `runs/<name>/`, to compare settings on the same data.
- `GPUS="0 1"` limits the cards; by default the recipe uses every GPU nvidia-smi lists.
- `INPUTS_ROOT` is a read-only folder the containers see as `/inputs`, for recordings to clone or a custom
  frontend.
- `docker compose build --build-arg TORCH_INDEX=<url>` picks the torch wheels for another CUDA version.

### Building

`docker compose build` builds every image from `python:3.12-slim`, about 30 GB in all, most of it torch and CUDA.
If you already have an image with Python 3.12 and torch 2.8, pass it as `--build-arg BASE=<image>`: pip finds
the packages it already holds and the new images are thin layers on top of it. Build `teacher-omnivoice` only if
a config uses it (`docker compose build engine teacher whisper quality` otherwise).

## How numbers are read

As in upstream's dataset, number sentences come from templates. The digits are spelled out by `num2words`
(`frontend.numbers`), and the same function runs in every place that reads text:
- the teacher reads the spelled-out text;
- tiny-voca's frontend expands the digits identically before eSpeak, in training and at inference;
- Whisper's digits are spelled out before scoring.

So audio, tokens and the check always agree.

Corpus sentences that contain digits are still dropped, because their numbers can be ordinals, dates or ranges
that a plain cardinal reading gets wrong.

## The language file

| key | what |
|---|---|
| `language` | Code used for folders and the profile (not `en`: English is upstream tiny-voca). |
| `frontend` | `voice` (eSpeak NG voice), `locale`, `min_count` (fewest occurrences for a phone of its own), `max_merge_distance`, `numbers` (num2words language code and decimal separator), optional `abbreviations`/`expansions`, optional `module` (docs/frontends.md). |
| `templates` | `frames`: sentences written in the language with slots `{int}` `{big}` `{year}` `{decimal}` `{month}`. Write currency and units as words. Also `months` (words), `count`, `seed`. Training data only. |
| `texts` | `sources` (url, sha256, licence), `letters` (regex character class), length limits, `exclude` (jsonl files whose texts must stay unseen), `held_out` (counts and seed). |
| `teacher` | `kind`: `voxcpm2` (default) or `omnivoice`. VoxCPM2: `mode` (`ultimate`: reference audio + its transcript as prompt, or `clone`), `cfg`, `steps`. OmniVoice: `language` (default: `language`), `steps` (32), `guidance` (2.0), `batch` (8). Both: `streams_per_gpu` (`auto` = GPU memory / `gb_per_stream`). |
| `whisper` | Model, pinned revision, Whisper language code, `max_cer` for keeping a clip, optional `symbols`: what Whisper writes as a symbol and the word the sentences use (`{"%": "percent"}`), so a correct clip is not dropped for it. |
| `voices` | `id`. `kind`: `design` (with `descriptions` and an expected `f0_hz` range for the pitch check) or `clone` (with `reference.audio` and its exact `reference.text`). |
| `design` | The sentences every candidate speaks, the seeds, the shortlist size. |
| `gate` | How many held-out sentences, and the CER and P808 limits. |
| `train` | `steps`, `gan_start`, `extra_args` for `tiny_voca.train`. |
| `extras` | `trim_edges` (on), `neural_vocoder` (on), `texture` (off): see below. |
| `eval` | Number of clips, optional `probes` (jsonl with `id`, `text`), optional `baseline` (`voice`, `vocoder`, `profile`, `voices` = {this voice: baseline voice}). |

Licences: check that the teacher's licence lets its output train another model, and that the sentence
sources and any cloned recording allow what you plan to publish. Label the training audio as synthetic.

## Extras

The base recipe is upstream tiny-voca's. These extras come from ports that needed them. Turn one on, compare it
with `RUN=<name>` against the base on the same data, and keep it only if `eval` and your ears agree.

- **`trim_edges`** (on): cuts each clip at its aligned first and last phone. Every teacher leaves some silence;
  without the cut the model learns to start every sentence with it. It cuts at aligned phones rather than by
  energy, so quiet onsets (s, f, h) survive.
- **`neural_vocoder`** (on): tiny-voca-it's neural vocoder replaces the built-in pulse/noise waveform
  generator. It trains a base model in parallel with the voice model (on a second GPU when there is one), then
  fits it to the voice model's own output, smoothed over 9 frames. The built-in generator sounded robotic by ear
  in both Danish and Ukrainian, even on a clean synthetic teacher. In Ukrainian the vocoder raised UTMOS from
  3.17 to 3.64 (male) and from 3.63 to 3.66 (female), with Whisper CER unchanged. It costs ~13 GPU hours (base
  ~11 h, fit ~2.5 h) and adds ~9 MB to the export. Turn it off only for the smallest model.
- **`texture`** (off): a loss on the frame-to-frame change of the spectrum from 1 kHz up, with a Vocos-mel
  loss. It livens vowels that otherwise sound flat.

## Other teachers

`scripts/teacher_voxcpm.py`, `scripts/teacher_omnivoice.py` and `scripts/voice_design.py` are the teachers'
only contact points.
- A teacher script takes `--set` (jsonl with `id`, `text`), `--output`, `--reference-audio`, `--reference-text`,
  `--shard K/N` and `--subtype`.
- It reads each row's `read` when there is one (digits spelled out, a custom frontend's stress marks), else `text`.
- It writes 24 kHz mono `wav/<id>.wav`, `clips.jsonl` (one row per finished clip, so it can resume) and
  `render.json`.
- Add a Dockerfile, a compose service and an entry in `recipe.py`'s `TEACHERS` (`teacher.kind` -> service,
  script), and its arguments in `teacher_args`.
- Read the licence first: some models forbid training speech models on their output.

## Credits and licences

- This repository: Apache-2.0 ([LICENSE](LICENSE)).
- tiny-voca: Muhammed Nazeem ([n4ze3m](https://github.com/n4ze3m)), Apache-2.0.
- [tiny-voca-it](https://github.com/carbogninalberto/tiny-voca-it), the engine pinned in `docker/Dockerfile.engine`,
  which adds language profiles, the neural vocoder and the texture loss: Apache-2.0.
- [Hugging Face jobs-recipes](https://github.com/davanstrien/jobs-recipes) for the staged, resumable layout.
- VoxCPM2 (openbmb): Apache-2.0. [OmniVoice](https://github.com/k2-fsa/OmniVoice) (k2-fsa): Apache-2.0. Whisper
  large-v3: Apache-2.0.
- eSpeak NG: GPL-3.0, run as a separate program, not bundled with models.
- panphon: MIT. num2words: LGPL-2.1, used as a library in the containers. DNSMOS via torchmetrics. UTMOS22 via
  [SpeechMOS](https://github.com/tarepan/SpeechMOS).
