# tiny-voca for any language

A recipe for training [tiny-voca](https://github.com/n4ze3m/tiny-voca), a 4.5M-parameter text-to-speech
model small enough for a browser or a microcontroller, in a new language, from synthetic speech.

The English tiny-voca was trained without any real recordings. A large TTS model invented two voices,
read thousands of sentences in them, Whisper threw out the clips it could not read back, and the tiny
model learned from the rest. This repository does the same for any language:
- the teacher is a large open multilingual TTS model (VoxCPM2 by default);
- the speech is generated, checked and trained on two GPUs;
- everything runs in Docker;
- everything that depends on the language comes from one config file and one Docker image, the language kit.

It extends the upstream [jobs-recipes tiny-voca recipe](https://github.com/davanstrien/jobs-recipes), which
reproduces the English model from its released dataset. That recipe has no step for making new voices or a
new language's speech; this one adds those steps, plus the vocoder and texture work of
[tiny-voca-it](https://github.com/carbogninalberto/tiny-voca-it) and a Danish port that removed the metallic
sound.

## How it works

```
texts ─► design ─► pick ─► gate ─► render ─► filter ─► dataset ─► align ─► init ─► train ─► vocoder ─► eval ─► listen ─► export
```

| stage | what it does | runs in |
|---|---|---|
| `texts` | Downloads the sentence sources (pinned by sha256) and keeps sentences without digits, of a sane length and in the configured alphabet. The kit's frontend drops what it cannot read. Validation and test sentences are drawn here and held out for **every** voice. | quality, kit |
| `design` | For every invented voice, VoxCPM2 voice design speaks the design sentences from each written description and seed. | teacher |
| `pick` | Whisper reads the samples back. DNSMOS, UTMOS and pitch rank them, and the top ones go into `shortlist.wav`. You listen and run `choose` (or set `AUTO_PICK=1`). | whisper, quality |
| `gate` | Every voice clones its reference on up to 120 held-out sentences and must stay under the Whisper CER limit and above the DNSMOS P808 limit before any corpus is rendered. | teacher, whisper, quality |
| `render` | Every sentence in every voice. The teacher clones ONE reference clip per voice, so the voice stays the same across clips. Spread over all GPUs, resumable. | teacher |
| `filter` | Whisper large-v3 reads every clip back (CER per clip). | whisper |
| `dataset` | Keeps clips under `whisper.max_cer` and builds one dataset with all voices, split by sentence. | quality |
| `align` | Features, then phone alignment. The clip edges are trimmed at the aligned speech, so the model does not learn to start with half a second of silence. Then features and alignment again. | kit |
| `init` | Maps the English tiny-voca weights (pinned, checksummed) to the language's symbols. | kit |
| `train` | Voice model stage 1: all weights, GAN from step 8k, 100k steps. Stage 2: vocos-mel and texture losses up to 220k steps. A base neural vocoder trains on the second GPU at the same time. | kit |
| `vocoder` | The vocoder is fitted to the voice model's own output with 9-frame smoothing, which removes the buzz without flattening vowels. | kit |
| `eval` | Renders held-out sentences (and probes) in every voice. Reports Whisper CER/WER, DNSMOS/UTMOS and pulse locking (buzz) against the teacher and an optional baseline. | kit, whisper, quality |
| `listen` | Per voice, the same sentences as teacher → model → baseline, loudness-matched. | quality |
| `export` | ONNX (voice model and vocoder in one graph) and an int8 version (MatMul/Gemm only). | kit |

Times on two RTX 5060 Ti 16 GB, for about 18,000 sentences per voice:
- `render`: about 6 h per voice (16-17 h of audio);
- `filter`: about 20 min per voice;
- `align`: 2-3 h, mostly CPU;
- `train`: about a day.

## What you need

- A Linux host with NVIDIA GPUs (16 GB each is enough), Docker with the NVIDIA runtime, Python 3.10+ for the
  driver (standard library only).
- Disk for `STATE_ROOT`: about 40 GB per language for two voices.
- A **language kit image** for your language: see [docs/language-kit.md](docs/language-kit.md).
- A **language config**: copy [language.template.json](language.template.json) and fill it in (see below).
- A teacher that speaks the language. VoxCPM2 covers 30 languages (listed in the kit doc). For others, add a
  teacher script with the same interface.

## Run

```bash
docker compose build teacher quality          # once: VoxCPM2 + scoring images
export STATE_ROOT=/data/tiny-voca-state       # outputs; INPUTS_ROOT for files the config reads as /inputs/...
python3 recipe.py my-lang.json texts design pick
# listen to $STATE_ROOT/<lang>/design/<voice>/shortlist.wav (order in shortlist.txt), then for every invented voice:
python3 recipe.py my-lang.json choose XX1 calm40-s22-0
python3 recipe.py my-lang.json gate render filter dataset align init train vocoder eval listen export
python3 recipe.py my-lang.json status
```

- Every stage writes `<state>/<lang>/.done/<stage>` when it finishes and is skipped next time. Delete the
  file to run a stage again. Long steps resume where they stopped.
- `RUN=name` keeps training and later stages apart (`runs/<name>/`), to compare recipes on the same data.
- `GPUS="0 1"` chooses the cards.
- For long runs, start the driver detached:
  `setsid nohup python3 recipe.py my-lang.json all > recipe.log 2>&1 &`. Every container's output is in
  `<state>/<lang>/logs/`.
- To keep a chosen voice with the config, copy `<state>/<lang>/voices/<voice>.wav` next to your config and
  set that voice's `reference` (`audio` as seen in the container, `text` from `voices/<voice>.json`).

## The config

| section | key points |
|---|---|
| `kit` | `image`, `config` (the kit's model config inside the image), `aligner` (`annotate` or `ctc-head`), `init` (English weights pinned by revision and sha256, and the kit's init command; `{source} {sha256} {config} {voice} {output} {report}` are filled in) |
| `texts` | `sources` (url, sha256, licence), `letters` (regex character class), length limits, `exclude` files, `held_out` counts and seed |
| `teacher` | `mode` (`ultimate` = reference audio + transcript as prompt, the best in tests), `cfg`, `steps`, `streams_per_gpu` |
| `whisper` | model, pinned revision, language code, `max_cer` for keeping a clip (0.05 kept 77% of the clips in Danish) |
| `voices` | `id`, `kind` (`design` with `descriptions` and an expected `f0_hz` range, or `clone` with `reference.audio` + `reference.text`) |
| `design` | sentences every candidate speaks, seeds, shortlist size |
| `gate` | how many held-out sentences, CER and P808 limits |
| `train` | stage 1 and total steps and the losses (the defaults are the Danish release recipe) |
| `vocoder` | `init` (a vocoder `last.pt` to start from; vocoders are nearly language-independent) or `null` to train a base one; base and fit steps |
| `eval` | number of clips, optional probe sentences (jsonl with `id`, `text`), optional `baseline` (`voice`, `vocoder`, `voices` = {this voice: baseline voice}) |

## Lessons this recipe encodes

- **Clone one reference per voice.** Voice design alone re-imagines the voice on every call. Design once,
  choose, then clone that clip for every sentence (the English recipe's method).
- **Hold sentences out across voices.** A sentence in validation or test is held out for every voice, so the
  numbers are not inflated by another voice having trained on it.
- **No digits in teacher text.** The teacher and Whisper each read numbers their own way, so neither the
  filter nor the alignment could check them. The kit's frontend reads numbers at inference.
- **Trim at the aligned speech, not by energy.** Energy trims cut quiet onsets (s, f, h). Teachers add
  silence: VoxCPM2 starts with about 0.5 s.
- **A neural vocoder fitted to the voice model's own output** removes the metallic buzz of tiny-voca's
  built-in source-filter. Smoothing its loss over 9 frames keeps the vowel motion the texture loss adds.
- **Measure, then listen.** Whisper CER (correctness), DNSMOS/UTMOS (sound) and pulse locking (buzz) catch
  regressions, but none of them hears wrong stress or an unpleasant voice. The listening files are part of
  every run.

## Licences and credits

- This repository: Apache-2.0 ([LICENSE](LICENSE)).
- tiny-voca (code and English weights): Apache-2.0, by Muhammed Nazeem ([n4ze3m](https://github.com/n4ze3m)).
  tiny-voca-it: see its repository.
- VoxCPM2 (teacher): Apache-2.0, [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2). Whisper large-v3:
  Apache-2.0. DNSMOS: via torchmetrics. UTMOS22: [SpeechMOS](https://github.com/tarepan/SpeechMOS).
- Your sentences, reference recordings and kit carry their own licences. Check before publishing a model.
  Label the training audio as synthetic.
