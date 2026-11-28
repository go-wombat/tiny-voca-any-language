# The language kit

Everything language-specific lives in one Docker image, the **language kit**. The recipe never edits it. It
only runs commands in it, so the same recipe trains any language that has a kit.

A kit is [tiny-voca](https://github.com/n4ze3m/tiny-voca) as extended by
[tiny-voca-it](https://github.com/carbogninalberto/tiny-voca-it) (language profiles, neural vocoder, texture
loss), plus the language's own text-to-sounds frontend and an aligner.

## What the image must provide

| Needed by | What | Checked how |
|---|---|---|
| all kit steps | `python` with `tiny_voca` importable; the working directory in `kit.workdir` | `texts` fails at once otherwise |
| `texts`, every later step | a language profile in `tiny_voca.languages` and a model config file (`kit.config`), whose `language` names that profile | `frontend_check.py` phonemizes every sentence |
| `texts` | `tiny_voca.text.phonemize(text, profile)` returning `ids` and `unknown`; number and abbreviation reading inside the frontend | sentences with unknown symbols are dropped and counted |
| `align` | `python -m tiny_voca.prepare` (24 kHz features) | |
| `align`, aligner `annotate` | `python -m tiny_voca.annotate` with an eSpeak-label mapping for the profile | accepted/rejected counts in `align/annotations/annotations.json` |
| `align`, aligner `ctc-head` | a tool with the sub-commands `cache`, `fit`, `calibrate`, `evaluate`, `export-annotations` (as the Danish kit's `alignment_head/adapt_head.py`) | 10 negative controls in `evaluate` |
| `init` | a command that maps the English tiny-voca weights to the language's symbols and writes an initialisation checkpoint (format 4), e.g. an `initialize_<lang>.py` with a reviewed proxy table for symbols English lacks | it must check the English file's sha256 |
| `train`, `vocoder` | `tiny_voca.train`, `tiny_voca.train_vocoder`, `tiny_voca.infer`, `tiny_voca.vocoder`, `tiny_voca.losses.VocosMel` (the fork's API) | |
| `train` | network access or a cache for `charactr/vocos-mel-24khz` (the vocos teacher) | |
| `export` | `python -m tiny_voca.export` and `onnxruntime` | optional `kit.onnx_check` command |

The recipe mounts `/state`, `/inputs` and `/opt/recipe` into the container and runs as the host user, so the
image must not depend on running as root. `HF_HOME` points to `/state/shared/hf`: models the kit downloads at
run time are cached there. A kit that bakes its models into the image must find them by absolute path.

## Building one for a new language

1. **Symbols.** Choose the phone inventory: eSpeak NG's output for the language is the usual start
   (tiny-voca-it's Italian profile is an example), or a lexicon when eSpeak is weak.
   Write it as a `LanguageProfile`.
2. **Frontend.** Text normalisation (numbers, dates, abbreviations, symbols), the letter-to-sound step, and
   anything the writing does not show (stress in Ukrainian or Russian, vowel length, tones). This is where
   most of the quality is decided. Audit it before training: run `texts` and read
   `texts/summary.json`. The target is under 2% of sentences rejected.
3. **Aligner.** `annotate` works when wav2vec2-lv-60-espeak-cv-ft knows the phones. Otherwise use a CTC head
   fitted on this corpus (`ctc-head`).
4. **Init.** A proxy table from every new symbol to one or more English symbols (e.g. a rolled r to `ɹ`), so
   training starts from the English voice instead of from noise.
5. **Tests in the image build.** The kit's own unit tests (frontend, numbers) should run during
   `docker build`, so a broken kit never reaches training.

## Choosing a teacher

The teacher must speak the language well and allow its output to train another model (read the licence).
`scripts/teacher_voxcpm.py` uses VoxCPM2 (Apache-2.0, 30 languages: Arabic, Burmese, Chinese, Danish, Dutch,
English, Finnish, French, German, Greek, Hebrew, Hindi, Indonesian, Italian, Japanese, Khmer, Korean, Lao,
Malay, Norwegian, Polish, Portuguese, Russian, Spanish, Swahili, Swedish, Tagalog, Thai, Turkish, Vietnamese).

For another language, write a script with the same arguments and outputs (24 kHz mono WAVs, `clips.jsonl`,
`render.json`) and a voice-design script like `voice_design.py`. Then try it on the `gate` sentences before
rendering a corpus.

Teachers excluded by licence:
- fishaudio/drama-3: its licence forbids training speech models on its output.
- Qwen3-TTS is Apache-2.0 but covers only 10 languages.
