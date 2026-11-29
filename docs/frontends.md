# Frontends: how a language's text becomes tiny-voca tokens

tiny-voca reads phones, not letters. A language needs:
- a **frontend**: text in, phones (with stress) out;
- a **profile**: the fixed, ordered list of phones the model has tokens for, plus a few phonetic classes.

The recipe makes both without any language-specific code.

## Default: eSpeak NG, profile built from the corpus

`profile` (scripts/make_profile.py) reads every sentence of the corpus with eSpeak NG. It uses the voice in
`frontend.voice` and the same text path tiny-voca uses at training and inference time.

- **Inventory.** Every eSpeak unit seen at least `frontend.min_count` times becomes a token (e.g. `t`, `aɪ`,
  `tʃ`).
- **Rare units** are mapped to the closest inventory phone by phonological features ([panphon](https://github.com/dmort27/panphon)),
  up to `frontend.max_merge_distance`. Anything further stays unknown, and its sentences are dropped.
- **Classes.** Vowel, voiceless, voiceless fricative and stop/affricate come from panphon's features of each
  phone. tiny-voca derives its masks and alignment checks from them.
- **Alignment labels.** The forced aligner (`facebook/wav2vec2-lv-60-espeak-cv-ft`, pinned) was trained on
  eSpeak phones of many languages, so most phones are already its labels. A phone it lacks is aligned with
  its closest label. The recogniser often writes a language's sound with another symbol than that language's
  eSpeak voice does, though (Ukrainian "β", "ɪ", "t̪" are mostly heard as "v", "i", "t"), and annotate then
  rejects most clips. So the `align` stage first calibrates the labels on the teacher's audio
  (scripts/calibrate_aligner.py): the recogniser transcribes 400 clips freely, and each phone gets the label it
  was heard as most often. On Ukrainian this took the accepted clips from 15% to 85%. The result is in
  `<state>/<lang>/aligner_calibration.json`.

Check `<state>/<lang>/profile_report.json` before rendering:
- `unknown`: phones that will drop sentences;
- `merged_rare`: what was folded into what;
- `unclassified`: phones panphon did not know, classed by their letters.

`<state>/<lang>/texts/summary.json` shows how many sentences the frontend rejected. Aim for under 2%.

eSpeak NG supports more than 100 languages and reads common abbreviations itself. Digits are spelled out with
num2words first (`frontend.numbers`), in training and at inference, so the model reads numbers exactly as the
teacher did. eSpeak's quality varies by language: test a handful of sentences with a native speaker before
rendering 18,000.

## Custom frontend: when eSpeak is not good enough

Some languages need what eSpeak does not do well: lexical stress (Ukrainian, Russian), a lexicon, a G2P
model, or tones. Write a Python file with one function and set `frontend.module` to its path inside the
containers (e.g. `/inputs/my_frontend.py`):

```python
def words(text, voice):
    """One text piece (no punctuation) -> words, each a list of (phone, stress) pairs.
    stress: 0 none, 1 primary, 2 secondary. Phones are strings, e.g. "t", "aɪ", "ʃː"."""
    return [[("p", 0), ("ɾ", 0), ("i", 1)], ...]
```

Optionally, the module also has `teacher_text(piece, voice)`: it returns the text piece as the teacher should read
it, for example with the stress marks `words()` chose (а́). `frontend_check.py` then gives every sentence a `read`
built from it, so the teacher speaks the stress the model learns. Use it only with a teacher that reads such
marks without losing clarity: compare Whisper CER with and without them on a few sentences. Whisper scoring
ignores U+0301 stress marks.

It replaces eSpeak everywhere: in the profile, the alignment, training and inference. The profile records the
file's sha256 in its voice field, so a model trained with it refuses any other frontend version. Any
packages the module imports must be in the engine image: build one `FROM tiny-voca-recipe-engine:1` with them
(and any model files they need, so it runs offline) and set `ENGINE_IMAGE` to its name when you run the recipe.
Reuse what exists for the language (a stress tool, a lexicon) instead of writing rules by hand.

## Running a trained model

`export` writes the ONNX model and, next to the PyTorch weights, the `profile.json` and `tv.py` that register
the language with tiny-voca:

```bash
TV_PROFILE=profile.json python tv.py -m tiny_voca.infer --checkpoint voice.pt --voice M1 --text "..." --output out.wav
```

The ONNX model takes token ids. Producing them on a device needs the same frontend: eSpeak NG with the
profile's mapping, or the custom module.
