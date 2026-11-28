# Notes for agents working on this repository

## What this is

A general recipe: synthetic teacher speech → tiny-voca in any language. `recipe.py` drives the stages from the
host, and every step runs in a container (`compose.yaml`).

A language is one JSON file (`language.template.json`). The sound inventory comes from eSpeak NG or a custom
frontend module, built automatically by `scripts/make_profile.py`.

## Rules

- **General, not one setup.** No language configs, voices, hosts, GPU models, disk paths or results of a
  particular project in this repository.
  - Defaults must be safe for any language and any NVIDIA GPU.
  - The repository owner asked for this, and for no smoke-test mode.
- **Upstream first.** The base recipe is upstream tiny-voca's (`prepare` → `annotate` → `train`, from
  scratch).
  - Additions are optional `extras`, off unless measured to help on synthetic speech in general.
  - Prefer existing libraries (eSpeak NG, panphon, Whisper, torchmetrics) over new code.
- **Don't edit the engine.** tiny-voca-it is pinned in `docker/Dockerfile.engine`. Changes go through
  `scripts/tv.py` (profile registration) or a wrapper that asserts the lines it replaces exist
  (`train_texture_low.py`, `train_vocoder_smooth.py`).
- **Everything runs in Docker.** The driver uses only the Python standard library.
- **Pin everything that changes results:** model revisions, package versions, source files by sha256.
- **Licences:** a teacher's output must be allowed as training data for another speech model. Check every
  dataset and model before adding it.
- **Keep stages resumable:** never overwrite finished outputs; mark a stage done only at its end.
- **Evaluation:**
  - held-out sentences are the same for every voice;
  - compare systems on the same sentences;
  - DNSMOS and UTMOS are relative measures;
  - Whisper does not hear stress or tone errors, so a native listener checks those.
- **Secrets:** never commit tokens (`.env` is ignored).

## Layout

| path | what |
|---|---|
| `recipe.py` | driver: stages, GPU detection and spreading, logs, done markers, `choose`, `status` |
| `compose.yaml` | services `engine` (tiny-voca + eSpeak + aligner), `teacher` (VoxCPM2), `whisper` (same image), `quality` |
| `docker/` | the three images |
| `scripts/tv.py` | registers a generated profile with tiny-voca, then runs a tiny-voca module or script |
| `scripts/make_profile.py` | phone inventory, classes and aligner labels from the corpus |
| `scripts/` (rest) | the stage tools; each docstring says which service runs it |
| `docs/frontends.md` | eSpeak profiles, custom frontends, running a trained model |
