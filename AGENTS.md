# Notes for agents working on this repository

## What this is

A generic recipe: synthetic teacher speech → tiny-voca in any language. `recipe.py` drives the stages from
the host and every step runs in a container (`compose.yaml`).

The repository holds **no language**: no language configs, no kit images, no reference voices. Those belong
to each language's own project, which points `recipe.py` at its config.

## Rules

- **Everything runs in Docker.** The driver itself uses only the Python standard library.
- **Pin everything that changes results:** model revisions, package versions, source files by sha256. A run
  must be reproducible from the config and this repository at a commit.
- **Read the licence of every teacher, dataset and model before use.** A teacher's output must be allowed as
  training data for another speech model. fishaudio/drama-3, for one, forbids it.
- **No smoke-test mode and no bundled languages.** The repository owner asked for this.
- **Keep stages resumable and idempotent.** A stage writes new folders, never overwrites finished outputs,
  and marks itself done only at the end.
- **Language-specific code goes into the language kit, not into `scripts/`.** A script here may take a
  language code or a config path, never hard-code a language.
- **Evaluation discipline:**
  - held-out sentences are the same for every voice;
  - compare systems on the same sentences;
  - DNSMOS and UTMOS are relative measures (neither is trained on most languages);
  - Whisper does not hear stress or tone errors, so a native listener must check those.
- **Secrets:** never commit tokens (`.env` is ignored). Pass them to containers on stdin, never on the
  command line or in files.

## Layout

| path | what |
|---|---|
| `recipe.py` | the driver: stages, GPU spreading, logs, done markers, `choose`, `status` |
| `compose.yaml` | services `kit` (the language kit image), `teacher` (VoxCPM2), `whisper` (same image), `quality` (CPU scores) |
| `docker/` | the teacher and scoring images |
| `scripts/` | the stage tools; each script's docstring says which service runs it |
| `language.template.json` | every config key, with placeholders |
| `docs/language-kit.md` | what a language kit image must provide |

## Where the defaults come from

The training, vocoder, trim and evaluation defaults are the recipe of the Danish port's v1.0 release
(gowombat/tiny-voca-da). On 120 held-out sentences it reached Whisper CER 7.2% against 8.1% for the real
recordings, with DNSMOS P808 3.63 against 3.68. Change a default only with a measured reason, and write the
reason next to the change.
