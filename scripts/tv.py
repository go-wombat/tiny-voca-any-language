#!/usr/bin/env python3
"""Run a tiny-voca command with this language's profile registered. Engine image.

    TV_PROFILE=/state/xx/profile.json python scripts/tv.py -m tiny_voca.train --train ...
    TV_PROFILE=/state/xx/profile.json python scripts/tv.py scripts/render_set.py --checkpoint ...

tiny-voca (the tiny-voca-it fork pinned in docker/Dockerfile.engine) looks a language up in
`tiny_voca.languages.PROFILES` when it needs it. This launcher builds a `LanguageProfile` from the JSON that
`make_profile.py` wrote, adds it to that table, and then runs the module or script. Nothing in the fork is
edited, and the same launcher with the same JSON is all a user needs to run the trained model.

If the profile names a custom frontend (`frontend.module`: a Python file with `words(text, voice)` returning
words as lists of `(phone, stress)` pairs, the shape of `tiny_voca.text.espeak_words`), it replaces eSpeak
for this process (and, if it has `teacher_text(piece, voice)`, frontend_check.py stores what the teacher should
read). The profile's voice field then reads `custom:<file>:<sha256 prefix>`; it is part of the
profile identity, so a model trained with one frontend refuses another.

If the profile has `numbers` ({"lang": num2words code, "decimal": "," or "."}), digits are spelled out with
num2words (scripts/numerals.py) before the frontend, exactly as the teacher read them. This is recorded as the
expansion key "<numbers>" in the profile identity, so a model trained with it refuses a profile without it.

Also turns off numba's on-disk cache: several processes writing librosa's cache at once corrupt it and the
next process segfaults (BrokenProcessPool). Compiling in memory gives identical results.
"""
import hashlib
import importlib.util
import json
import os
import runpy
import sys
from pathlib import Path
from types import MappingProxyType

import numba


def _without_cache(decorator):
    def wrapped(*args, **kwargs):
        kwargs.pop("cache", None)
        return decorator(*args, **kwargs)
    return wrapped


for _name in ("jit", "njit", "vectorize", "guvectorize", "stencil"):
    if hasattr(numba, _name):
        setattr(numba, _name, _without_cache(getattr(numba, _name)))


def load_frontend(path):
    spec = importlib.util.spec_from_file_location("tv_custom_frontend", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


NUMBERS_KEY = "<numbers>"


def patch_numbers(numbers):
    """Spell out digits in tiny-voca's text normalisation (train, alignment and inference alike)."""
    from tiny_voca import text
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from numerals import expand_numbers
    original = text.normalize_text
    text.normalize_text = lambda value, profile=None: original(
        expand_numbers(value, numbers["lang"], numbers.get("decimal", ".")), profile)


def register(path):
    """Add the profile in `path` to tiny_voca's profile table; returns it."""
    from tiny_voca import languages, text
    p = json.loads(Path(path).read_text(encoding="utf-8"))
    frontend = p.get("frontend") or {}
    if frontend.get("module"):
        module_path = Path(frontend["module"])
        digest = hashlib.sha256(module_path.read_bytes()).hexdigest()
        if not p["espeak_voice"].endswith(digest[:16]):
            raise SystemExit(f"frontend module {module_path} changed since the profile was made")
        custom = load_frontend(module_path)
        text.espeak_words = lambda piece, voice=None: custom.words(piece, frontend.get("voice"))
        text.custom_frontend = (custom, frontend.get("voice"))   # frontend_check.py uses its optional teacher_text()
    expansions = dict(p.get("expansions", {}))
    if p.get("numbers"):
        patch_numbers(p["numbers"])
        expansions[NUMBERS_KEY] = f"num2words:{p['numbers']['lang']}:{p['numbers'].get('decimal', '.')}"
    profile = languages.LanguageProfile(
        language=p["language"], locale=p["locale"], version=p["version"], espeak_voice=p["espeak_voice"],
        consonants=tuple(p["consonants"]), vowels=tuple(p["vowels"]), voiceless=frozenset(p["voiceless"]),
        fricatives=frozenset(p["fricatives"]), abbreviations=frozenset(p.get("abbreviations", [])),
        canonical_map=MappingProxyType({k: tuple(v) for k, v in p.get("canonical_map", {}).items()}),
        expansions=MappingProxyType(expansions),
        aligner_labels=MappingProxyType(p.get("aligner_labels", {})),
        default_asr_language=p.get("asr_language", p["language"]),
        closure_consonants=frozenset(p.get("closure_consonants", [])))
    if profile.language == "en":
        raise SystemExit("English is tiny-voca's own legacy profile; use upstream tiny-voca for English")
    languages.PROFILES = MappingProxyType({**languages.PROFILES, profile.language: profile})
    register_alignment(profile.language, p.get("alignment") or {})
    return profile


def register_alignment(language, settings):
    """tiny_voca.align keeps two alignment settings per language, for en and it only:
    - the phone onset relative to its first emission frame: -0.019 s for both, a property of the recogniser
      rather than of a language, so it is the default here;
    - the closure shift (dB drop that moves a stop's start back over the vowel's tail), an Italian fix for
      geminate stops; None (off, as for English) by default.
    A language config's `alignment` ({"onset_offset": ..., "closure_drop_db": ...}) overrides them."""
    from tiny_voca import align
    align.ONSET_OFFSET.setdefault(language, settings.get("onset_offset", -0.019))
    align.CLOSURE_DROP_DB.setdefault(language, settings.get("closure_drop_db"))


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if os.environ.get("TV_PROFILE"):
        register(os.environ["TV_PROFILE"])
    if sys.argv[1] == "-m":
        module = sys.argv[2]
        sys.argv = [module] + sys.argv[3:]
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    else:
        script = sys.argv[1]
        sys.argv = sys.argv[1:]
        sys.path.insert(0, str(Path(script).resolve().parent))
        runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
