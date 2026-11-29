#!/usr/bin/env python3
"""Build the language's tiny-voca profile (its sound inventory) from what the frontend says on the corpus.

Engine image, no profile registered yet:
    python scripts/make_profile.py --config /state/xx/language.json --texts /state/xx/texts/texts.jsonl --out /state/xx

1. Every sentence goes through tiny-voca's own text path (normalisation, punctuation chunks) and eSpeak NG
   with the configured voice, or through a custom frontend module (README, "Frontends"). Every phone
   (an eSpeak unit such as `t`, `aɪ`, `tʃ`, `ɑːɹ`) is counted.
2. Phones seen at least `frontend.min_count` times form the inventory. A rarer phone is mapped to the
   closest inventory phone by phonological feature distance (panphon), so its sentences stay. If nothing is
   close enough (distance > `frontend.max_merge_distance`), it stays unknown and frontend_check.py drops its
   sentences.
3. Phonetic classes come from panphon's features of each phone's first segment: vowel (syllabic), voiceless,
   voiceless fricative, stop/affricate (closure). tiny-voca derives its masks and annotation checks from them.
4. The alignment recogniser (wav2vec2-lv-60-espeak-cv-ft) must have a label for every phone. A phone it
   lacks is aligned with its closest label: without length mark, without diacritics, else by features.
5. tiny-voca's model config is written for the configured voices (Config.for_language).
Output in --out: profile.json (what scripts/tv.py loads), config.json, profile_report.json.
"""
import argparse
import json
import sys
import unicodedata
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import panphon
import panphon.distance
from huggingface_hub import hf_hub_download

ALIGNER = "facebook/wav2vec2-lv-60-espeak-cv-ft"
FT = panphon.FeatureTable()
DIST = panphon.distance.Distance()
_SETUP = {}


def init_worker(voice, module, numbers):
    from tiny_voca import text
    _SETUP["voice"] = voice
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if numbers:
        from tv import patch_numbers
        patch_numbers(numbers)
    if module:
        from tv import load_frontend
        custom = load_frontend(module)
        text.espeak_words = lambda piece, v=None: custom.words(piece, voice)


def phones_of(sentence):
    from tiny_voca import text
    out = []
    for punctuation, piece in text.chunks(text.normalize_text(sentence)):
        if not punctuation:
            for word in text.espeak_words(piece, _SETUP["voice"]):
                out += [phone for phone, _ in word]
    return out


def segments(phone):
    try:
        return FT.word_fts(phone)
    except Exception:
        return []


def feature(segment, name):
    try:
        return segment[name]
    except Exception:
        return 0


def strip_marks(phone):
    return "".join(c for c in unicodedata.normalize("NFD", phone) if not unicodedata.combining(c))


def distance(a, b):
    try:
        return DIST.weighted_feature_edit_distance(a, b)
    except Exception:
        return float("inf")


def nearest(phone, candidates):
    scored = sorted((distance(phone, c), c) for c in candidates if c != phone)
    return scored[0] if scored else (float("inf"), None)


def classify(phone):
    segs = segments(phone)
    if not segs:   # panphon does not know the symbol: fall back to its base letters
        segs = segments(strip_marks(phone).replace("ː", "")) or []
    first = segs[0] if segs else None
    if first is None:
        vowel = any(c in "aeiouyæøɑɐɒɔəɛɜɞɤɨɪɯɵɶʉʊʌʏ" for c in phone)
        return {"vowel": vowel, "voiceless": False, "fricative": False, "closure": False, "known": False}
    vowel = feature(first, "syl") > 0 and feature(first, "cons") <= 0
    voiceless = not vowel and all(feature(s, "voi") < 0 for s in segs)
    fricative = voiceless and feature(first, "cont") > 0 and feature(first, "son") < 0
    closure = not vowel and feature(first, "cont") < 0 and feature(first, "son") < 0
    return {"vowel": vowel, "voiceless": voiceless, "fricative": fricative, "closure": closure, "known": True}


def aligner_label(phone, vocabulary):
    if phone in vocabulary:
        return None
    for candidate in (phone.replace("ː", ""), strip_marks(phone), strip_marks(phone).replace("ː", "")):
        if candidate in vocabulary:
            return candidate
    _, best = nearest(phone, [label for label in vocabulary if label and not label.startswith("<") and label != "|"])
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--texts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    c = json.loads(a.config.read_text(encoding="utf-8"))
    f = c["frontend"]
    module = f.get("module")
    voice = f.get("voice", c["language"])
    sentences = [json.loads(l)["text"] for l in a.texts.read_text(encoding="utf-8").splitlines() if l.strip()]
    numbers = f.get("numbers")
    with Pool(a.workers, initializer=init_worker, initargs=(voice, module, numbers)) as pool:
        counts = Counter(ph for phones in pool.imap(phones_of, sentences, chunksize=64) for ph in phones)
    min_count = f.get("min_count", 30)
    inventory = sorted((ph for ph, n in counts.items() if n >= min_count), key=lambda ph: (-counts[ph], ph))
    rare = sorted(ph for ph, n in counts.items() if n < min_count)
    merges, unknown = {}, []
    for ph in rare:
        d, target = nearest(ph, inventory)
        if target is not None and d <= f.get("max_merge_distance", 3.0):
            merges[ph] = [target]
        else:
            unknown.append(ph)
    classes = {ph: classify(ph) for ph in inventory}
    revision = f.get("aligner_revision", "ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4")   # as baked into the engine image
    vocabulary = json.loads(Path(hf_hub_download(ALIGNER, "vocab.json", revision=revision)).read_text())
    labels = {ph: label for ph in inventory if (label := aligner_label(ph, vocabulary))}
    voice_field = voice
    if module:
        import hashlib
        voice_field = f"custom:{Path(module).name}:{hashlib.sha256(Path(module).read_bytes()).hexdigest()[:16]}"
    profile = {
        "language": c["language"], "locale": f.get("locale", c["language"]), "version": 1, "espeak_voice": voice_field,
        "consonants": [ph for ph in inventory if not classes[ph]["vowel"]],
        "vowels": [ph for ph in inventory if classes[ph]["vowel"]],
        "voiceless": sorted(ph for ph in inventory if classes[ph]["voiceless"]),
        "fricatives": sorted(ph for ph in inventory if classes[ph]["fricative"]),
        "closure_consonants": sorted(ph for ph in inventory if classes[ph]["closure"]),
        "canonical_map": merges, "aligner_labels": labels, "asr_language": c["whisper"]["language"],
        "abbreviations": f.get("abbreviations", []), "expansions": f.get("expansions", {}),
        "frontend": {"module": module, "voice": voice} if module else None, "numbers": numbers,
        "alignment": c.get("alignment", {})}   # optional overrides, scripts/tv.py register_alignment
    (a.out / "profile.json").write_text(json.dumps(profile, indent=1, ensure_ascii=False), encoding="utf-8")
    report = {"sentences": len(sentences), "phone_counts": dict(counts.most_common()), "inventory": len(inventory),
              "merged_rare": merges, "unknown": unknown, "unclassified": [ph for ph in inventory if not classes[ph]["known"]],
              "aligner_labels": labels}
    (a.out / "profile_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from tv import register
    from tiny_voca.config import Config
    register(a.out / "profile.json")
    config = Config.for_language(c["language"], [v["id"] for v in c["voices"]])
    (a.out / "config.json").write_text(json.dumps(config.to_dict(), indent=2))
    print(json.dumps({"inventory": len(inventory), "consonants": len(profile["consonants"]), "vowels": len(profile["vowels"]),
                      "merged_rare": len(merges), "unknown": unknown, "aligner_mapped": len(labels),
                      "unclassified": report["unclassified"], "vocab_size": config.vocab_size}, ensure_ascii=False))


if __name__ == "__main__":
    main()
