#!/usr/bin/env python3
"""Sentence list for the teacher, from the sources in language.json ("texts"). Standard library only.

    python scripts/texts.py --config /state/<lang>/language.json --out /state/<lang>/texts

Every source is downloaded once into <out>/sources/ and must match its sha256. A sentence is kept when it
  * has no digits (the teacher reads numbers its own way and Whisper writes digits back, so neither the
    filter nor the alignment could check them; eSpeak or the custom frontend reads numbers at inference);
  * has only the configured letters and punctuation, min_words..max_words words, at most max_chars characters;
  * is not a duplicate (after lowercasing and dropping punctuation) and not in an `exclude` file (jsonl rows
    with `text`, e.g. the texts of an evaluation set that must stay unseen).
Double quotes are dropped and spaces normalised. Then `held_out.validation` and `held_out.test` sentences of
at least `held_out.min_words` words are drawn (seeded): they are held out for EVERY voice, so no voice trains
on another voice's evaluation sentences.

Numbers, as upstream tiny-voca's templates: `templates.frames` are sentences written for the language with
slots, filled `templates.count` times (seeded) with digits:
  {int} 0-999, {big} 1,000-999,999, {year} 1900-2035, {decimal} e.g. 12,5 (with `frontend.numbers.decimal`),
  {month} a word from `templates.months`.
Write currency and units as words in the frame ("{int} kroner", "{decimal} procent"). The frontend spells
the digits out (num2words, scripts/numerals.py) and frontend_check.py stores that reading as `read`, which the
teacher reads. Template sentences are training data only, never held out.
Output: texts.jsonl (id t_<sha1[:16]>, text, source, license), splits.json, summary.json.
"""
import argparse
import hashlib
import json
import random
import re
import urllib.request
from pathlib import Path


def norm(text):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def fetch(source, folder):
    name = source.get("name") or source["url"].rstrip("/").split("/")[-1]
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(source["url"], timeout=120) as response:
            data = response.read()
        path.with_suffix(path.suffix + ".tmp").write_bytes(data)
        path.with_suffix(path.suffix + ".tmp").replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != source["sha256"]:
        raise SystemExit(f"{name}: sha256 {digest} differs from the configured {source['sha256']}")
    return name, path


def templates(config, seen):
    """Number sentences from `templates.frames` (training only)."""
    tpl = config.get("templates") or {}
    if not tpl.get("frames"):
        return []
    numbers = config.get("frontend", {}).get("numbers")
    if not numbers:   # without num2words the teacher and the frontend would each read digits their own way
        print("templates skipped: set frontend.numbers so digits are spelled out the same way everywhere", flush=True)
        return []
    decimal = numbers.get("decimal", ".")
    r = random.Random(tpl.get("seed", 1))
    slots = {"int": lambda: str(r.randint(0, 999)), "big": lambda: str(r.randint(1000, 999999)),
             "year": lambda: str(r.randint(1900, 2035)),
             "decimal": lambda: f"{r.randint(0, 99)}{decimal}{r.randint(1, 99)}",
             "month": lambda: r.choice(tpl.get("months") or ["?"])}
    out = []
    for _ in range(tpl.get("count", 2000)):
        frame = r.choice(tpl["frames"])
        text = re.sub(r"\{(\w+)\}", lambda m: slots[m.group(1)](), frame)
        if norm(text) in seen:
            continue
        seen.add(norm(text))
        out.append({"id": "n_" + hashlib.sha1(text.encode()).hexdigest()[:16], "text": text, "source": "templates",
                    "license": tpl.get("license", "templates written for this language config"), "template": True})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    t = json.loads(a.config.read_text(encoding="utf-8"))["texts"]
    allowed = re.compile(f"^[{t['letters']}{re.escape(t.get('punctuation', ' .,;:!?'))}\\s]+$")

    held_out = set()
    for path in t.get("exclude", []):
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                held_out |= {norm(row["text"]), norm(row.get("split_text") or row["text"])}
    seen, rows, dropped = set(), [], {}
    for source in t["sources"]:
        name, path = fetch(source, a.out / "sources")
        for raw in path.read_text(encoding="utf-8").splitlines():
            text = re.sub(r"\s+", " ", raw.replace('"', " ")).strip()
            words = text.split()
            reason = ("digits" if t.get("no_digits", True) and re.search(r"\d", text) else
                      "characters" if not allowed.match(text or "x") else
                      "length" if not (t.get("min_words", 3) <= len(words) <= t.get("max_words", 35)
                                       and len(text) <= t.get("max_chars", 250)) else
                      "excluded" if norm(text) in held_out else
                      "duplicate" if norm(text) in seen else None)
            if reason:
                dropped[reason] = dropped.get(reason, 0) + 1
                continue
            seen.add(norm(text))
            rows.append({"id": "t_" + hashlib.sha1(text.encode()).hexdigest()[:16], "text": text,
                         "source": name, "license": source["license"]})
    if t.get("limit"):
        rows = random.Random(t.get("seed", 1)).sample(rows, min(t["limit"], len(rows)))
    h = t.get("held_out", {})
    eligible = [r["id"] for r in rows if len(r["text"].split()) >= h.get("min_words", 6)]
    rows += templates(json.loads(a.config.read_text(encoding="utf-8")), seen)
    draw = random.Random(h.get("seed", 1)).sample(eligible, h.get("validation", 150) + h.get("test", 150))
    splits = {"validation": draw[: h.get("validation", 150)], "test": draw[h.get("validation", 150):]}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "texts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (a.out / "splits.json").write_text(json.dumps(splits, indent=1))
    summary = {"kept": len(rows), "templates": sum(1 for r in rows if r.get("template")), "dropped": dropped, "characters": sum(len(r["text"]) for r in rows),
               "validation": len(splits["validation"]), "test": len(splits["test"])}
    (a.out / "summary.json").write_text(json.dumps(summary))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
