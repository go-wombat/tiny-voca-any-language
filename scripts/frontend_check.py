#!/usr/bin/env python3
"""Drop sentences the language's frontend cannot read, before any teacher time is spent on them.

Engine image, with the language profile registered (scripts/tv.py):
    TV_PROFILE=/state/xx/profile.json python scripts/tv.py scripts/frontend_check.py --config /state/xx/config.json \
        --texts /state/xx/texts/texts.jsonl --splits /state/xx/texts/splits.json
A sentence is dropped when the frontend reports unknown symbols or more tokens than the model takes
(config max_tokens). A kept sentence with digits gets `read`: its text after the frontend's normalisation
(digits spelled out, scripts/numerals.py), which is what the teacher reads. If the custom frontend has
`teacher_text(piece, voice)` (e.g. the stress marks it chose), every kept sentence gets `read`, built from it. texts.jsonl and splits.json are rewritten in place; the dropped rows go to
frontend_rejected.jsonl and the counts are added to summary.json, all next to texts.jsonl.
"""
import argparse
import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from tiny_voca.config import Config
from tiny_voca import text as frontend
from tiny_voca.text import phonemize


def teacher_reading(text, profile, piece_text, voice):
    """`text` with each text piece (as tiny-voca chunks it) replaced by piece_text(piece, voice)."""
    out, position = [], 0
    for punctuation, piece in frontend.chunks(text, profile):
        if punctuation:
            continue
        at = text.index(piece, position)
        out += [text[position:at], piece_text(piece, voice)]
        position = at + len(piece)
    return "".join(out + [text[position:]])


_SETUP = {}


def check(row):
    """(row with `read` if needed, None) for a kept sentence, (row with `reason`, unknown symbols) for a dropped one."""
    config, piece_text, voice = _SETUP["config"], _SETUP["piece_text"], _SETUP["voice"]
    unknown = ()
    try:
        ph = phonemize(row["text"], config.profile)
        reason = ("unknown symbols" if ph.unknown else
                  "too many tokens" if len(ph.ids) > config.max_tokens else None)
        unknown = tuple(ph.unknown)
    except Exception as error:   # a frontend that raises on a sentence rejects it, with the reason
        reason = f"frontend error: {type(error).__name__}"
    if reason:
        return {**row, "reason": reason}, unknown
    if piece_text is not None:
        normalized = frontend.normalize_text(row["text"], config.profile)
        row = {**row, "read": teacher_reading(normalized, config.profile, piece_text, voice)}
    elif any(ch.isdigit() for ch in row["text"]):
        row = {**row, "read": frontend.normalize_text(row["text"], config.profile)}
    return row, None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--texts", type=Path, required=True)
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    config = Config.from_dict(json.loads(a.config.read_text()))
    rows = [json.loads(line) for line in a.texts.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept, rejected, reasons, unknown = [], [], Counter(), Counter()
    custom, voice = getattr(frontend, "custom_frontend", (None, None))
    _SETUP.update(config=config, piece_text=getattr(custom, "teacher_text", None), voice=voice)
    with Pool(a.workers) as pool:   # forked workers inherit the registered profile and frontend
        results = pool.map(check, rows, chunksize=64)
    for row, dropped in results:
        if dropped is None:
            kept.append(row)
        else:
            reasons[row["reason"]] += 1
            unknown.update(dropped)
            rejected.append(row)
    ids = {r["id"] for r in kept}
    splits = {k: [i for i in v if i in ids] for k, v in json.loads(a.splits.read_text()).items()}
    a.texts.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    a.splits.write_text(json.dumps(splits, indent=1))
    folder = a.texts.parent
    (folder / "frontend_rejected.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rejected),
                                                    encoding="utf-8")
    summary = json.loads((folder / "summary.json").read_text())
    summary.update(frontend_rejected=dict(reasons), frontend_unknown_top=dict(unknown.most_common(20)), kept=len(kept),
                   validation=len(splits["validation"]), test=len(splits["test"]))
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))
    if len(kept) < 0.9 * len(rows):
        print(f"warning: the frontend rejected {len(rows) - len(kept)} of {len(rows)} sentences; see profile_report.json",
              file=sys.stderr)


if __name__ == "__main__":
    main()
