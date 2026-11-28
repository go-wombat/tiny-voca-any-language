#!/usr/bin/env python3
"""Listening file: each sentence in every version back to back, then a pause. Quality service:

    python scripts/listen.py --set /state/xx/runs/main/eval/sets/XX1.jsonl --output /state/xx/runs/main/listen/XX1.wav \
        --version teacher=/state/xx/runs/main/eval/XX1/teacher --version model=/state/xx/runs/main/eval/XX1/model/vocoded

Sentences: --ids, or --pick N (seeded sample of rows with at least --min-words words, in set order). Every
clip is loudness-matched to -23 dBFS RMS and cut at --max-seconds, so the versions differ only in how they
sound. Next to the wav, <output>.txt lists the play order and the texts.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 24000


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--set", type=Path, required=True, help="jsonl with id and text")
    p.add_argument("--ids", nargs="+")
    p.add_argument("--pick", type=int, default=6)
    p.add_argument("--min-words", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--version", action="append", required=True, help="NAME=folder with <id>.wav, in play order")
    p.add_argument("--gap", type=float, default=0.6)
    p.add_argument("--pause", type=float, default=1.8)
    p.add_argument("--max-seconds", type=float, default=14.0)
    a = p.parse_args()
    rows = [json.loads(line) for line in a.set.read_text(encoding="utf-8").splitlines() if line.strip()]
    if a.ids:
        chosen = [r for r in rows if r["id"] in set(a.ids)]
    else:
        eligible = [r for r in rows if len(r["text"].split()) >= a.min_words] or rows
        keep = {r["id"] for r in random.Random(a.seed).sample(eligible, min(a.pick, len(eligible)))}
        chosen = [r for r in rows if r["id"] in keep]
    versions = [v.split("=", 1) for v in a.version]
    out, notes = [], [f"Order in every group: {', '.join(f'{i + 1} = {n}' for i, (n, _) in enumerate(versions))}", ""]
    for k, row in enumerate(chosen, 1):
        notes.append(f"{k}. {row['text']}")
        for i, (name, folder) in enumerate(versions):
            y, sr = sf.read(Path(folder) / f"{row['id']}.wav", dtype="float32")
            assert sr == SR, (folder, sr)
            y = y.reshape(len(y), -1).mean(axis=1)[: int(SR * a.max_seconds)]
            y = y * (10 ** (-23 / 20) / max(float(np.sqrt(np.mean(y ** 2))), 1e-6))
            out += [y, np.zeros(int(SR * (a.gap if i < len(versions) - 1 else a.pause)), np.float32)]
    y = np.concatenate(out)
    y = y / max(1.0, float(np.abs(y).max()) / 0.97)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(a.output, y, SR, subtype="PCM_16")
    a.output.with_suffix(".txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    print(f"{a.output} {len(y) / SR:.1f} s, {len(chosen)} sentences")


if __name__ == "__main__":
    main()
