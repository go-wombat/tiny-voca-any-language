#!/usr/bin/env python3
"""Calibrate the forced aligner's labels on the teacher's own audio. Engine image, GPU, profile registered:

    TV_PROFILE=/state/xx/profile.json python scripts/tv.py scripts/calibrate_aligner.py \
        --profile /state/xx/profile.json --data /state/xx/dataset/raw --clips 400 --apply

tiny-voca times each phone by the probability the recogniser (wav2vec2 trained on eSpeak phones of many
languages) gives the phone's label. make_profile.py labels a phone with its own symbol whenever the recogniser
has that symbol. But the recogniser often writes a language's sound with another symbol than eSpeak's voice for
that language does (e.g. a Ukrainian "в", eSpeak "β", heard as "v" or "ʋ"). Its probability for eSpeak's symbol
is then near zero, and annotate rejects the clip ("weak_alignment", "low_confidence").

This script lets the recogniser transcribe --clips clips freely (greedy CTC), lines its output up with the
phones the frontend expects (edit distance), and counts, for every phone, which label the recogniser used. A
phone gets the label it was most often heard as when that label is clearly more common than its current one.
Writes <profile dir>/aligner_calibration.json; with --apply also profile.json's `aligner_labels` (the previous
mapping is kept as `aligner_labels_before_calibration`). Run it before annotate: the label map is part of the
annotations' identity.
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import soundfile as sf

from tiny_voca import languages
from tiny_voca.align import PhoneRecognizer
from tiny_voca.text import phonemize

NONE = "<none>"


def pair_up(expected, heard, label):
    """Edit-distance alignment of expected phones with heard labels: [(phone, label or NONE)]."""
    n, m = len(expected), len(heard)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
    for j in range(1, m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            same = 0 if label(expected[i - 1]) == heard[j - 1] else 1
            cost[i][j] = min(cost[i - 1][j - 1] + same, cost[i - 1][j] + 1, cost[i][j - 1] + 1)
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        same = 0 if label(expected[i - 1]) == heard[j - 1] else 1
        if cost[i][j] == cost[i - 1][j - 1] + same:
            pairs.append((expected[i - 1], heard[j - 1]))
            i, j = i - 1, j - 1
        elif cost[i][j] == cost[i - 1][j] + 1:
            pairs.append((expected[i - 1], NONE))
            i -= 1
        else:
            j -= 1
    pairs += [(expected[k], NONE) for k in range(i - 1, -1, -1)]
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True, help="dataset folder with train.jsonl (id, text, audio)")
    p.add_argument("--clips", type=int, default=400)
    p.add_argument("--min-count", type=int, default=20, help="fewest sightings of a phone to relabel it")
    p.add_argument("--ratio", type=float, default=1.0, help="how much more often the new label must be heard")
    p.add_argument("--apply", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    data = json.loads(a.profile.read_text(encoding="utf-8"))
    profile = languages.PROFILES[data["language"]]
    recognizer = PhoneRecognizer(device="cuda", profile=profile)
    names = {int(i): s for s, i in recognizer.vocabulary.items()}
    rows = [json.loads(l) for l in (a.data / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    random.Random(a.seed).shuffle(rows)
    heard_as, matched_before = defaultdict(Counter), [0, 0]
    for row in rows[:a.clips]:
        expected = [s for s in phonemize(row["text"], profile).symbols if s in profile.phone_set]
        wave, rate = sf.read(a.data / row["audio"], dtype="float32", always_2d=False)
        ids = recognizer.log_probs(wave, rate).argmax(-1)
        heard = [names[int(t)] for k, t in enumerate(ids) if t != recognizer.blank and (k == 0 or t != ids[k - 1])]
        for phone, label in pair_up(expected, heard, profile.aligner_label):
            heard_as[phone][label] += 1
            matched_before[0] += label == profile.aligner_label(phone)
            matched_before[1] += 1
    labels, report = dict(profile.aligner_labels), {}
    for phone in sorted(profile.phone_set):
        counts = heard_as.get(phone, Counter())
        current = profile.aligner_label(phone)
        best, best_count = next(((l, c) for l, c in counts.most_common() if l != NONE), (current, 0))
        change = (best != current and best_count >= a.min_count and best_count > a.ratio * counts[current])
        if change:
            labels[phone] = best
        report[phone] = {"seen": sum(counts.values()), "label": current, "label_share": round(counts[current] / max(sum(counts.values()), 1), 3),
                         "new_label": best if change else None, "heard_as": dict(counts.most_common(5))}
    labels = {k: v for k, v in sorted(labels.items()) if k != v}
    matched_after = sum(c for phone, counts in heard_as.items() for l, c in counts.items() if l == labels.get(phone, phone))
    summary = {"clips": min(a.clips, len(rows)), "phones": matched_before[1],
               "label_heard_before": round(matched_before[0] / max(matched_before[1], 1), 3),
               "label_heard_after": round(matched_after / max(matched_before[1], 1), 3),
               "changed": {k: [profile.aligner_label(k), v] for k, v in labels.items() if profile.aligner_label(k) != v},
               "aligner_labels": labels, "phones_detail": report}
    (a.profile.parent / "aligner_calibration.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("clips", "phones", "label_heard_before", "label_heard_after", "changed")},
                     ensure_ascii=False))
    if a.apply and summary["changed"]:
        data.setdefault("aligner_labels_before_calibration", data.get("aligner_labels", {}))
        data["aligner_labels"] = labels
        a.profile.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
