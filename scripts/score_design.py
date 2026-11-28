#!/usr/bin/env python3
"""Rank voice-design candidates and make a listening file of the best ones. Quality service (CPU):

    python scripts/score_design.py --design /state/xx/design/XX1 --shortlist 3 --expected-f0 "[80, 180]"

Needs <design>/candidates.jsonl (voice_design.py) and <design>/asr.jsonl (whisper_check.py). A candidate
voice is one description x seed; its clips (one per design sentence) are scored with Whisper CER, DNSMOS
P808/OVRL, UTMOS and median pitch (pYIN). A candidate is eligible when every clip reads back with CER <=
--max-cer and its median pitch is inside --expected-f0 (Hz, e.g. a low range for a male voice). Eligible
candidates are ranked by the mean of P808 and UTMOS; the reference for a chosen candidate is its clip with
the best score. Writes <design>/ranking.json, <design>/shortlist.wav (each shortlisted voice's clips back to
back, loudness-matched, a pause between voices) and shortlist.txt (the order and candidate ids).
Listening decides: the scores only exclude broken samples and order the rest.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score as dnsmos

SR = 24000


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--shortlist", type=int, default=3)
    p.add_argument("--max-cer", type=float, default=0.02)
    p.add_argument("--expected-f0", default="[60, 400]", help="JSON [low, high] Hz for the median pitch")
    a = p.parse_args()
    low, high = json.loads(a.expected_f0)
    candidates = [json.loads(l) for l in (a.design / "candidates.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    asr = {r["id"]: r for r in (json.loads(l) for l in (a.design / "asr.jsonl").read_text(encoding="utf-8").splitlines()
                                if l.strip())}
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()
    clips = []
    for c in candidates:
        y, _ = librosa.load(a.design / c["audio"], sr=SR, mono=True)
        y16 = librosa.resample(y, orig_sr=SR, target_sr=16000)
        p808, _, _, ovrl = dnsmos(torch.from_numpy(y16), 16000, personalized=False).tolist()
        with torch.no_grad():
            ut = float(utmos(torch.from_numpy(y16)[None], 16000).item())
        f0, voiced, _ = librosa.pyin(y, fmin=50, fmax=500, sr=SR, frame_length=2048, hop_length=256)
        f0 = f0[voiced & np.isfinite(f0)]
        clips.append({**c, "cer": asr[c["id"]]["cer"], "hypothesis": asr[c["id"]]["hypothesis"], "P808": p808, "OVRL": ovrl,
                      "UTMOS": ut, "f0_median": float(np.median(f0)) if len(f0) else None,
                      "chars_per_second": len(c["text"]) / (len(y) / SR), "score": (p808 + ut) / 2})
    groups = defaultdict(list)
    for c in clips:
        groups[(c["design"], c["seed"])].append(c)
    ranked = []
    for (design, seed), members in groups.items():
        f0s = [m["f0_median"] for m in members if m["f0_median"]]
        f0 = float(np.median(f0s)) if f0s else None
        eligible = all(m["cer"] <= a.max_cer for m in members) and f0 is not None and low <= f0 <= high
        best = max(members, key=lambda m: m["score"])
        ranked.append({"candidate": f"{design}-s{seed}", "id": best["id"], "description": best["description"],
                       "eligible": eligible, "score": float(np.mean([m["score"] for m in members])),
                       "max_cer": max(m["cer"] for m in members), "f0_median": f0,
                       "P808": float(np.mean([m["P808"] for m in members])), "UTMOS": float(np.mean([m["UTMOS"] for m in members])),
                       "chars_per_second": float(np.mean([m["chars_per_second"] for m in members])),
                       "clips": [m["id"] for m in members]})
    ranked.sort(key=lambda r: (not r["eligible"], -r["score"]))
    shortlist = [r for r in ranked if r["eligible"]][: a.shortlist]
    (a.design / "ranking.json").write_text(json.dumps({"shortlist": shortlist, "all": ranked, "clips": clips},
                                                      indent=2, ensure_ascii=False))
    out, notes = [], []
    by_id = {c["id"]: c for c in clips}
    for n, r in enumerate(shortlist, 1):
        notes.append(f"{n}. {r['id']} (choose this id)  score {r['score']:.2f}  pitch {r['f0_median']:.0f} Hz  "
                     f"{r['description']}")
        for clip_id in r["clips"]:
            y, _ = librosa.load(a.design / by_id[clip_id]["audio"], sr=SR, mono=True)
            y = y * (10 ** (-23 / 20) / max(float(np.sqrt(np.mean(y ** 2))), 1e-6))
            out += [y, np.zeros(int(0.6 * SR), np.float32)]
        out.append(np.zeros(int(1.5 * SR), np.float32))
    if out:
        y = np.concatenate(out)
        sf.write(a.design / "shortlist.wav", y / max(1.0, float(np.abs(y).max()) / 0.97), SR, subtype="PCM_16")
    (a.design / "shortlist.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    for r in ranked:
        print(f"{'*' if r in shortlist else ' '} {r['candidate']:24s} eligible {str(r['eligible']):5s} score {r['score']:.2f} "
              f"CER max {100 * r['max_cer']:.1f}% pitch {r['f0_median'] or 0:.0f} Hz", flush=True)


if __name__ == "__main__":
    main()
