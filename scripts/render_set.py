#!/usr/bin/env python3
"""Render a sentence set with a voice model, twice: tiny-voca's built-in source-filter output ("dsp") and
the same synthesis re-voiced by the neural vocoder ("vocoded", what ships). Kit image, CPU:

    python scripts/render_set.py --checkpoint /state/xx/runs/main/voice/inference.pt \
        --vocoder /state/xx/runs/main/vocoder/vocoder.pt --set /state/xx/runs/main/eval/sets/XX1.jsonl \
        --voice XX1 --output /state/xx/runs/main/eval/XX1/model

Same code path as `python -m tiny_voca.infer --vocoder`, seed 0. Every file gets one gain, min(1, 0.99/peak).
Output: <output>/{dsp,vocoded}/<id>.wav (24 kHz, 16-bit) and <output>/render.json (`clips`, as
whisper_score.py reads).
"""
import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
from tiny_voca.infer import load_model, match_frontend, speak, vocode
from tiny_voca.vocoder import load_vocoder


def scaled(wave):
    peak = float(wave.abs().max())
    return (wave * min(1.0, 0.99 / peak) if peak > 0 else wave).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--vocoder", type=Path, required=True)
    p.add_argument("--set", type=Path, required=True, help="jsonl rows with id and text")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--voice", required=True)
    a = p.parse_args()
    rows = [json.loads(l) for l in a.set.read_text(encoding="utf-8").splitlines() if l.strip()]
    for sub in ("dsp", "vocoded"):
        (a.output / sub).mkdir(parents=True, exist_ok=True)
    match_frontend(a.checkpoint)
    model = load_model(a.checkpoint, "cpu")
    vocoder = load_vocoder(a.vocoder)
    report = {"checkpoint": str(a.checkpoint), "vocoder": str(a.vocoder), "set": str(a.set), "voice": a.voice, "clips": []}
    with torch.inference_mode():
        for row in rows:
            wave, phones, details = speak(model, row["text"], a.voice, seed=0)
            voiced = vocode(model, wave, details, vocoder, a.voice)
            sf.write(a.output / "dsp" / f"{row['id']}.wav", scaled(wave), model.config.sample_rate, subtype="PCM_16")
            sf.write(a.output / "vocoded" / f"{row['id']}.wav", scaled(voiced), model.config.sample_rate, subtype="PCM_16")
            report["clips"].append({"id": row["id"], "text": row["text"], "phones": list(phones.symbols)})
    (a.output / "render.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"rendered {len(rows)} sentences -> {a.output}/{{dsp,vocoded}}")


if __name__ == "__main__":
    main()
