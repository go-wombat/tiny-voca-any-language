#!/usr/bin/env python3
"""Intelligibility: Whisper CER/WER of groups of clips against their texts. Lower is better; compare groups
on the same texts. Whisper service (GPU fp16 when present):

    python scripts/whisper_score.py --out /state/xx/runs/main/eval/asr.json --language xx --model openai/whisper-large-v3 \
        --revision <commit> --group "XX1 teacher=/state/xx/runs/main/eval/sets/XX1.jsonl" \
        --group "XX1 model=/state/xx/runs/main/eval/XX1/model/render.json:vocoded"

A group is NAME=MANIFEST[:SUBDIR]:
  * a .jsonl dataset (rows with id, audio, text[, split_text]); audio relative to its folder or absolute;
  * a render.json (render_set.py, teacher_voxcpm.py); audio is <its folder>/<SUBDIR>/<id>.wav.
The reference is `read` (digits spelled out) when a row has it, else `text`; with --numbers, digits in both
are spelled out (scripts/numerals.py). Greedy decoding, language forced.
"""
import argparse
import json
from pathlib import Path

import librosa
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from metrics import cer, corpus_rates, normalize, wer
from numerals import expand_numbers, whisper_digits

SR = 16000


def load_group(spec):
    manifest, _, subdir = spec.partition(":")
    manifest = Path(manifest)
    if manifest.suffix == ".json":
        clips = json.loads(manifest.read_text(encoding="utf-8"))["clips"]
        return [(c["id"], manifest.parent / subdir / f"{c['id']}.wav", c.get("read") or c["text"]) for c in clips]
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [(r["id"], manifest.parent / r["audio"], r.get("read") or r["text"]) for r in rows]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", action="append", required=True, help='"name=MANIFEST[:SUBDIR]"')
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--language", required=True)
    p.add_argument("--model", default="openai/whisper-large-v3")
    p.add_argument("--revision", required=True)
    p.add_argument("--numbers", help='JSON {"lang": num2words code, "decimal": ...}: spell out digits before scoring')
    p.add_argument("--symbols", help='JSON {"%%": "<word>", ...}: symbols Whisper writes for words (whisper.symbols)')
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    numbers = json.loads(a.numbers) if a.numbers else None
    spell = (lambda t: expand_numbers(t, numbers["lang"], numbers.get("decimal", "."))) if numbers else (lambda t: t)
    symbols = json.loads(a.symbols) if a.symbols else {}
    heard = lambda t: spell(whisper_digits(t, (numbers or {}).get("decimal", "."), symbols))   # Whisper's output
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(a.model, revision=a.revision)
    model = WhisperForConditionalGeneration.from_pretrained(a.model, revision=a.revision, dtype=dtype).to(device).eval()
    report = {"asr": f"{a.model}@{a.revision} language={a.language} greedy {dtype}",
              "normalization": "lowercase, hyphens and punctuation -> space", "groups": {}}
    for spec in a.group:
        label, source = spec.split("=", 1)
        items = load_group(source)
        if not items:
            raise SystemExit(f"no clips for {label}: {source}")
        rows = []
        for start in range(0, len(items), a.batch):
            chunk = items[start:start + a.batch]
            audio = [librosa.load(path, sr=SR, mono=True)[0] for _, path, _ in chunk]
            feats = processor(audio, sampling_rate=SR, return_tensors="pt").input_features.to(device, dtype)
            with torch.inference_mode():
                ids = model.generate(feats, language=a.language, task="transcribe", num_beams=1, max_new_tokens=200)
            for (clip_id, _, reference), hypothesis in zip(chunk, processor.batch_decode(ids, skip_special_tokens=True)):
                ref, hyp = normalize(spell(reference)), normalize(heard(hypothesis))
                rows.append({"id": clip_id, "reference": ref, "hypothesis": hyp, "cer": cer(ref, hyp), "wer": wer(ref, hyp)})
        total_cer, total_wer = corpus_rates([(r["reference"], r["hypothesis"]) for r in rows])
        report["groups"][label] = {"clips": len(rows), "cer": total_cer, "wer": total_wer, "rows": rows}
        print(f"{label:34s} n={len(rows):3d}  CER {100 * total_cer:5.2f}%  WER {100 * total_wer:5.2f}%", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
