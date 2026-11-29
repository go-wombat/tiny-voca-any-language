#!/usr/bin/env python3
"""Whisper reads every teacher clip back, so only clips that say the right words are trained on.

Whisper service (GPU, fp16), one process per card:
    python scripts/whisper_check.py --root /state/xx/corpus/XX1 --out /state/xx/corpus/XX1/asr-0.jsonl --shard 0/2 \
        --language xx --model openai/whisper-large-v3 --revision <commit>
Reads <root>/shard-*/clips.jsonl (audio in <shard>/wav/<id>.wav) and appends one row per clip: id, shard
folder, normalised reference and hypothesis, CER, audio seconds. A retried clip is another shard folder with
the same id, so a row is identified by (folder, id); rows already in --out are skipped. With --numbers,
digits in Whisper's output are spelled out like the reference (after numerals.whisper_digits: "477 789",
"76.12", and --symbols such as "%"). Greedy decoding with the language forced;
for filtering, not for published numbers (whisper_score.py is the evaluation).
"""
import argparse
import json
from pathlib import Path

import librosa
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from metrics import cer, normalize
from numerals import expand_numbers, whisper_digits

SR = 16000


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", default="0/1", help="K/N over the sorted clip list")
    p.add_argument("--language", required=True, help="Whisper language code")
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
    clips = []
    for log in sorted(a.root.glob("shard-*/clips.jsonl")):
        clips += [(log.parent, json.loads(line)) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    clips.sort(key=lambda x: (x[1]["id"], str(x[0])))
    k, n = map(int, a.shard.split("/"))
    done = set()
    if a.out.exists():
        done = {(r["dir"], r["id"]) for r in map(json.loads, filter(str.strip, a.out.read_text(encoding="utf-8").splitlines()))}
    todo = [c for i, c in enumerate(clips) if i % n == k and (str(c[0]), c[1]["id"]) not in done]
    print(json.dumps({"clips": len(clips), "this_shard_todo": len(todo), "done": len(done)}), flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = WhisperProcessor.from_pretrained(a.model, revision=a.revision)
    model = WhisperForConditionalGeneration.from_pretrained(a.model, revision=a.revision, dtype=dtype).to(device).eval()
    with a.out.open("a", encoding="utf-8") as out:
        for start in range(0, len(todo), a.batch):
            chunk = todo[start:start + a.batch]
            audio = [librosa.load(d / "wav" / f"{c['id']}.wav", sr=SR, mono=True)[0] for d, c in chunk]
            feats = processor(audio, sampling_rate=SR, return_tensors="pt").input_features.to(device, dtype)
            with torch.inference_mode():
                ids = model.generate(feats, language=a.language, task="transcribe", num_beams=1, max_new_tokens=200)
            for (d, c), hyp in zip(chunk, processor.batch_decode(ids, skip_special_tokens=True)):
                ref, hyp = normalize(spell(c.get("read") or c["text"])), normalize(heard(hyp))
                out.write(json.dumps({"id": c["id"], "dir": str(d), "reference": ref, "hypothesis": hyp,
                                      "cer": cer(ref, hyp), "audio_seconds": c["audio_seconds"]}, ensure_ascii=False) + "\n")
            out.flush()
            if start % (a.batch * 50) == 0:
                print(json.dumps({"done": start + len(chunk), "of": len(todo)}), flush=True)
    print(json.dumps({"finished": len(todo)}), flush=True)


if __name__ == "__main__":
    main()
