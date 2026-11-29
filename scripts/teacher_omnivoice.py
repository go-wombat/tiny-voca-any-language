#!/usr/bin/env python3
"""Teacher speech: OmniVoice (k2-fsa, Apache-2.0, 600+ languages) clones ONE reference clip on many sentences.

OmniVoice teacher image, GPU:
    python scripts/teacher_omnivoice.py --set /state/xx/texts/texts.jsonl --output /state/xx/corpus/XX1/shard-0 \
        --reference-audio /state/xx/voices/XX1.wav --reference-text "..." --language xx --shard 0/4 --subtype PCM_16
Same contract as teacher_voxcpm.py: rows i with i % N == K of --set (--shard K/N); each row reads `read` if it has
one (digits spelled out, stress marks from a custom frontend), else `text`. Output: 24 kHz <output>/wav/<id>.wav,
<output>/clips.jsonl (one row per finished clip; a restart skips those ids) and, at the end, <output>/render.json.

Sentences of similar length are rendered together, --batch at a time; each batch is seeded with --seed plus the
row index of its first sentence, so a retry with another --seed gives other takes. --steps and --guidance are
OmniVoice's num_step and guidance_scale (the model card's defaults: 32 and 2.0). Stops cleanly below --min-free-gb.
The weights (OMNIVOICE_MODEL at OMNIVOICE_REVISION, set in the image) are downloaded once into HF_HOME.
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from omnivoice import OmniVoice

RATE = 24000


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", type=Path, required=True, help="jsonl rows with id and text")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference-audio", required=True)
    p.add_argument("--reference-text", required=True)
    p.add_argument("--language", required=True, help="language code, e.g. uk")
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--guidance", type=float, default=2.0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--subtype", default="FLOAT")
    p.add_argument("--min-free-gb", type=float, default=8.0)
    a = p.parse_args()
    weights = snapshot_download(os.environ["OMNIVOICE_MODEL"], revision=os.environ["OMNIVOICE_REVISION"])   # HF_HOME cache
    model = OmniVoice.from_pretrained(weights, device_map="cuda:0", dtype=torch.float16)
    prompt = model.create_voice_clone_prompt(ref_audio=a.reference_audio, ref_text=a.reference_text)
    k, n = map(int, a.shard.split("/"))
    rows = [json.loads(l) for l in a.set.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [(i, r) for i, r in enumerate(rows) if i % n == k]
    (a.output / "wav").mkdir(parents=True, exist_ok=True)
    log_path = a.output / "clips.jsonl"
    done = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()] if log_path.exists() else []
    done_ids = {c["id"] for c in done}
    report = {"teacher": f"{os.environ.get('OMNIVOICE_MODEL')}@{os.environ.get('OMNIVOICE_REVISION')}",
              "reference_audio": a.reference_audio, "reference_text": a.reference_text, "language": a.language,
              "steps": a.steps, "guidance": a.guidance, "batch": a.batch, "seed": a.seed, "shard": a.shard,
              "clips": list(done)}
    todo = sorted(((i, r) for i, r in rows if r["id"] not in done_ids), key=lambda x: len(x[1].get("read") or x[1]["text"]))
    started_all, new_seconds = time.perf_counter(), 0.0
    for start in range(0, len(todo), a.batch):
        if shutil.disk_usage(a.output).free < a.min_free_gb * 2**30:
            print(json.dumps({"stopped": "low disk", "free_gb": shutil.disk_usage(a.output).free / 2**30}), flush=True)
            break
        batch = todo[start:start + a.batch]
        texts = [r.get("read") or r["text"] for _, r in batch]
        torch.manual_seed(a.seed + batch[0][0])
        started = time.perf_counter()
        audios = model.generate(text=texts, language=[a.language] * len(texts), voice_clone_prompt=[prompt] * len(texts),
                                num_step=a.steps, guidance_scale=a.guidance)
        seconds = (time.perf_counter() - started) / len(batch)
        with log_path.open("a", encoding="utf-8") as log:
            for (i, row), text, audio in zip(batch, texts, audios):
                audio = np.asarray(audio, dtype=np.float32).reshape(-1)
                sf.write(a.output / "wav" / f"{row['id']}.wav", audio, RATE, subtype=a.subtype)
                clip = {"id": row["id"], "text": row["text"], "read": text, "audio_seconds": len(audio) / RATE,
                        "synthesis_seconds": seconds}
                report["clips"].append(clip)
                new_seconds += clip["audio_seconds"]
                log.write(json.dumps(clip, ensure_ascii=False) + "\n")
    report["rtf"] = (time.perf_counter() - started_all) / max(new_seconds, 1e-9)
    (a.output / "render.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"clips": len(report["clips"]), "audio_seconds": round(sum(c["audio_seconds"] for c in report["clips"]), 1),
                      "rtf": round(report["rtf"], 3)}), flush=True)


if __name__ == "__main__":
    main()
