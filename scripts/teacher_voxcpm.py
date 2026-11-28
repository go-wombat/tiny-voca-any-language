#!/usr/bin/env python3
"""Teacher speech: VoxCPM2 clones ONE reference clip on many sentences, so the voice stays the same.

Teacher image, GPU:
    python scripts/teacher_voxcpm.py --set /state/xx/texts/texts.jsonl --output /state/xx/corpus/XX1/shard-0 \
        --reference-audio /state/xx/voices/XX1.wav --reference-text "..." --shard 0/4 --subtype PCM_16
Modes (VoxCPM2 model card names):
  ultimate  the reference audio and its transcript as the prompt to continue, and the audio as reference
            (in a comparison of the modes it had the lowest Whisper CER and a natural pace);
  clone     the reference audio for the timbre only.
Rows i with i % N == K of --set are rendered (--shard K/N), each with seed --seed + i. Output: 24 kHz
<output>/wav/<id>.wav, <output>/clips.jsonl (one row per finished clip; a restart skips those ids) and, at
the end, <output>/render.json (`clips`, as whisper_score.py reads). Stops cleanly below --min-free-gb.

Another teacher only has to keep this contract: same arguments, same output files, 24 kHz mono.
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from voxcpm import VoxCPM

RATE = 24000


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", type=Path, required=True, help="jsonl rows with id and text")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference-audio", required=True)
    p.add_argument("--reference-text", required=True)
    p.add_argument("--mode", choices=["ultimate", "clone"], default="ultimate")
    p.add_argument("--cfg", type=float, default=2.0)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--subtype", default="FLOAT")
    p.add_argument("--min-free-gb", type=float, default=8.0)
    a = p.parse_args()
    model = VoxCPM(voxcpm_model_path=os.environ["VOXCPM_PATH"], zipenhancer_model_path=None, enable_denoiser=False,
                   optimize=True)
    prompt = {"reference_wav_path": a.reference_audio}
    if a.mode == "ultimate":
        prompt |= {"prompt_wav_path": a.reference_audio, "prompt_text": a.reference_text}
    k, n = map(int, a.shard.split("/"))
    rows = [json.loads(l) for l in a.set.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [(i, r) for i, r in enumerate(rows) if i % n == k]
    (a.output / "wav").mkdir(parents=True, exist_ok=True)
    log_path = a.output / "clips.jsonl"
    done = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()] if log_path.exists() else []
    done_ids = {c["id"] for c in done}
    report = {"teacher": f"{os.environ.get('VOXCPM_MODEL')}@{os.environ.get('VOXCPM_REVISION')}", "mode": a.mode,
              "reference_audio": a.reference_audio, "reference_text": a.reference_text, "cfg": a.cfg, "steps": a.steps,
              "seed": a.seed, "shard": a.shard, "clips": list(done)}
    started_all, new_seconds = time.perf_counter(), 0.0
    for i, row in rows:
        if row["id"] in done_ids:
            continue
        if shutil.disk_usage(a.output).free < a.min_free_gb * 2**30:
            print(json.dumps({"stopped": "low disk", "free_gb": shutil.disk_usage(a.output).free / 2**30}), flush=True)
            break
        text = row.get("read") or row["text"]   # `read`: digits spelled out as the frontend reads them
        torch.manual_seed(a.seed + i)
        started = time.perf_counter()
        wav = model.generate(text=text, cfg_value=a.cfg, inference_timesteps=a.steps, **prompt)
        seconds = time.perf_counter() - started
        audio = librosa.resample(np.asarray(wav, dtype=np.float32).reshape(-1), orig_sr=model.tts_model.sample_rate,
                                 target_sr=RATE)
        sf.write(a.output / "wav" / f"{row['id']}.wav", audio, RATE, subtype=a.subtype)
        clip = {"id": row["id"], "text": row["text"], "read": text, "audio_seconds": len(audio) / RATE,
                "synthesis_seconds": seconds}
        report["clips"].append(clip)
        new_seconds += clip["audio_seconds"]
        with log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(clip, ensure_ascii=False) + "\n")
    report["rtf"] = (time.perf_counter() - started_all) / max(new_seconds, 1e-9)
    (a.output / "render.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"clips": len(report["clips"]), "audio_seconds": round(sum(c["audio_seconds"] for c in report["clips"]), 1),
                      "rtf": round(report["rtf"], 3)}), flush=True)


if __name__ == "__main__":
    main()
