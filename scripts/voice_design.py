#!/usr/bin/env python3
"""Invent a voice with VoxCPM2 voice design: candidate clips to choose a cloning reference from.

The English tiny-voca voices were made this way (jobs-recipes `design_voice.py`, Qwen3-TTS VoiceDesign):
a description makes a new voice, one clip is chosen, and every training clip then CLONES that clip, so the
voice stays the same across clips (voice design alone re-imagines it on every call). Teacher image, GPU:
    python scripts/voice_design.py --config /state/xx/language.json --voice XX1 --out /state/xx/design/XX1
For every description of the voice (voices[].descriptions) x seed (design.seeds) x sentence
(design.sentences) one clip, peak-normalised to 0.95 like the released English references.
Output: <out>/shard-0/{wav/<id>.wav, clips.jsonl} (the layout whisper_check.py reads) and
<out>/candidates.jsonl (id, text, audio, description, seed).
"""
import argparse
import json
import os
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from voxcpm import VoxCPM

RATE = 24000


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--voice", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    c = json.loads(a.config.read_text(encoding="utf-8"))
    voice = next(v for v in c["voices"] if v["id"] == a.voice)
    design, teacher = c["design"], c["teacher"]
    model = VoxCPM(voxcpm_model_path=os.environ["VOXCPM_PATH"], zipenhancer_model_path=None, enable_denoiser=False,
                   optimize=False)
    shard = a.out / "shard-0"
    (shard / "wav").mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in (a.out / "candidates.jsonl").read_text().splitlines()} \
        if (a.out / "candidates.jsonl").exists() else set()
    for name, description in voice["descriptions"].items():
        for seed in design.get("seeds", [11, 22, 33, 44]):
            for k, text in enumerate(design["sentences"]):
                cid = f"{name}-s{seed}-{k}"
                if cid in done:
                    continue
                torch.manual_seed(seed)
                wav = model.generate(text=f"({description}){text}", cfg_value=teacher.get("cfg", 2.0),
                                     inference_timesteps=teacher.get("steps", 25))
                audio = librosa.resample(np.asarray(wav, dtype=np.float32).reshape(-1),
                                         orig_sr=model.tts_model.sample_rate, target_sr=RATE)
                audio = 0.95 * audio / max(float(np.abs(audio).max()), 1e-5)
                sf.write(shard / "wav" / f"{cid}.wav", audio, RATE, subtype="FLOAT")
                clip = {"id": cid, "text": text, "read": text, "audio_seconds": len(audio) / RATE}
                candidate = {"id": cid, "text": text, "audio": f"shard-0/wav/{cid}.wav", "description": description,
                             "design": name, "seed": seed, "voice": a.voice}
                with (shard / "clips.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(clip, ensure_ascii=False) + "\n")
                with (a.out / "candidates.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(candidate, ensure_ascii=False) + "\n")
                print(json.dumps({"id": cid, "seconds": round(clip["audio_seconds"], 2)}), flush=True)


if __name__ == "__main__":
    main()
