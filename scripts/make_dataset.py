#!/usr/bin/env python3
"""One tiny-voca dataset from the teacher corpus of every voice (the layout tiny_voca.prepare reads).

    python scripts/make_dataset.py --state /state/xx --config /state/xx/language.json --output /state/xx/dataset/raw

Keeps a voice's clip when Whisper read it back with CER <= whisper.max_cer (whisper_check.py rows in
<state>/corpus/<voice>/asr-*.jsonl). A sentence rendered twice (the retry of a rejected clip) keeps its
attempt with the lower CER. Splits come from <state>/texts/splits.json: a sentence held out for
validation or test is held out for every voice, everything else is train. Clip ids are <voice>-<text id>;
the audio is linked, not copied (links resolve inside the containers, where /state is mounted).
Output: train/validation/test.jsonl (id, text, lang, voice_id, audio, split, text_id, provenance),
audio/, preparation.json (what trim_edges.py reads) and summary.json.
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

RATE = 24000


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        raise SystemExit(f"{a.output} must be new or empty")
    c = json.loads(a.config.read_text(encoding="utf-8"))
    max_cer = c["whisper"]["max_cer"]
    texts = {r["id"]: r for r in jsonl(a.state / "texts" / "texts.jsonl")}
    splits = json.loads((a.state / "texts" / "splits.json").read_text())
    split_of = {i: s for s in ("validation", "test") for i in splits[s]}
    (a.output / "audio").mkdir(parents=True)
    rows = {"train": [], "validation": [], "test": []}
    summary = {}
    for voice in c["voices"]:
        vid, corpus = voice["id"], a.state / "corpus" / voice["id"]
        attempts = {}
        for log in sorted(corpus.glob("shard-*/clips.jsonl")):
            for clip in jsonl(log):
                attempts[(str(log.parent), clip["id"])] = (log.parent, clip)
        asr = {(r["dir"], r["id"]): r for f in sorted(corpus.glob("asr-*.jsonl")) for r in jsonl(f)}
        missing = sorted(set(attempts) - set(asr))
        if missing:
            raise SystemExit(f"{vid}: {len(missing)} clips have no Whisper check (run `filter`), e.g. {missing[:3]}")
        best = {}   # sentence id -> (cer, folder, clip) of its best attempt
        for key, (folder, clip) in attempts.items():
            if clip["id"] not in best or asr[key]["cer"] < best[clip["id"]][0]:
                best[clip["id"]] = (asr[key]["cer"], folder, clip)
        clips = {i: (folder, clip) for i, (_, folder, clip) in best.items()}
        kept = sorted(i for i, (c, _, _) in best.items() if c <= max_cer and i in texts)
        seconds = {"train": 0.0, "validation": 0.0, "test": 0.0}
        reference = voice.get("reference") or {}
        for text_id in kept:
            shard, clip = clips[text_id]
            cid = f"{vid}-{text_id}"
            source = shard / "wav" / f"{text_id}.wav"
            (a.output / "audio" / f"{cid}.wav").symlink_to(source)
            split = split_of.get(text_id, "train")
            text = texts[text_id]["text"]   # what the model reads; the teacher read clip["read"] (digits spelled out)
            rows[split].append({
                "id": cid, "text": text, "lang": c["language"], "voice_id": vid, "audio": f"audio/{cid}.wav", "split": split,
                "text_id": text_id, "origin": "synthetic", "teacher_model": c["teacher"].get("kind", "voxcpm2"),
                "reference_audio": reference.get("audio", f"voices/{vid}.wav"), "source_id": texts[text_id]["source"],
                "source_license": texts[text_id]["license"], "audio_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "duration_seconds": clip["audio_seconds"], "whisper_cer": round(best[text_id][0], 4)})
            seconds[split] += clip["audio_seconds"]
        summary[vid] = {"rendered": len(clips), "kept": len(kept),
                        "hours": {s: round(v / 3600, 2) for s, v in seconds.items()}}
    for split, items in rows.items():
        (a.output / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items),
                                                 encoding="utf-8")
    meta = {"complete": True, "created_utc": datetime.now(timezone.utc).isoformat(), "format": "tiny-voca",
            "language": c["language"], "sample_rate": RATE, "voices": [v["id"] for v in c["voices"]],
            "selection": f"Whisper read-back CER <= {max_cer}", "splits": "held-out sentences shared by all voices",
            "transforms": ["teacher output resampled to 24000 Hz"],
            "not_performed": ["alignment", "training", "loudness normalization", "silence trimming", "audio cropping"],
            "accepted": {s: len(r) for s, r in rows.items()}, "voices_summary": summary}
    (a.output / "preparation.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    (a.output / "summary.json").write_text(json.dumps(summary))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
