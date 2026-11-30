#!/usr/bin/env python3
"""Cut every clip's edges at the aligned speech: --lead seconds before the first phone, --tail after the last.

Teachers and recordings start and end with silence, breath or room noise (VoxCPM2: about 0.5 s before
speech). The voice model learns whatever is there, so every sentence would start with it. A cut at the
ALIGNED first and last phone keeps unvoiced onsets (s, f, h), which an energy or VAD trim would clip.
10 ms raised-cosine fades avoid clicks. Guard: an edge stays when the --guard-window just outside the cut
holds a 50 ms frame within --guard-db of the clip's speech level (90th percentile frame): that may be a
late-aligned word, and trimming never removes possible speech. Clips without an alignment are copied as
they are. Features and alignment are then run again on the result, so a bad cut meets the same QC as
any other clip. Engine image (numpy, soundfile):

    python scripts/trim_edges.py --data /state/xx/dataset/raw --alignments <jsonl> [...] [--system adapted] \
        --config /state/xx/configs/data.json --output /state/xx/dataset/trim

--alignments: jsonl rows with `id` and `durations` (frames per token, first and last token the edge
pauses), as tiny_voca.annotate writes them; --system keeps only rows of one aligner system when a file has several.
"""
import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

SPLITS = ("train", "validation", "test")
FADE_SECONDS = 0.010
FRAME = 1200   # 50 ms at 24 kHz, for the guard


def frame_levels(wave):
    frames = wave[:len(wave) // FRAME * FRAME].astype(np.float64).reshape(-1, FRAME)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-9)


def waveform_sha256(wave, rate):
    """Identity of the decoded samples (not the file container): rate, frames, float32 little-endian data."""
    h = hashlib.sha256(f"{rate}:1:{len(wave)}:".encode())
    h.update(np.asarray(wave, dtype="<f4").tobytes())
    return h.hexdigest()


def alignments(paths, system):
    out = {}
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if system and row.get("system") != system:
                continue
            if not row.get("negative_control") and row.get("durations"):
                out[row["id"]] = row["durations"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--alignments", type=Path, nargs="+", required=True)
    p.add_argument("--system", help="keep only alignment rows of this system (ctc-head evaluations: adapted)")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--lead", type=float, default=0.15)
    p.add_argument("--tail", type=float, default=0.20)
    p.add_argument("--guard-db", type=float, default=10.0)
    p.add_argument("--guard-window", type=float, default=0.4)
    a = p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        raise SystemExit(f"{a.output} must be new or empty")
    hop = json.loads(a.config.read_text())["hop"]
    aligned = alignments(a.alignments, a.system)
    meta = json.loads((a.data / "preparation.json").read_text())
    sr = meta["sample_rate"]
    lead, tail, fade = round(a.lead * sr), round(a.tail * sr), round(FADE_SECONDS * sr)
    window = round(a.guard_window * sr) // FRAME
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade, dtype=np.float64))
    (a.output / "audio").mkdir(parents=True, exist_ok=True)
    stats, removed, durations = Counter(), {"lead": [], "tail": []}, Counter()
    for split in SPLITS:
        rows = [json.loads(l) for l in (a.data / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        with (a.output / f"{split}.jsonl").open("w", encoding="utf-8") as manifest:
            for row in rows:
                wave, rate = sf.read(a.data / row["audio"], dtype="float32")
                assert rate == sr and wave.ndim == 1, (row["id"], rate, wave.shape)
                n, d = len(wave), aligned.get(row["id"])
                start, end = 0, n
                if d is not None:
                    first, last_end = d[0] * hop, (sum(d) - d[-1]) * hop
                    start = max(0, first - lead)
                    end = min(n, max(last_end + tail, start + 32 * hop))
                    loud = frame_levels(wave)
                    loud = loud > np.percentile(loud, 90) - a.guard_db
                    if start and loud[max(0, start // FRAME - window):start // FRAME].any():
                        start = 0
                        stats["lead_guarded"] += 1
                    if end < n and loud[-(-end // FRAME):-(-end // FRAME) + window].any():
                        end = n
                        stats["tail_guarded"] += 1
                    stats["aligned"] += 1
                else:
                    stats["unaligned_copied"] += 1
                cut = wave[start:end].astype(np.float64)
                if start > 0:
                    cut[:fade] *= ramp
                if end < n:
                    cut[-fade:] *= ramp[::-1]
                # 16-bit PCM like the teachers' renders (half the size of float); samples outside the fades keep
                # their exact values
                pcm = np.clip(np.round(cut * 32768), -32768, 32767).astype(np.int16)
                cut = pcm.astype(np.float32) / 32768   # what readers get back from the file
                removed["lead"].append(start / sr)
                removed["tail"].append((n - end) / sr)
                path = a.output / row["audio"]
                sf.write(path, pcm, sr, subtype="PCM_16", format="WAV")
                row.update(audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), waveform_sha256=waveform_sha256(cut, sr),
                           duration_seconds=round(len(cut) / sr, 3),
                           edge_trim={"untrimmed_audio_sha256": row.get("audio_sha256"), "start_sample": start,
                                      "end_sample": end, "aligned": d is not None})
                durations[split] += len(cut) / sr
                manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"clips": dict(stats),
               "removed_seconds": {k: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
                                       "total_hours": float(np.sum(v) / 3600)} for k, v in removed.items() if v}}
    meta.update(created_utc=datetime.now(timezone.utc).isoformat(), derived_from={"data": str(a.data),
                "alignment": [str(x) for x in a.alignments]},
                transforms=meta["transforms"] + [f"edge trim at aligned speech: {a.lead} s before the first phone, {a.tail} s "
                                                 f"after the last, 10 ms fades, guard {a.guard_window} s / {a.guard_db} dB"],
                not_performed=[x for x in meta["not_performed"] if x not in ("silence trimming", "audio cropping")],
                duration_seconds={k: round(v, 3) for k, v in durations.items()}, edge_trim=summary)
    (a.output / "preparation.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
