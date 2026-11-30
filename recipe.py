#!/usr/bin/env python3
"""tiny-voca for any language, from synthetic teacher speech: the way the English tiny-voca was made.

    STATE_ROOT=/data/tiny-voca python3 recipe.py <language.json> <stage> [<stage> ...]
    python3 recipe.py <language.json> all                         # every stage in order, skipping finished ones
    python3 recipe.py <language.json> choose <voice> <candidate>  # pick an invented voice after `pick`
    python3 recipe.py <language.json> status

Stages (README.md has the details):
  texts    sentence list from the configured sources, filtered
  profile  the language's sound inventory, built from eSpeak NG (or a custom frontend) on those sentences
  design   voice-design samples for every invented voice
  pick     Whisper read-back, sound scores and pitch for the samples, a ranked shortlist and a listening file
  gate     every voice clones its reference on held-out sentences and must pass the Whisper and sound limits
  render   every sentence in every voice, spread over the GPUs
  filter   Whisper reads every clip back; a rejected clip is rendered once more with another seed
  dataset  one tiny-voca dataset (all voices), split by sentence
  align    features and phone alignment (by default with an edge trim at the aligned speech, then again)
  train    tiny-voca from scratch (the upstream recipe)
  vocoder  optional extra: a neural vocoder fitted to the voice model's output
  eval     tiny-voca's own evaluation, plus Whisper CER/WER, DNSMOS/UTMOS and pulse locking against the teacher
  listen   loudness-matched listening files per voice: teacher, model, optional baseline
  export   ONNX (+ int8), with the profile and the launcher needed to run the PyTorch model

The driver uses only the Python standard library; every step runs in Docker (compose.yaml).
Environment: STATE_ROOT (required), INPUTS_ROOT (optional, read-only, seen as /inputs), GPUS (default: all that
nvidia-smi lists), RUN (default "main": training and later stages), WORKERS (feature processes, default 8),
AUTO_PICK=1 (take the top-ranked design without listening).
A finished stage writes <state>/<lang>/.done/<stage>[-<run>]; delete it to run the stage again.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPOSE = HERE / "compose.yaml"
STAGES = ["texts", "profile", "design", "pick", "gate", "render", "filter", "dataset", "align", "train", "vocoder",
          "eval", "listen", "export"]
RUN_STAGES = {"train", "vocoder", "eval", "listen", "export"}
S = "/opt/recipe/scripts"
TEACHERS = {"voxcpm2": ("teacher", "teacher_voxcpm.py"),              # teacher.kind -> (compose service, script)
            "omnivoice": ("teacher-omnivoice", "teacher_omnivoice.py")}


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(message):
    print(f"{now()} {message}", flush=True)


def detect_gpus():
    """[(index, total memory in GB or None)] from GPUS="0 1" or nvidia-smi; [] without NVIDIA GPUs."""
    if os.environ.get("GPUS"):
        return [(g, None) for g in os.environ["GPUS"].split()]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return [(row.split(",")[0].strip(), int(row.split(",")[1]) / 1024) for row in out.splitlines() if row.strip()]


class Recipe:
    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.lang = self.c["language"]
        root = os.environ.get("STATE_ROOT")
        if not root:
            raise SystemExit("set STATE_ROOT to a folder on a disk with room (about 40 GB per language)")
        self.state = Path(root).resolve()
        self.h, self.v = self.state / self.lang, f"/state/{self.lang}"   # host path, container path
        self.run_name = os.environ.get("RUN", "main")
        self.rh, self.rv = self.h / "runs" / self.run_name, f"{self.v}/runs/{self.run_name}"
        self.gpu_info = detect_gpus()
        self.gpus = [g for g, _ in self.gpu_info]
        self.workers = os.environ.get("WORKERS", "8")
        self.voices = [v["id"] for v in self.c["voices"]]
        self.extras = {"trim_edges": True, "neural_vocoder": False, "texture": False, **self.c.get("extras", {})}
        inputs = Path(os.environ.get("INPUTS_ROOT", self.state / "shared" / "inputs")).resolve()
        for folder in (self.h / ".done", self.h / "logs", self.state / "shared", inputs):
            folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.config_path, self.h / "language.json")   # containers read /state/<lang>/language.json
        self.env = {**os.environ, "STATE_ROOT": str(self.state), "INPUTS_ROOT": str(inputs),
                    "UID": str(os.getuid()), "GID": str(os.getgid())}

    # ---------------------------------------------------------------- plumbing
    def host(self, path):
        """Host path of a container path under /state."""
        return self.state / str(path)[len("/state/"):]

    def start(self, service, command, gpu=None, name="job", env=None):
        """Start `command` in a fresh container of `service`; output is appended to logs/<name>.log."""
        args = ["docker", "compose", "-f", str(COMPOSE), "run", "--rm", "-T",
                "-e", f"CUDA_VISIBLE_DEVICES={'' if gpu is None else gpu}"]
        if service == "engine" and (self.h / "profile.json").exists():
            args += ["-e", f"TV_PROFILE={self.v}/profile.json"]
        for key, value in (env or {}).items():
            args += ["-e", f"{key}={value}"]
        args += [service] + [str(x) for x in command]
        handle = (self.h / "logs" / f"{name}.log").open("a", encoding="utf-8")
        handle.write(f"\n== {now()} {service} gpu={gpu} {' '.join(str(x) for x in command)}\n")
        handle.flush()
        return subprocess.Popen(args, stdout=handle, stderr=subprocess.STDOUT, env=self.env, cwd=HERE), name

    def wait(self, *jobs):
        failed = [name for process, name in jobs if process.wait() != 0]
        if failed:
            raise SystemExit(f"failed: {', '.join(failed)} (see {self.h / 'logs'})")

    def run(self, service, command, gpu=None, name="job", env=None):
        self.wait(self.start(service, command, gpu, name, env))

    def tv(self, command, gpu=None, name="engine", env=None):
        """A tiny-voca module (`-m x ...`) or script, with the language profile registered (scripts/tv.py)."""
        self.run("engine", ["python", f"{S}/tv.py", *command], gpu, name, env)

    def need_disk(self, needed, what, spare=5e9):
        """Stop before a step would fill the state disk, which other programs may share."""
        free = shutil.disk_usage(self.h).free
        if free < needed + spare:
            raise SystemExit(f"{what} needs about {needed / 1e9:.1f} GB and {spare / 1e9:.0f} GB should stay free, but "
                             f"{self.h} has {free / 1e9:.1f} GB free; make room and run it again")

    def need_gpu(self, what):
        if not self.gpus:
            raise SystemExit(f"{what} needs an NVIDIA GPU and nvidia-smi found none (set GPUS to override)")
        return self.gpus

    def marker(self, stage):
        return self.h / ".done" / (f"{stage}-{self.run_name}" if stage in RUN_STAGES else stage)

    def jsonl(self, path):
        return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

    def voice(self, voice_id):
        return next(v for v in self.c["voices"] if v["id"] == voice_id)

    def reference(self, voice_id):
        """Cloning reference: the config's `reference`, else the sample chosen with `choose`."""
        v = self.voice(voice_id)
        if v.get("reference"):
            return v["reference"]
        chosen = self.h / "voices" / f"{voice_id}.json"
        return json.loads(chosen.read_text(encoding="utf-8")) if chosen.exists() else None

    def teacher_args(self, voice_id):
        ref = self.reference(voice_id)
        if ref is None:
            raise SystemExit(f"voice {voice_id} has no reference: run `pick`, then `choose {voice_id} <candidate>`")
        t, common = self.c["teacher"], ["--reference-audio", ref["audio"], "--reference-text", ref["text"]]
        if t.get("kind", "voxcpm2") == "omnivoice":
            return common + ["--language", t.get("language", self.lang), "--steps", t.get("steps", 32),
                             "--guidance", t.get("guidance", 2.0), "--batch", t.get("batch", 8)]
        return common + ["--mode", t.get("mode", "ultimate"), "--cfg", t.get("cfg", 2.0), "--steps", t.get("steps", 25)]

    def teacher_job(self, sentences, output, voice_id, gpu, name, extra=()):
        """Start the configured teacher (teacher.kind) on a jsonl of sentences for one voice."""
        kind = self.c["teacher"].get("kind", "voxcpm2")
        if kind not in TEACHERS:
            raise SystemExit(f"teacher.kind {kind!r}: use one of {sorted(TEACHERS)}")
        service, script = TEACHERS[kind]
        return self.start(service, ["python", f"{S}/{script}", "--set", sentences, "--output", output, *extra,
                                    *self.teacher_args(voice_id)], gpu, name)

    def whisper_args(self):
        w, numbers = self.c["whisper"], self.c.get("frontend", {}).get("numbers")
        return (["--language", w["language"], "--model", w.get("model", "openai/whisper-large-v3"), "--revision", w["revision"]]
                + (["--numbers", json.dumps(numbers)] if numbers else [])
                + (["--symbols", json.dumps(w["symbols"], ensure_ascii=False)] if w.get("symbols") else []))

    def streams(self):
        """(gpu, slot) pairs for the teacher: `streams_per_gpu`, or "auto" = GPU memory // `gb_per_stream`."""
        t, slots = self.c["teacher"], []
        for gpu, memory in self.gpu_info:
            n = t.get("streams_per_gpu", "auto")
            if n == "auto":
                n = max(1, int((memory or t.get("gb_per_stream", 7)) // t.get("gb_per_stream", 7)))
            slots += [(gpu, k) for k in range(int(n))]
        return slots

    def data(self):
        """Container paths of the dataset and features that training uses (trimmed unless that extra is off)."""
        if self.extras["trim_edges"]:
            return f"{self.v}/dataset/trim", f"{self.v}/align/features"
        return f"{self.v}/dataset/raw", f"{self.v}/align/raw-features"

    # ---------------------------------------------------------------- stages
    def texts(self):
        self.run("quality", ["python", f"{S}/texts.py", "--config", f"{self.v}/language.json", "--out", f"{self.v}/texts"],
                 name="texts")
        log(f"texts: {(self.h / 'texts' / 'summary.json').read_text().strip()}")

    def profile(self):
        self.run("engine", ["python", f"{S}/make_profile.py", "--config", f"{self.v}/language.json",
                            "--texts", f"{self.v}/texts/texts.jsonl", "--out", self.v, "--workers", self.workers],
                 name="profile")
        self.tv([f"{S}/frontend_check.py", "--config", f"{self.v}/config.json", "--texts", f"{self.v}/texts/texts.jsonl",
                 "--splits", f"{self.v}/texts/splits.json", "--workers", self.workers], name="profile")
        report = json.loads((self.h / "profile_report.json").read_text())
        log(f"profile: {report['inventory']} phones, {len(report['merged_rare'])} rare ones merged, unknown "
            f"{report['unknown']}; texts {(self.h / 'texts' / 'summary.json').read_text().strip()}")

    def design(self):
        gpus = self.need_gpu("design")
        todo = [v["id"] for v in self.c["voices"] if v["kind"] == "design" and self.reference(v["id"]) is None]
        self.wait(*[self.start("teacher", ["python", f"{S}/voice_design.py", "--config", f"{self.v}/language.json",
                                           "--voice", vid, "--out", f"{self.v}/design/{vid}"], gpus[i % len(gpus)],
                               f"design-{vid}") for i, vid in enumerate(todo)])
        log(f"design: samples for {todo or 'no voices (all have references)'}")

    def pick(self):
        gpus = self.need_gpu("pick")
        todo = [v["id"] for v in self.c["voices"] if v["kind"] == "design" and (self.h / "design" / v["id"]).exists()]
        self.wait(*[self.start("whisper", ["python", f"{S}/whisper_check.py", "--root", f"{self.v}/design/{vid}",
                                           "--out", f"{self.v}/design/{vid}/asr.jsonl", *self.whisper_args()],
                               gpus[i % len(gpus)], f"pick-{vid}") for i, vid in enumerate(todo)])
        for vid in todo:
            self.run("quality", ["python", f"{S}/score_design.py", "--design", f"{self.v}/design/{vid}",
                                 "--shortlist", self.c["design"].get("shortlist", 3),
                                 "--expected-f0", json.dumps(self.voice(vid).get("f0_hz", [60, 400]))], name=f"pick-{vid}")
            ranking = json.loads((self.h / "design" / vid / "ranking.json").read_text())
            log(f"pick {vid}: shortlist {[r['id'] for r in ranking['shortlist']]}; listen to "
                f"{self.h / 'design' / vid / 'shortlist.wav'} (order in shortlist.txt)")
            if os.environ.get("AUTO_PICK") == "1" and self.reference(vid) is None and ranking["shortlist"]:
                self.choose(vid, ranking["shortlist"][0]["id"])
        missing = [vid for vid in todo if self.reference(vid) is None]
        if missing:
            raise SystemExit(f"choose a sample for {missing}: python3 recipe.py {self.config_path} choose <voice> <candidate>")

    def choose(self, voice_id, candidate):
        design = self.h / "design" / voice_id
        row = next((r for r in self.jsonl(design / "candidates.jsonl") if r["id"] == candidate), None)
        if row is None:
            raise SystemExit(f"no candidate {candidate} in {design / 'candidates.jsonl'}")
        (self.h / "voices").mkdir(exist_ok=True)
        shutil.copyfile(design / row["audio"], self.h / "voices" / f"{voice_id}.wav")
        choice = {"audio": f"{self.v}/voices/{voice_id}.wav", "text": row["text"], "candidate": candidate,
                  "description": row["description"], "seed": row["seed"], "chosen_utc": now()}
        (self.h / "voices" / f"{voice_id}.json").write_text(json.dumps(choice, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"choose {voice_id}: {candidate} -> {self.h / 'voices' / (voice_id + '.wav')} (to keep it with your config, "
            "copy the wav next to it and set the voice's `reference`)")

    def gate(self):
        gpus, g = self.need_gpu("gate"), self.c["gate"]
        test = json.loads((self.h / "texts" / "splits.json").read_text())["test"][: g.get("clips", 120)]
        texts = {r["id"]: r for r in self.jsonl(self.h / "texts" / "texts.jsonl")}
        (self.h / "gate").mkdir(exist_ok=True)
        (self.h / "gate" / "sentences.jsonl").write_text(
            "".join(json.dumps(texts[i], ensure_ascii=False) + "\n" for i in test), encoding="utf-8")
        self.wait(*[self.teacher_job(f"{self.v}/gate/sentences.jsonl", f"{self.v}/gate/{vid}", vid, gpus[i % len(gpus)],
                                     f"gate-{vid}") for i, vid in enumerate(self.voices)])
        self.run("whisper", ["python", f"{S}/whisper_score.py", "--out", f"{self.v}/gate/asr.json", *self.whisper_args(),
                             *sum([["--group", f"{vid}={self.v}/gate/{vid}/render.json:wav"] for vid in self.voices], [])],
                 gpus[0], "gate")
        self.run("quality", ["python", f"{S}/quality.py", "--out", f"{self.v}/gate/quality.json",
                             *sum([["--group", f"{vid}={self.v}/gate/{vid}/wav/*.wav"] for vid in self.voices], [])], name="gate")
        asr = json.loads((self.h / "gate" / "asr.json").read_text())["groups"]
        quality = json.loads((self.h / "gate" / "quality.json").read_text())["groups"]
        failed = []
        for vid in self.voices:
            cer, p808 = asr[vid]["cer"], quality[vid]["mean"]["P808"]
            ok = cer <= g["max_cer"] and p808 >= g["min_p808"]
            log(f"gate {vid}: CER {100 * cer:.2f}% (limit {100 * g['max_cer']:.1f}%), P808 {p808:.2f} "
                f"(limit {g['min_p808']:.2f}) -> {'pass' if ok else 'FAIL'}")
            failed += [] if ok else [vid]
        if failed:
            raise SystemExit(f"gate failed for {failed}: choose another sample or reference, then run `gate` again")

    def render(self):
        self.need_gpu("render")
        slots = self.streams()
        for vid in self.voices:
            self.wait(*[self.teacher_job(f"{self.v}/texts/texts.jsonl", f"{self.v}/corpus/{vid}/shard-{n}", vid, gpu,
                                         f"render-{vid}-{n}", ["--shard", f"{n}/{len(slots)}", "--subtype", "PCM_16"])
                        for n, (gpu, _) in enumerate(slots)])
            clips = sum(len(self.jsonl(p)) for p in (self.h / "corpus" / vid).glob("shard-*/clips.jsonl"))
            log(f"render {vid}: {clips} clips")

    def check_corpus(self, vid):
        gpus = self.gpus
        self.wait(*[self.start("whisper", ["python", f"{S}/whisper_check.py", "--root", f"{self.v}/corpus/{vid}",
                                           "--out", f"{self.v}/corpus/{vid}/asr-{k}.jsonl", "--shard", f"{k}/{len(gpus)}",
                                           *self.whisper_args()], gpu, f"filter-{vid}") for k, gpu in enumerate(gpus)])
        best = {}
        for row in (r for f in (self.h / "corpus" / vid).glob("asr-*.jsonl") for r in self.jsonl(f)):
            if row["id"] not in best or row["cer"] < best[row["id"]]["cer"]:
                best[row["id"]] = row
        return best

    def filter(self):
        self.need_gpu("filter")
        max_cer, slots = self.c["whisper"]["max_cer"], self.streams()
        for vid in self.voices:
            best = self.check_corpus(vid)
            retried = self.h / "corpus" / vid / ".retried"
            rejected = [i for i, r in best.items() if r["cer"] > max_cer]
            if rejected and not retried.exists():   # one more try with another seed, as upstream's generator does
                texts = {r["id"]: r for r in self.jsonl(self.h / "texts" / "texts.jsonl")}
                (self.h / "corpus" / vid / "retry.jsonl").write_text(
                    "".join(json.dumps(texts[i], ensure_ascii=False) + "\n" for i in sorted(rejected) if i in texts),
                    encoding="utf-8")
                self.wait(*[self.teacher_job(f"{self.v}/corpus/{vid}/retry.jsonl", f"{self.v}/corpus/{vid}/shard-r{n}", vid,
                                             gpu, f"filter-retry-{vid}-{n}",
                                             ["--shard", f"{n}/{len(slots)}", "--seed", 1001234, "--subtype", "PCM_16"])
                            for n, (gpu, _) in enumerate(slots)])
                best = self.check_corpus(vid)
                retried.touch()
                log(f"filter {vid}: retried {len(rejected)} rejected clips; "
                    f"{sum(1 for i in rejected if best[i]['cer'] <= max_cer)} now pass")
            for limit in sorted({0.0, 0.02, max_cer, 0.10}):
                keep = [r for r in best.values() if r["cer"] <= limit]
                log(f"filter {vid}: CER <= {limit:.2f}: {len(keep)}/{len(best)} sentences, "
                    f"{sum(r['audio_seconds'] for r in keep) / 3600:.2f} h")

    def dataset(self):
        self.run("quality", ["python", f"{S}/make_dataset.py", "--state", self.v, "--config", f"{self.v}/language.json",
                             "--output", f"{self.v}/dataset/raw"], name="dataset")
        log(f"dataset: {(self.h / 'dataset' / 'raw' / 'summary.json').read_text().strip()}")

    def features(self, data, out):
        for split in ("train", "validation", "test"):
            for attempt in range(3):
                process, _ = self.start("engine", ["python", f"{S}/tv.py", "-m", "tiny_voca.prepare", "--inputs",
                                                   f"{data}/{split}.jsonl", "--split", split, "--output", out, "--config",
                                                   f"{self.v}/config.json", "--workers", self.workers]
                                        + (["--resume"] if attempt else []), None, "align")
                if process.wait() == 0:
                    break
                if attempt == 2:
                    raise SystemExit(f"features {split} failed three times (see logs/align.log)")

    def annotate(self, features, out, label):
        # The recogniser's revision is the one the engine image pins (its cache's "main" ref); annotate records it.
        # Optional acceptance limits from the config's `alignment` block (tiny_voca.annotate's own defaults otherwise).
        limits = []
        for key in ("max_weak_phone_fraction", "min_token_probability", "max_phone_frames", "min_vowel_voiced",
                    "min_phones_per_second", "max_phones_per_second"):
            if key in self.c.get("alignment", {}):
                limits += [f"--{key.replace('_', '-')}", self.c["alignment"][key]]
        self.tv(["-m", "tiny_voca.annotate", "--features", features, "--output", out, "--config", f"{self.v}/config.json",
                 "--dataset-revision", f"synthetic-{self.lang}-{label}", "--device", "cuda", *limits],
                self.need_gpu("align")[0], "align")

    def align(self):
        v, a = self.v, self.h / "align"
        a.mkdir(exist_ok=True)
        todo = lambda name: not (a / f".{name}").exists()
        done = lambda name: (a / f".{name}").touch()
        if todo("raw-features"):
            self.features(f"{v}/dataset/raw", f"{v}/align/raw-features"); done("raw-features")
        if todo("calibrate"):   # the recogniser's own symbols for this language's phones, before any annotation
            self.tv([f"{S}/calibrate_aligner.py", "--profile", f"{v}/profile.json", "--data", f"{v}/dataset/raw",
                     "--apply"], self.need_gpu("align")[0], "align")
            done("calibrate")
            calibration = json.loads((self.h / "aligner_calibration.json").read_text(encoding="utf-8"))
            log(f"align: recogniser heard the phones' labels {100 * calibration['label_heard_before']:.0f}% of the "
                f"time, {100 * calibration['label_heard_after']:.0f}% with the calibrated labels; changed "
                f"{calibration['changed']}")
        if not self.extras["trim_edges"]:
            if todo("annotations"):
                self.annotate(f"{v}/align/raw-features", f"{v}/align/annotations", "raw"); done("annotations")
        else:
            if todo("raw-annotations"):
                self.annotate(f"{v}/align/raw-features", f"{v}/align/raw-annotations", "raw"); done("raw-annotations")
            if todo("trim"):
                self.run("engine", ["python", f"{S}/trim_edges.py", "--data", f"{v}/dataset/raw", "--alignments",
                                    *[f"{v}/align/raw-annotations/{s}.jsonl" for s in ("train", "validation", "test")],
                                    "--config", f"{v}/config.json", "--output", f"{v}/dataset/trim"], None, "align")
                done("trim")
            if (a / "raw-features").exists():   # only needed to find the edges; ~0.6 MB per clip
                shutil.rmtree(a / "raw-features")
                log("align: removed the untrimmed features (trimming is done)")
            if todo("features"):
                self.features(f"{v}/dataset/trim", f"{v}/align/features"); done("features")
            if todo("annotations"):
                self.annotate(f"{v}/align/features", f"{v}/align/annotations", "trimmed"); done("annotations")
        counts = {s: len(self.jsonl(a / "annotations" / f"{s}.jsonl")) for s in ("train", "validation", "test")}
        log(f"align: accepted {counts}")

    def train(self):
        t, rv, gpus = self.c.get("train", {}), self.rv, self.need_gpu("train")
        ann, config = f"{self.v}/align/annotations", f"{self.v}/config.json"
        if self.extras["texture"]:   # the texture loss needs the vocos-mel loss in the model config
            config = f"{self.v}/config-texture.json"
            self.run("engine", ["python", "-c", f"import json; c = json.load(open('{self.v}/config.json')); "
                                f"c['vocos_mel_loss'] = 10.0; json.dump(c, open('{config}', 'w'), indent=2)"], None, "train")
        vocoder_job = None
        if self.extras["neural_vocoder"] and len(gpus) > 1 and not (self.rh / "vocoder-base" / "vocoder.pt").exists():
            vocoder_job = self.start("engine", ["python", f"{S}/tv.py", *self.vocoder_base_command()], gpus[1], "vocoder-base")
        steps = t.get("steps", 104000)
        if not (self.rh / "voice" / "inference.pt").exists() or self.last_step(self.rh / "voice") < steps:
            resume = ["--resume", f"{rv}/voice/last.pt"] if (self.rh / "voice" / "last.pt").exists() else []
            program = [f"{S}/train_texture_low.py"] if self.extras["texture"] else ["-m", "tiny_voca.train"]
            self.tv([*program, "--train", f"{ann}/train.jsonl", "--validation", f"{ann}/validation.jsonl", "--config", config,
                     "--output", f"{rv}/voice", "--device", "cuda", "--steps", steps, "--gan-start", t.get("gan_start", 8000),
                     "--gan-ratio", 0.7, "--teacher-final", 0, "--save-every", 1000, "--keep-every", 10000,
                     "--max-seconds", "inf", "--stop-file", f"{rv}/voice/STOP", *t.get("extra_args", []),
                     *(["--texture", 20] if self.extras["texture"] else []), *resume],
                    gpus[0], "train", {"TEXTURE_LOW_HZ": 1000} if self.extras["texture"] else None)
        if vocoder_job:
            self.wait(vocoder_job)
        log(f"train: {self.rh / 'voice' / 'inference.pt'}")

    def last_step(self, run):
        metrics = run / "metrics.jsonl"
        lines = [line for line in metrics.read_text().splitlines() if line.strip()] if metrics.exists() else []
        return json.loads(lines[-1]).get("step", 0) if lines else 0

    def vocoder_base_command(self):
        o, (_, features) = self.c.get("vocoder", {}), self.data()
        return ["-m", "tiny_voca.train_vocoder", "--manifests", f"{features}/train.jsonl", "--validation",
                f"{features}/validation.jsonl", "--output", f"{self.rv}/vocoder-base", "--steps", o.get("base_steps", 100000),
                "--batch", 32, "--learning-rate", 5e-4, "--warmup", 1000, "--gan-start", 2000, "--mel-weight", 15,
                "--teacher", "vocos", "--distill-mode", "spectrum", "--distill-weight", 4, "--prior", "--prior-high-hz", 2500,
                "--prior-high-gain", 0.05, "--prior-gain-range", 0.0, 0.1, "--device", "cuda", "--workers", 6,
                "--save-every", 1000, "--keep-every", 25000] + (["--resume"] if (self.rh / "vocoder-base" / "last.pt").exists() else [])

    def vocoder(self):
        if not self.extras["neural_vocoder"]:
            log("vocoder: the neural_vocoder extra is off; the model keeps tiny-voca's built-in waveform generator")
            return
        o, rv, gpu = self.c.get("vocoder", {}), self.rv, self.need_gpu("vocoder")[0]
        _, features = self.data()
        if not (self.rh / "vocoder-base" / "vocoder.pt").exists():
            self.tv(self.vocoder_base_command(), gpu, "vocoder-base")
        # a pair (slim feature copy + the model's mel) takes about as much as a feature file
        pairs = self.rh / "pairs" / "pairs.jsonl"
        left = len(self.jsonl(self.h / "align" / "annotations" / "train.jsonl"))
        left -= len(self.jsonl(pairs)) if pairs.exists() else 0
        sizes = [e.stat().st_size for e in os.scandir(self.host(features) / "train") if e.name.endswith(".pt")]
        self.need_disk(left * sum(sizes) / max(1, len(sizes)), "vocoder pairs")
        self.tv([f"{S}/make_pairs.py", "--checkpoint", f"{rv}/voice/inference.pt", "--annotations",
                 f"{self.v}/align/annotations/train.jsonl", "--output", f"{rv}/pairs", "--device", "cuda"], gpu, "vocoder")
        target = self.rh / "vocoder" / "steps.json"   # the fit's last step, fixed once so a resume keeps the schedule
        if not target.exists():
            self.run("engine", ["python", "-c", f"import json, os, torch; s = torch.load('{rv}/vocoder-base/last.pt', "
                                f"map_location='cpu', weights_only=False)['step'] + {int(o.get('fit_steps', 20000))}; "
                                f"os.makedirs('{rv}/vocoder', exist_ok=True); "
                                f"json.dump({{'steps': s}}, open('{rv}/vocoder/steps.json', 'w'))"], None, "vocoder")
        resume = (self.rh / "vocoder" / "last.pt").exists()
        self.tv([f"{S}/train_vocoder_smooth.py",
                 *(["--resume"] if resume else ["--init-from", f"{rv}/vocoder-base/last.pt", "--fresh-schedule"]),
                 "--prior", "--prior-high-hz", 2500, "--prior-high-gain", 0.05, "--prior-gain-range", 0.0, 0.1, "--mel-weight", 5,
                 "--manifests", f"{features}/train.jsonl", "--validation", f"{features}/validation.jsonl",
                 "--output", f"{rv}/vocoder", "--steps", json.loads(target.read_text())["steps"], "--learning-rate", 5e-5,
                 "--warmup", 500, "--batch", 32, "--teacher", "vocos", "--distill-mode", "spectrum", "--distill-weight", 4,
                 "--pairs", f"{rv}/pairs/pairs.jsonl", "--pair-fraction", 0.7, "--device", "cuda", "--workers", 6,
                 "--save-every", 1000, "--keep-every", 4000], gpu, "vocoder", {"PAIR_SMOOTH": o.get("pair_smooth", 9)})
        shutil.rmtree(self.rh / "pairs")   # only the fit reads them; make_pairs.py rebuilds them from the voice model
        log(f"vocoder: {self.rh / 'vocoder' / 'vocoder.pt'} (removed the pairs)")

    def vocoder_args(self):
        return ["--vocoder", f"{self.rv}/vocoder/vocoder.pt"] if self.extras["neural_vocoder"] else []

    def eval(self):
        e, rv = self.c.get("eval", {}), self.rv
        dataset, _ = self.data()
        test = self.jsonl(self.host(dataset) / "test.jsonl")
        (self.rh / "eval" / "sets").mkdir(parents=True, exist_ok=True)
        for vid in self.voices:   # held-out sentences the voice kept, with the teacher's audio
            rows = [r for r in test if r["voice_id"] == vid][: e.get("clips", 120)]
            (self.rh / "eval" / "sets" / f"{vid}.jsonl").write_text(
                "".join(json.dumps({**r, "audio": f"{dataset}/{r['audio']}"}, ensure_ascii=False) + "\n" for r in rows),
                encoding="utf-8")
            teacher = self.rh / "eval" / vid / "teacher"
            teacher.mkdir(parents=True, exist_ok=True)
            for r in rows:   # links resolve inside the containers, where /state is mounted
                if not (teacher / f"{r['id']}.wav").is_symlink():
                    (teacher / f"{r['id']}.wav").symlink_to(f"{dataset}/{r['audio']}")
        systems = {"model": (f"{rv}/voice/inference.pt", self.vocoder_args(), None, {vid: vid for vid in self.voices})}
        if e.get("baseline"):
            b = e["baseline"]
            systems["baseline"] = (b["voice"], ["--vocoder", b["vocoder"]] if b.get("vocoder") else [], b.get("profile"),
                                   b.get("voices", {}))
        jobs = []
        for system, (checkpoint, vocoder, profile, mapping) in systems.items():
            env = {"OMP_NUM_THREADS": 3, **({"TV_PROFILE": profile} if profile else {})}
            for vid, model_voice in mapping.items():
                sets = [(f"{rv}/eval/sets/{vid}.jsonl", f"{rv}/eval/{vid}/{system}")]
                if e.get("probes"):
                    sets.append((e["probes"], f"{rv}/eval/{vid}/{system}-probes"))
                jobs += [self.start("engine", ["python", f"{S}/tv.py", f"{S}/render_set.py", "--checkpoint", checkpoint,
                                               *vocoder, "--set", sentences, "--voice", model_voice, "--output", out],
                                    None, f"eval-{system}", env) for sentences, out in sets]
        self.wait(*jobs)
        asr, quality, locking = [], [], []
        for vid in self.voices:
            asr += ["--group", f"{vid} teacher={rv}/eval/sets/{vid}.jsonl"]
            quality += ["--group", f"{vid} teacher={rv}/eval/{vid}/teacher/*.wav"]
            locking += ["--group", f"{vid} teacher={rv}/eval/{vid}/teacher/*.wav"]
            for system, (*_, mapping) in systems.items():
                if vid in mapping:
                    asr += ["--group", f"{vid} {system}={rv}/eval/{vid}/{system}/render.json:wav"]
                    quality += ["--group", f"{vid} {system}={rv}/eval/{vid}/{system}/wav/*.wav"]
                    locking += ["--group", f"{vid} {system}={rv}/eval/{vid}/{system}/wav/*.wav"]
                    if e.get("probes"):
                        quality += ["--group", f"{vid} {system} probes={rv}/eval/{vid}/{system}-probes/wav/*.wav"]
        gpu = self.gpus[0] if self.gpus else None
        # tiny-voca's own evaluation (duration and pause ratios, mel distance to the teacher), without its
        # English-tuned ASR: Whisper scoring for any language is whisper_score.py below
        upstream = self.start("engine", ["python", f"{S}/tv.py", "-m", "tiny_voca.evaluate", "--checkpoint",
                                         f"{rv}/voice/inference.pt", "--annotations", f"{self.v}/align/annotations",
                                         "--output", f"{rv}/eval/tiny-voca", "--tag", self.run_name, "--splits", "validation",
                                         "test", "--per-voice", e.get("per_voice", 50), "--novel", 0, "--no-asr",
                                         "--device", "cuda" if gpu is not None else "cpu"], gpu, "eval-tiny-voca")
        self.wait(upstream,
                  self.start("whisper", ["python", f"{S}/whisper_score.py", "--out", f"{rv}/eval/asr.json",
                                         *self.whisper_args(), *asr], gpu, "eval-asr"),
                  self.start("quality", ["python", f"{S}/quality.py", "--out", f"{rv}/eval/quality.json", *quality],
                             None, "eval-quality"),
                  self.start("quality", ["python", f"{S}/pulse_locking.py", "--out", f"{rv}/eval/locking.json", *locking],
                             None, "eval-locking"))
        a = json.loads((self.rh / "eval" / "asr.json").read_text())["groups"]
        q = json.loads((self.rh / "eval" / "quality.json").read_text())["groups"]
        k = json.loads((self.rh / "eval" / "locking.json").read_text())["groups"]
        lines = ["| system | clips | CER | WER | P808 | SIG | OVRL | UTMOS | locking 1-2 / 2-4 / 4-6 kHz |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for name in a:
            mean = q.get(name, {}).get("mean", {})
            bands = [b["all"] for b in k.get(name, {}).get("bands", {}).values()]
            lines.append(f"| {name} | {a[name]['clips']} | {100 * a[name]['cer']:.2f}% | {100 * a[name]['wer']:.1f}% | "
                         + " | ".join(f"{mean[x]:.2f}" if x in mean else "" for x in ("P808", "SIG", "OVRL", "UTMOS"))
                         + " | " + " / ".join(f"{x:.2f}" for x in bands) + " |")
        report = self.rh / "eval" / "tiny-voca" / "report.json"
        if report.exists():
            summary = json.loads(report.read_text()).get("summary", {})
            lines += ["", "tiny-voca evaluate (generated vs teacher clips):", "",
                      "| split | duration ratio | pause ratio | mel DTW |", "|---|---|---|---|"]
            for split in ("validation", "test"):
                row = summary.get(split, {}).get("all", {})
                lines.append(f"| {split} | " + " | ".join(f"{row[k]:.3f}" if isinstance(row.get(k), (int, float)) else ""
                                                        for k in ("duration_ratio", "pause_ratio", "mel_dtw")) + " |")
        (self.rh / "eval" / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines), flush=True)

    def listen(self):
        rv, e = self.rv, self.c.get("eval", {})
        jobs = []
        for vid in self.voices:
            versions = ["--version", f"teacher={rv}/eval/{vid}/teacher", "--version", f"model={rv}/eval/{vid}/model/wav"]
            if e.get("baseline") and vid in e["baseline"].get("voices", {}):
                versions += ["--version", f"baseline={rv}/eval/{vid}/baseline/wav"]
            jobs.append(self.start("quality", ["python", f"{S}/listen.py", "--set", f"{rv}/eval/sets/{vid}.jsonl",
                                               "--output", f"{rv}/listen/{vid}.wav", *versions], None, "listen"))
        self.wait(*jobs)
        log(f"listen: {sorted(str(p) for p in (self.rh / 'listen').glob('*.wav'))}")

    def export(self):
        rv, out = self.rv, self.rh / "export"
        self.tv(["-m", "tiny_voca.export", "--checkpoint", f"{rv}/voice/inference.pt", *self.vocoder_args(),
                 "--output", f"{rv}/export/model.onnx"], None, "export")
        self.run("engine", ["python", "-c", "from onnxruntime.quantization import QuantType, quantize_dynamic; "
                            f"quantize_dynamic('{rv}/export/model.onnx', '{rv}/export/model-int8.onnx', "
                            "op_types_to_quantize=['MatMul', 'Gemm'], weight_type=QuantType.QInt8)"], None, "export")
        shutil.copyfile(self.h / "profile.json", out / "profile.json")   # tv.py + profile.json run the PyTorch model
        shutil.copyfile(HERE / "scripts" / "tv.py", out / "tv.py")
        shutil.copyfile(self.rh / "voice" / "inference.pt", out / "voice.pt")
        if self.extras["neural_vocoder"]:
            shutil.copyfile(self.rh / "vocoder" / "vocoder.pt", out / "vocoder.pt")
        log(f"export: {sorted((p.name, f'{p.stat().st_size / 1e6:.1f} MB') for p in out.iterdir())}")

    # ---------------------------------------------------------------- entry point
    def stage(self, name):
        marker = self.marker(name)
        if marker.exists():
            log(f"{name}: done before ({marker}); delete the marker to run it again")
            return
        log(f"== {name}" + (f" (run {self.run_name})" if name in RUN_STAGES else ""))
        started = time.time()
        getattr(self, name)()
        marker.write_text(now() + "\n")
        log(f"{name}: finished in {(time.time() - started) / 60:.1f} min")

    def status(self):
        print(f"GPUs: {self.gpu_info or 'none found'}; extras: {self.extras}")
        for name in STAGES:
            marker = self.marker(name)
            print(f"{name:8s} {'done ' + marker.read_text().strip() if marker.exists() else '-'}")
        for vid in self.voices:
            ref = self.reference(vid)
            print(f"voice {vid}: {self.voice(vid)['kind']}, reference {ref['audio'] if ref else 'not chosen yet'}")


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    recipe, action = Recipe(sys.argv[1]), sys.argv[2:]
    if action[0] == "status":
        return recipe.status()
    if action[0] == "choose":
        if len(action) != 3:
            raise SystemExit("usage: recipe.py <language.json> choose <voice> <candidate>")
        return recipe.choose(action[1], action[2])
    stages = STAGES if action == ["all"] else action
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stage(s) {unknown}; stages: {' '.join(STAGES)}")
    for name in stages:
        recipe.stage(name)
    log("all requested stages finished")


if __name__ == "__main__":
    main()
