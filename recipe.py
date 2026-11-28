#!/usr/bin/env python3
"""tiny-voca for any language: synthetic teacher speech in invented or cloned voices -> a 4.5M-parameter
tiny-voca model, the way the English original was made. Host-side driver, standard library only; every
step runs in a Docker container (compose.yaml).

    STATE_ROOT=/big/disk/tiny-voca-state python3 recipe.py <language.json> <stage> [<stage> ...]
    python3 recipe.py <language.json> all                      # every stage in order, skipping finished ones
    python3 recipe.py <language.json> choose <voice> <candidate> # pick a designed voice after `pick`
    python3 recipe.py <language.json> status

Stages (README.md has the details):
  texts    sentence list from the configured sources, filtered, checked by the language's frontend
  design   VoxCPM2 voice-design samples for every `design` voice
  pick     Whisper read-back, DNSMOS/UTMOS and pitch for the samples, a ranked shortlist and a listening file
  gate     every voice clones its reference on held-out sentences; must pass the Whisper and sound limits
  render   all sentences in every voice (teacher cloning its reference), spread over the GPUs
  filter   Whisper reads every clip back; clips above the CER limit are dropped later
  dataset  one tiny-voca dataset (all voices), split by sentence: held-out sentences are held out for every voice
  align    features, alignment, edge trim at the aligned speech, features and alignment again, annotations
  init     the English tiny-voca weights mapped to the language (the language kit's init command)
  train    voice model in two stages (base recipe, then vocos-mel + texture losses); a base vocoder in parallel
  vocoder  voice-model pairs, then the vocoder fitted to them (9-frame smoothing)
  eval     held-out sentences and probes: Whisper CER, DNSMOS/UTMOS, pulse locking, against the teacher and a baseline
  listen   loudness-matched listening files per voice: teacher, this model, baseline
  export   ONNX (voice model + vocoder in one graph) and an int8 variant

Environment: STATE_ROOT (required; outputs, shared caches), INPUTS_ROOT (optional, read-only files the config
refers to as /inputs/...), GPUS (default "0 1"), RUN (default "main"; training and later stages), WORKERS
(feature extraction processes, default 8), AUTO_PICK=1 (take the top-ranked design without asking).
A stage that finished writes <state>/<lang>/.done/<stage>[-<run>]; delete that file to run it again.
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
STAGES = ["texts", "design", "pick", "gate", "render", "filter", "dataset", "align", "init", "train", "vocoder",
          "eval", "listen", "export"]
RUN_STAGES = {"train", "vocoder", "eval", "listen", "export"}   # these live under runs/<RUN>/
S = "/opt/recipe/scripts"                                        # the repository's scripts, in every container


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(message):
    print(f"{now()} {message}", flush=True)


class Recipe:
    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.c = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.lang = self.c["language"]
        root = os.environ.get("STATE_ROOT")
        if not root:
            raise SystemExit("set STATE_ROOT to a folder on a disk with room (tens of GB per language)")
        self.state = Path(root).resolve()
        self.h = self.state / self.lang                 # host path
        self.v = f"/state/{self.lang}"                  # the same folder inside the containers
        self.run_name = os.environ.get("RUN", "main")
        self.rh, self.rv = self.h / "runs" / self.run_name, f"{self.v}/runs/{self.run_name}"
        self.gpus = os.environ.get("GPUS", "0 1").split()
        self.workers = os.environ.get("WORKERS", "8")
        self.voices = [v["id"] for v in self.c["voices"]]
        for folder in (self.h / ".done", self.h / "logs", self.state / "shared"):
            folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.config_path, self.h / "language.json")   # containers read /state/<lang>/language.json
        self.env = {**os.environ, "STATE_ROOT": str(self.state), "KIT_IMAGE": self.c["kit"]["image"],
                    "KIT_WORKDIR": self.c["kit"].get("workdir", "/opt/kit"),
                    "INPUTS_ROOT": os.environ.get("INPUTS_ROOT", str(self.state / "shared" / "inputs")),
                    "UID": str(os.getuid()), "GID": str(os.getgid())}
        Path(self.env["INPUTS_ROOT"]).mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- plumbing
    def start(self, service, command, gpu=None, name="job", env=None):
        """Start `command` (a list) in a fresh container of `service`; output goes to logs/<name>.log."""
        args = ["docker", "compose", "-f", str(COMPOSE), "run", "--rm", "-T"]
        args += ["-e", f"CUDA_VISIBLE_DEVICES={'' if gpu is None else gpu}"]
        for key, value in (env or {}).items():
            args += ["-e", f"{key}={value}"]
        args += [service] + [str(x) for x in command]
        path = self.h / "logs" / f"{name}.log"
        handle = path.open("a", encoding="utf-8")
        handle.write(f"\n== {now()} {' '.join(args[6:])}\n")
        handle.flush()
        return subprocess.Popen(args, stdout=handle, stderr=subprocess.STDOUT, env=self.env, cwd=HERE), name

    def wait(self, *jobs):
        failed = []
        for process, name in jobs:
            if process.wait() != 0:
                failed.append(name)
        if failed:
            raise SystemExit(f"failed: {', '.join(failed)} (see {self.h / 'logs'})")

    def run(self, service, command, gpu=None, name="job", env=None):
        self.wait(self.start(service, command, gpu, name, env))

    def kit(self, command, gpu=None, name="kit", env=None):
        self.run("kit", command, gpu, name, env)

    def py(self, service, code, name):
        """A short inline Python step (configs, checksums) in a container."""
        self.run(service, ["python", "-c", code], None, name)

    def marker(self, stage):
        return self.h / ".done" / (f"{stage}-{self.run_name}" if stage in RUN_STAGES else stage)

    def host(self, path):
        """Host path of a container path under /state or /inputs."""
        path = str(path)
        for prefix, root in (("/state/", self.state), ("/inputs/", Path(self.env["INPUTS_ROOT"]))):
            if path.startswith(prefix):
                return root / path[len(prefix):]
        raise ValueError(f"{path} is not under /state or /inputs")

    def jsonl(self, path):
        return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

    def voice(self, voice_id):
        return next(v for v in self.c["voices"] if v["id"] == voice_id)

    def reference(self, voice_id):
        """The voice's cloning reference: the config's `reference` (clone voices, or a design voice whose
        choice was written into the config), else the one chosen with `choose`."""
        v = self.voice(voice_id)
        if v.get("reference"):
            return v["reference"]
        chosen = self.h / "voices" / f"{voice_id}.json"
        if chosen.exists():
            return json.loads(chosen.read_text(encoding="utf-8"))
        return None

    def teacher_args(self, voice_id):
        ref = self.reference(voice_id)
        if ref is None:
            raise SystemExit(f"voice {voice_id} has no reference yet: run `pick`, then `choose {voice_id} <candidate>`")
        t = self.c["teacher"]
        return ["--reference-audio", ref["audio"], "--reference-text", ref["text"], "--mode", t.get("mode", "ultimate"),
                "--cfg", t.get("cfg", 2.0), "--steps", t.get("steps", 25)]

    # ---------------------------------------------------------------- stages
    def texts(self):
        self.run("quality", ["python", f"{S}/texts.py", "--config", f"{self.v}/language.json", "--out", f"{self.v}/texts"],
                 name="texts")
        k = self.c["kit"]
        self.kit(["python", f"{S}/frontend_check.py", "--config", k["config"], "--texts", f"{self.v}/texts/texts.jsonl",
                  "--splits", f"{self.v}/texts/splits.json"], name="texts")
        log(f"texts: {(self.h / 'texts' / 'summary.json').read_text().strip()}")

    def design(self):
        todo = [v["id"] for v in self.c["voices"] if v["kind"] == "design" and self.reference(v["id"]) is None]
        jobs = [self.start("teacher", ["python", f"{S}/voice_design.py", "--config", f"{self.v}/language.json",
                                       "--voice", vid, "--out", f"{self.v}/design/{vid}"], self.gpus[i % len(self.gpus)],
                           f"design-{vid}") for i, vid in enumerate(todo)]
        self.wait(*jobs)
        log(f"design: samples for {todo or 'no voices (all have references)'}")

    def pick(self):
        todo = [v["id"] for v in self.c["voices"] if v["kind"] == "design" and (self.h / "design" / v["id"]).exists()]
        w = self.c["whisper"]
        self.wait(*[self.start("whisper", ["python", f"{S}/whisper_check.py", "--root", f"{self.v}/design/{vid}",
                                           "--out", f"{self.v}/design/{vid}/asr.jsonl", "--language", w["language"],
                                           "--model", w["model"], "--revision", w["revision"]],
                               self.gpus[i % len(self.gpus)], f"pick-{vid}") for i, vid in enumerate(todo)])
        for vid in todo:
            self.run("quality", ["python", f"{S}/score_design.py", "--design", f"{self.v}/design/{vid}",
                                 "--shortlist", self.c["design"].get("shortlist", 3),
                                 "--expected-f0", json.dumps(self.voice(vid).get("f0_hz", [60, 400]))], name=f"pick-{vid}")
            ranking = json.loads((self.h / "design" / vid / "ranking.json").read_text())
            log(f"pick {vid}: top {[r['id'] for r in ranking['shortlist']]}; listen to "
                f"{self.h / 'design' / vid / 'shortlist.wav'} (order in shortlist.txt)")
            if os.environ.get("AUTO_PICK") == "1" and self.reference(vid) is None:
                self.choose(vid, ranking["shortlist"][0]["id"])
        missing = [vid for vid in todo if self.reference(vid) is None]
        if missing:
            raise SystemExit(f"choose a sample for {missing}: python3 recipe.py {self.config_path} choose <voice> <candidate>")

    def choose(self, voice_id, candidate):
        design = self.h / "design" / voice_id
        row = next((r for r in self.jsonl(design / "candidates.jsonl") if r["id"] == candidate), None)
        if row is None:
            raise SystemExit(f"no candidate {candidate} in {design / 'candidates.jsonl'}")
        target = self.h / "voices"
        target.mkdir(exist_ok=True)
        shutil.copyfile(design / row["audio"], target / f"{voice_id}.wav")
        choice = {"audio": f"{self.v}/voices/{voice_id}.wav", "text": row["text"], "candidate": candidate,
                  "description": row["description"], "seed": row["seed"], "chosen_utc": now()}
        (target / f"{voice_id}.json").write_text(json.dumps(choice, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"choose {voice_id}: {candidate} -> {target / (voice_id + '.wav')} "
            "(copy it next to your language.json and set the voice's `reference` to keep it with the config)")

    def gate(self):
        g, w = self.c["gate"], self.c["whisper"]
        test = json.loads((self.h / "texts" / "splits.json").read_text())["test"][: g.get("clips", 120)]
        texts = {r["id"]: r for r in self.jsonl(self.h / "texts" / "texts.jsonl")}
        sentences = self.h / "gate" / "sentences.jsonl"
        sentences.parent.mkdir(parents=True, exist_ok=True)
        sentences.write_text("".join(json.dumps(texts[i], ensure_ascii=False) + "\n" for i in test), encoding="utf-8")
        jobs = [self.start("teacher", ["python", f"{S}/teacher_voxcpm.py", "--set", f"{self.v}/gate/sentences.jsonl",
                                       "--output", f"{self.v}/gate/{vid}", *self.teacher_args(vid)],
                           self.gpus[i % len(self.gpus)], f"gate-{vid}") for i, vid in enumerate(self.voices)]
        self.wait(*jobs)
        self.run("whisper", ["python", f"{S}/whisper_score.py", "--out", f"{self.v}/gate/asr.json", "--language", w["language"],
                             "--model", w["model"], "--revision", w["revision"],
                             *sum([["--group", f"{vid}={self.v}/gate/{vid}/render.json:wav"] for vid in self.voices], [])],
                 self.gpus[0], "gate")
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
        t = self.c["teacher"]
        streams = [(gpu, k) for k in range(int(t.get("streams_per_gpu", 2))) for gpu in self.gpus]
        for vid in self.voices:
            jobs = [self.start("teacher", ["python", f"{S}/teacher_voxcpm.py", "--set", f"{self.v}/texts/texts.jsonl",
                                           "--output", f"{self.v}/corpus/{vid}/shard-{n}", "--shard", f"{n}/{len(streams)}",
                                           "--subtype", "PCM_16", *self.teacher_args(vid)], gpu, f"render-{vid}-{n}")
                    for n, (gpu, _) in enumerate(streams)]
            self.wait(*jobs)
            clips = sum(len(self.jsonl(p)) for p in (self.h / "corpus" / vid).glob("shard-*/clips.jsonl"))
            log(f"render {vid}: {clips} clips")

    def filter(self):
        w = self.c["whisper"]
        for vid in self.voices:
            self.wait(*[self.start("whisper", ["python", f"{S}/whisper_check.py", "--root", f"{self.v}/corpus/{vid}",
                                               "--out", f"{self.v}/corpus/{vid}/asr-{k}.jsonl", "--shard", f"{k}/{len(self.gpus)}",
                                               "--language", w["language"], "--model", w["model"], "--revision", w["revision"]],
                                   gpu, f"filter-{vid}") for k, gpu in enumerate(self.gpus)])
            rows = [r for f in (self.h / "corpus" / vid).glob("asr-*.jsonl") for r in self.jsonl(f)]
            for limit in (0.0, 0.02, w["max_cer"], 0.10):
                keep = [r for r in rows if r["cer"] <= limit]
                log(f"filter {vid}: CER <= {limit:.2f}: {len(keep)}/{len(rows)} clips, "
                    f"{sum(r['audio_seconds'] for r in keep) / 3600:.2f} h")

    def dataset(self):
        self.run("quality", ["python", f"{S}/make_dataset.py", "--state", self.v, "--config", f"{self.v}/language.json",
                             "--output", f"{self.v}/dataset/raw"], name="dataset")
        log(f"dataset: {(self.h / 'dataset' / 'raw' / 'summary.json').read_text().strip()}")

    def data_config(self):
        """The kit's model config with this language's voices (features and alignment do not depend on them)."""
        out = f"{self.v}/configs/data.json"
        if not (self.h / "configs" / "data.json").exists():
            (self.h / "configs").mkdir(exist_ok=True)
            self.py("kit", f"import json; c = json.load(open({self.c['kit']['config']!r})); c['speakers'] = {self.voices!r}; "
                           f"json.dump(c, open({out!r}, 'w'), indent=2)", "config")
        return out

    def features(self, data, out):
        for split in ("train", "validation", "test"):
            for attempt in range(3):
                command = ["python", f"{S}/run_nocache.py", "-m", "tiny_voca.prepare", "--inputs", f"{data}/{split}.jsonl",
                           "--split", split, "--output", out, "--config", self.data_config(), "--workers", self.workers]
                process, name = self.start("kit", command + (["--resume"] if attempt else []), None, "align")
                if process.wait() == 0:
                    break
                if attempt == 2:
                    raise SystemExit(f"features {split} failed three times (see logs/align.log)")

    def align(self):
        a, cfg, v = self.c["kit"]["aligner"], self.data_config(), self.v
        done = lambda name: (self.h / "align" / f".{name}").exists()
        mark = lambda name: (self.h / "align" / f".{name}").touch()
        (self.h / "align").mkdir(exist_ok=True)
        gpu = self.gpus[0]
        if not done("raw-features"):
            self.features(f"{v}/dataset/raw", f"{v}/align/raw-features"); mark("raw-features")
        if a["kind"] == "ctc-head":
            tool, env = a["tool"], {"TINY_VOCA_ALIGN_DEVICE": "cuda"}
            head = a.get("head")
            if not done("raw-cache"):
                self.kit(["python", tool, "cache", "--manifest", *[f"{v}/dataset/raw/{s}.jsonl" for s in ("train", "validation", "test")],
                          "--config", cfg, "--output", f"{v}/align/raw-cache"], gpu, "align", env); mark("raw-cache")
            if head is None:
                head = f"{v}/align/head/best.pt"
                if not done("head"):
                    self.kit(["python", tool, "fit", "--cache", f"{v}/align/raw-cache", "--config", cfg, "--output", f"{v}/align/head",
                              *a.get("fit_args", ["--epochs", 40, "--batch-size", 8, "--learning-rate", 0.001,
                                                  "--weight-decay", 0.01, "--seed", 20261124])], gpu, "align", env); mark("head")
            timing = a.get("timing") or f"{v}/align/head-timing.json"
            if not a.get("timing") and not done("calibrate"):
                self.kit(["python", tool, "calibrate", "--cache", f"{v}/align/raw-cache", "--checkpoint", head,
                          "--features", f"{v}/align/raw-features", "--config", cfg, "--output", timing], gpu, "align", env)
                mark("calibrate")
            onset = json.loads(self.host(timing).read_text()).get("suggested_onset_offset_seconds")
            if not isinstance(onset, (int, float)) or onset != onset:
                raise SystemExit(f"no finite onset calibration in {timing}")
            evaluate = lambda cache, feats, out, extra: self.kit(
                ["python", tool, "evaluate", "--cache", cache, "--checkpoint", head, "--features", feats, "--config", cfg,
                 "--splits", "train", "validation", "test", "--onset-offset", onset, "--unexplained-voiced-frames", 8,
                 "--output", out, *extra], gpu, "align", env)
            if not done("raw-eval"):
                evaluate(f"{v}/align/raw-cache", f"{v}/align/raw-features", f"{v}/align/raw-eval", ["--systems", "adapted"])
                mark("raw-eval")
            alignments = ["--alignments", f"{v}/align/raw-eval/clips.jsonl", "--system", "adapted"]
        else:   # tiny_voca.annotate: upstream's wav2vec2 eSpeak forced alignment
            revision = f"synthetic-{self.lang}"
            if not done("aligner-download"):   # tiny_voca.annotate loads its aligner from the local cache only
                self.py("kit", "from huggingface_hub import snapshot_download as d; "
                               f"d({a.get('model', 'facebook/wav2vec2-lv-60-espeak-cv-ft')!r}, revision={a.get('revision')!r})",
                        "align"); mark("aligner-download")
            if not done("raw-annotations"):
                self.kit(["python", "-m", "tiny_voca.annotate", "--features", f"{v}/align/raw-features", "--output",
                          f"{v}/align/raw-annotations", "--dataset-revision", revision, "--config", cfg, "--device", "cuda"],
                         gpu, "align"); mark("raw-annotations")
            alignments = ["--alignments", *[f"{v}/align/raw-annotations/{s}.jsonl" for s in ("train", "validation", "test")]]
        if not done("trim"):
            self.kit(["python", f"{S}/trim_edges.py", "--data", f"{v}/dataset/raw", *alignments, "--config", cfg,
                      "--output", f"{v}/dataset/trim"], None, "align"); mark("trim")
        if not done("features"):
            self.features(f"{v}/dataset/trim", f"{v}/align/features"); mark("features")
        if a["kind"] == "ctc-head":
            if not done("cache"):
                self.kit(["python", tool, "cache", "--manifest", *[f"{v}/dataset/trim/{s}.jsonl" for s in ("train", "validation", "test")],
                          "--config", cfg, "--output", f"{v}/align/cache"], gpu, "align", env); mark("cache")
            if not done("eval"):
                evaluate(f"{v}/align/cache", f"{v}/align/features", f"{v}/align/eval", ["--negative-controls", 10]); mark("eval")
            if not done("annotations"):
                self.kit(["python", tool, "export-annotations", "--evaluation", f"{v}/align/eval", "--features",
                          f"{v}/align/features", "--config", cfg, "--output", f"{v}/align/annotations"], None, "align")
                mark("annotations")
        elif not done("annotations"):
            self.kit(["python", "-m", "tiny_voca.annotate", "--features", f"{v}/align/features", "--output",
                      f"{v}/align/annotations", "--dataset-revision", f"synthetic-{self.lang}-trimmed", "--config", cfg,
                      "--device", "cuda"], gpu, "align"); mark("annotations")
        counts = {s: len(self.jsonl(self.h / "align" / "annotations" / f"{s}.jsonl")) for s in ("train", "validation", "test")}
        log(f"align: accepted {counts}")

    def init(self):
        i = self.c["kit"]["init"]
        e = i["english"]
        english = f"/state/shared/english/{e['revision']}/{e['file']}"
        self.py("kit", "import hashlib, os; from huggingface_hub import hf_hub_download as d; "
                       f"p = d({e['repo']!r}, {e['file']!r}, revision={e['revision']!r}, "
                       f"local_dir=os.path.dirname({english!r})); "
                       f"h = hashlib.sha256(open(p, 'rb').read()).hexdigest(); "
                       f"assert h == {e['sha256']!r}, ('English weights checksum differs', h)", "init")
        (self.h / "models").mkdir(exist_ok=True)
        command = i["command"].format(source=english, sha256=e["sha256"], config=self.c["kit"]["config"],
                                      voice=i.get("voice", "M2"), output=f"{self.v}/models/init.pt",
                                      report=f"{self.v}/models/init-report.json")
        self.kit(["bash", "-c", command], None, "init")
        self.py("kit", f"import torch; c = torch.load({self.v + '/models/init.pt'!r}, map_location='cpu', weights_only=True)"
                       f"['config']; open({self.v + '/models/init-voice.txt'!r}, 'w').write(c['speakers'][0])", "init")
        log(f"init: {self.h / 'models' / 'init.pt'} (voice {self.init_voice()})")

    def train_configs(self):
        t, data = self.c["train"], self.data_config()
        stage2 = f"{self.v}/configs/stage2.json"
        if not (self.h / "configs" / "stage2.json").exists():
            self.py("kit", f"import json; c = json.load(open({data!r})); c['vocos_mel_loss'] = {float(t.get('vocos_mel_loss', 10.0))}; "
                           f"json.dump(c, open({stage2!r}, 'w'), indent=2)", "config")
        return data, stage2

    def train(self):
        t, v, rv = self.c["train"], self.v, self.rv
        data, stage2 = self.train_configs()
        ann = f"{v}/align/annotations"
        common = ["--train", f"{ann}/train.jsonl", "--validation", f"{ann}/validation.jsonl", "--device", "cuda",
                  "--batch-frames", t.get("batch_frames", 9000), "--max-batch", t.get("max_batch", 32),
                  "--gan-start", t.get("gan_start", 8000), "--gan-ratio", 0.7, "--teacher-final", 0, "--save-every", 1000,
                  "--keep-every", 10000, "--log-every", 50, "--max-seconds", "inf"]
        vocoder_job = None
        if not self.c["vocoder"].get("init") and len(self.gpus) > 1:
            vocoder_job = self.start("kit", self.vocoder_base_command(), self.gpus[1], "vocoder-base")
        base, final = self.rh / "voice-base", self.rh / "voice"
        if not (base / "inference.pt").exists() or self.last_step(base) < t["stage1_steps"]:
            start = (["--resume", f"{rv}/voice-base/last.pt"] if (base / "last.pt").exists() else
                     ["--adapt-from", f"{v}/models/init.pt", "--adapt-mode", "full", "--init-voice", self.init_voice()])
            self.kit(["python", "-m", "tiny_voca.train", *common, "--config", data, "--output", f"{rv}/voice-base",
                      "--steps", t["stage1_steps"], "--stop-file", f"{rv}/voice-base/STOP", *start], self.gpus[0], "train")
        if not (final / "inference.pt").exists() or self.last_step(final) < t["total_steps"]:
            start = (["--resume", f"{rv}/voice/last.pt"] if (final / "last.pt").exists() else
                     ["--init-from", f"{rv}/voice-base/last.pt"])
            self.kit(["python", f"{S}/train_texture_low.py", *common, "--config", stage2, "--output", f"{rv}/voice",
                      "--steps", t["total_steps"], "--texture", t.get("texture", 20), "--stop-file", f"{rv}/voice/STOP",
                      *start], self.gpus[0], "train", {"TEXTURE_LOW_HZ": t.get("texture_low_hz", 1000)})
        if vocoder_job:
            self.wait(vocoder_job)
        log(f"train: {final / 'inference.pt'}")

    def init_voice(self):
        """The voice of the English-initialised checkpoint; every voice of this language starts from it."""
        return (self.h / "models" / "init-voice.txt").read_text().strip()

    def last_step(self, run):
        metrics = run / "metrics.jsonl"
        if not metrics.exists():
            return 0
        lines = [l for l in metrics.read_text().splitlines() if l.strip()]
        return json.loads(lines[-1]).get("step", 0) if lines else 0

    def vocoder_base_command(self):
        o = self.c["vocoder"]
        resume = (self.rh / "vocoder-base" / "last.pt").exists()
        return ["python", "-m", "tiny_voca.train_vocoder", "--manifests", f"{self.v}/align/features/train.jsonl",
                "--validation", f"{self.v}/align/features/validation.jsonl", "--output", f"{self.rv}/vocoder-base",
                "--steps", o.get("base_steps", 100000), "--batch", 32, "--learning-rate", 5e-4, "--warmup", 1000,
                "--gan-start", 2000, "--mel-weight", 15, "--teacher", "vocos", "--distill-mode", "spectrum",
                "--distill-weight", 4, "--prior", "--prior-high-hz", 2500, "--prior-high-gain", 0.05,
                "--prior-gain-range", 0.0, 0.1, "--device", "cuda", "--workers", 6, "--save-every", 1000,
                "--keep-every", 25000] + (["--resume"] if resume else [])

    def vocoder(self):
        o, v, rv = self.c["vocoder"], self.v, self.rv
        init = o.get("init") or f"{rv}/vocoder-base/last.pt"
        if not o.get("init") and not (self.rh / "vocoder-base" / "vocoder.pt").exists():
            self.kit(self.vocoder_base_command(), self.gpus[0], "vocoder-base")
        self.kit(["python", f"{S}/make_pairs.py", "--checkpoint", f"{rv}/voice/inference.pt", "--annotations",
                  f"{v}/align/annotations/train.jsonl", "--output", f"{rv}/pairs", "--device", "cuda"], self.gpus[0], "vocoder")
        resume = (self.rh / "vocoder" / "last.pt").exists()
        if not (self.rh / "vocoder" / "steps.json").exists():   # the fit's last step, fixed once so a resume keeps the schedule
            self.py("kit", f"import json, os, torch; s = torch.load({init!r}, map_location='cpu', weights_only=False)['step'] "
                           f"+ {int(o.get('fit_steps', 20000))}; os.makedirs({rv + '/vocoder'!r}, exist_ok=True); "
                           f"json.dump({{'steps': s}}, open({rv + '/vocoder/steps.json'!r}, 'w'))", "vocoder")
        steps = json.loads((self.rh / "vocoder" / "steps.json").read_text())["steps"]
        command = ["python", f"{S}/train_vocoder_smooth.py", *(["--resume"] if resume else ["--init-from", init, "--fresh-schedule"]),
                   "--prior", "--prior-high-hz", 2500, "--prior-high-gain", 0.05, "--prior-gain-range", 0.0, 0.1,
                   "--mel-weight", 5, "--manifests", f"{v}/align/features/train.jsonl", "--validation",
                   f"{v}/align/features/validation.jsonl", "--output", f"{rv}/vocoder", "--steps", steps,
                   "--learning-rate", 5e-5, "--warmup", 500, "--batch", 32, "--teacher", "vocos", "--distill-mode", "spectrum",
                   "--distill-weight", 4, "--pairs", f"{rv}/pairs/pairs.jsonl", "--pair-fraction", 0.7, "--device", "cuda",
                   "--workers", 6, "--save-every", 1000, "--keep-every", 4000]
        self.kit(command, self.gpus[0], "vocoder", {"PAIR_SMOOTH": o.get("pair_smooth", 9)})
        log(f"vocoder: {self.rh / 'vocoder' / 'vocoder.pt'}")

    def eval_sets(self):
        """Per voice: the first eval.clips held-out test sentences that the voice kept, with the teacher's audio."""
        e = self.c["eval"]
        test = self.jsonl(self.h / "dataset" / "trim" / "test.jsonl")
        out = self.rh / "eval" / "sets"
        out.mkdir(parents=True, exist_ok=True)
        for vid in self.voices:
            rows = [r for r in test if r["voice_id"] == vid][: e.get("clips", 120)]
            (out / f"{vid}.jsonl").write_text("".join(json.dumps({**r, "audio": f"{self.v}/dataset/trim/{r['audio']}"},
                                                                 ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            teacher = self.rh / "eval" / vid / "teacher"
            teacher.mkdir(parents=True, exist_ok=True)
            for r in rows:   # links resolve inside the containers, where /state is mounted
                link = teacher / f"{r['id']}.wav"
                if not link.is_symlink():
                    link.symlink_to(f"{self.v}/dataset/trim/{r['audio']}")

    def eval(self):
        e, w, rv = self.c["eval"], self.c["whisper"], self.rv
        self.eval_sets()
        systems = {"model": (f"{rv}/voice/inference.pt", f"{rv}/vocoder/vocoder.pt", {vid: vid for vid in self.voices})}
        if e.get("baseline"):
            b = e["baseline"]
            systems["baseline"] = (b["voice"], b["vocoder"], b.get("voices", {}))
        jobs = []
        for system, (voice_model, vocoder, mapping) in systems.items():
            for vid, model_voice in mapping.items():
                jobs.append(self.start("kit", ["python", f"{S}/render_set.py", "--checkpoint", voice_model, "--vocoder", vocoder,
                                               "--set", f"{rv}/eval/sets/{vid}.jsonl", "--voice", model_voice,
                                               "--output", f"{rv}/eval/{vid}/{system}"], None, f"eval-render-{system}-{vid}",
                                       {"OMP_NUM_THREADS": 3}))
                if e.get("probes"):
                    jobs.append(self.start("kit", ["python", f"{S}/render_set.py", "--checkpoint", voice_model, "--vocoder",
                                                   vocoder, "--set", e["probes"], "--voice", model_voice, "--output",
                                                   f"{rv}/eval/{vid}/{system}-probes"], None, f"eval-render-{system}-{vid}",
                                           {"OMP_NUM_THREADS": 3}))
        self.wait(*jobs)
        asr_groups, quality_groups, locking_groups = [], [], []
        for vid in self.voices:
            asr_groups += ["--group", f"{vid} teacher={rv}/eval/sets/{vid}.jsonl"]
            quality_groups += ["--group", f"{vid} teacher={rv}/eval/{vid}/teacher/*.wav"]
            locking_groups += ["--group", f"{vid} teacher={rv}/eval/{vid}/teacher/*.wav"]
            for system, (_, _, mapping) in systems.items():
                if vid in mapping:
                    asr_groups += ["--group", f"{vid} {system}={rv}/eval/{vid}/{system}/render.json:vocoded"]
                    quality_groups += ["--group", f"{vid} {system}={rv}/eval/{vid}/{system}/vocoded/*.wav"]
                    locking_groups += ["--group", f"{vid} {system}={rv}/eval/{vid}/{system}/vocoded/*.wav"]
                    if e.get("probes"):
                        quality_groups += ["--group", f"{vid} {system} probes={rv}/eval/{vid}/{system}-probes/vocoded/*.wav"]
        self.wait(self.start("whisper", ["python", f"{S}/whisper_score.py", "--out", f"{rv}/eval/asr.json", "--language",
                                         w["language"], "--model", w["model"], "--revision", w["revision"], *asr_groups],
                             self.gpus[0], "eval-asr"),
                  self.start("quality", ["python", f"{S}/quality.py", "--out", f"{rv}/eval/quality.json", *quality_groups],
                             None, "eval-quality"),
                  self.start("quality", ["python", f"{S}/pulse_locking.py", "--out", f"{rv}/eval/locking.json", *locking_groups],
                             None, "eval-locking"))
        asr = json.loads((self.rh / "eval" / "asr.json").read_text())["groups"]
        quality = json.loads((self.rh / "eval" / "quality.json").read_text())["groups"]
        locking = json.loads((self.rh / "eval" / "locking.json").read_text())["groups"]
        lines = ["| system | clips | CER | WER | P808 | SIG | OVRL | UTMOS | locking 1-2 / 2-4 / 4-6 kHz |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for name in asr:
            a, q = asr[name], quality.get(name, {}).get("mean", {})
            k = [b["all"] for b in locking.get(name, {}).get("bands", {}).values()]
            lines.append(f"| {name} | {a['clips']} | {100 * a['cer']:.2f}% | {100 * a['wer']:.1f}% | "
                         + " | ".join(f"{q[x]:.2f}" if x in q else "" for x in ("P808", "SIG", "OVRL", "UTMOS"))
                         + " | " + " / ".join(f"{x:.2f}" for x in k) + " |")
        (self.rh / "eval" / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines), flush=True)

    def listen(self):
        rv, e = self.rv, self.c["eval"]
        jobs = []
        for vid in self.voices:
            versions = ["--version", f"teacher={rv}/eval/{vid}/teacher", "--version", f"model={rv}/eval/{vid}/model/vocoded"]
            if e.get("baseline") and vid in e["baseline"].get("voices", {}):
                versions += ["--version", f"baseline={rv}/eval/{vid}/baseline/vocoded"]
            jobs.append(self.start("quality", ["python", f"{S}/listen.py", "--set", f"{rv}/eval/sets/{vid}.jsonl",
                                               "--output", f"{rv}/listen/{vid}.wav", *versions], None, "listen"))
        self.wait(*jobs)
        log(f"listen: {sorted(str(p) for p in (self.rh / 'listen').glob('*.wav'))}")

    def export(self):
        rv = self.rv
        self.kit(["python", "-m", "tiny_voca.export", "--checkpoint", f"{rv}/voice/inference.pt", "--vocoder",
                  f"{rv}/vocoder/vocoder.pt", "--output", f"{rv}/export/model.onnx"], None, "export")
        self.py("kit", "from onnxruntime.quantization import QuantType, quantize_dynamic; "
                       f"quantize_dynamic({rv + '/export/model.onnx'!r}, {rv + '/export/model-int8.onnx'!r}, "
                       "op_types_to_quantize=['MatMul', 'Gemm'], weight_type=QuantType.QInt8)", "export")
        check = self.c["kit"].get("onnx_check")
        if check:
            self.kit(["bash", "-c", check.format(onnx=f"{rv}/export/model-int8.onnx", probes=self.c["eval"].get("probes", ""),
                                                 output=f"{rv}/export/check-int8.json")], None, "export")
        sizes = {p.name: f"{p.stat().st_size / 1e6:.1f} MB" for p in (self.rh / "export").glob("*.onnx")}
        log(f"export: {sizes}")

    # ---------------------------------------------------------------- entry point
    def stage(self, name):
        marker = self.marker(name)
        if marker.exists():
            log(f"{name}: done before ({marker}); delete the marker to run it again")
            return
        log(f"== {name} (run {self.run_name})" if name in RUN_STAGES else f"== {name}")
        started = time.time()
        getattr(self, name)()
        marker.write_text(now() + "\n")
        log(f"{name}: finished in {(time.time() - started) / 60:.1f} min")

    def status(self):
        for name in STAGES:
            marker = self.marker(name)
            print(f"{name:8s} {'done ' + marker.read_text().strip() if marker.exists() else '-'}")
        for vid in self.voices:
            ref = self.reference(vid)
            print(f"voice {vid}: {self.voice(vid)['kind']}, reference {ref['audio'] if ref else 'not chosen'}")


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    recipe = Recipe(sys.argv[1])
    action = sys.argv[2:]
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
