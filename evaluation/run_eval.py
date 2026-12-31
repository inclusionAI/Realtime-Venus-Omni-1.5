"""Dispatch evaluation commands to the existing Realtime-Venus-Omni-1.5 runners."""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from copy import copy
from pathlib import Path

from audio.offline.audio_eval.benchmarks import TASKS

ROOT = Path(__file__).resolve().parent
OMNI = ROOT / "omni/offline"
AUDIO = ROOT / "audio/offline"
PY = sys.executable

# Public name -> existing benchmark ID. Native IDs remain valid.
SUITES = {
    "omni-offline": {
        "dailyomni": "daily_omni", "worldsense": "worldsense",
        "omnivideobench": "omnivideobench", "lvomnibench": "lvomnibench",
        "streamingbench": "streamingbench", "ovobench": "ovobench",
        "proactivevideoqa": "proactivevideoqa", "omnipro": "omnipro",
    },
    "omni-online": {
        "interactionbench": "interactionbench", "omniinteract": "omniinteract",
        "omnilife-text": "omni-life/text", "omnilife-speech": "omni-life/speech",
        "vispeak": "vispeak", "omnimmi": "openmmi",
        "interactionbench-memory": "memory/interactionbench",
        "omnivideobench-memory": "memory/omnivideobench", "pa-delegate": "pa-delegate",
    },
    "audio-offline": {
        "mmau": "mmau_test", "mmar": "mmar", "mmsu": "mmsu",
        "mmau-pro": "mmau_pro", "speech-cmmlu": "speech_cmmlu",
    },
    "audio-online": {"fdb-v1.5": "audio/fdb_v1.5", "fdb-v3": "fdbv3"},
}
DUAL = {"streamingbench", "ovobench"}
PV = "proactivevideoqa"


def parse(argv=None, *, suite=None, bench=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--list", action="store_true", help="List suites and benchmark names")
    if suite is None:
        p.add_argument("--suite", choices=[*SUITES, "all"])
        p.add_argument("--bench", nargs="+", default=["all"], help="One or more names, or all (default)")
    else:
        p.set_defaults(suite=suite, bench=[bench])
        p.description = f"Run the {bench} evaluation."
    p.add_argument("--stage", choices=["all", "check", "infer", "score", "smoke", "score-smoke"],
                   default=None,
                   help="Run inference, scoring, preflight, smoke inference or smoke scoring. Default: run available stages.")
    p.add_argument("--config", type=Path, help="Use the suite's native configuration")
    p.add_argument("--gpus", help="Comma-separated GPU IDs, e.g. 0,1")
    p.add_argument("--limit", type=int, help="Limit Offline samples or InteractionBench smoke inference")
    p.add_argument("--window", choices=["official", "recent16", "both"],
                   help="StreamingBench and OVO-Bench only (default: official)")
    p.add_argument("--output-dir", type=Path, help="Override the native output or online work directory")
    p.add_argument("--dry-run", action="store_true", help="Print the plan without running any commands")
    a = p.parse_args(argv)
    if a.list:
        for suite, names in SUITES.items():
            if a.suite in (None, "all", suite):
                print(f"{suite}: {', '.join(names)}")
        p.exit()
    if not a.suite:
        p.error("Choose --suite, or use --list")
    if "all" in a.bench and a.bench != ["all"]:
        p.error("Use --bench all alone")
    if a.suite == "all" and (a.bench != ["all"] or a.config):
        p.error("Choose a single suite to specify benchmarks or a configuration")
    if a.gpus is not None:
        ids = a.gpus.split(",")
        if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:,(?:0|[1-9][0-9]*))*", a.gpus) or len(set(ids)) != len(ids):
            p.error("--gpus requires distinct numeric device IDs")
    if a.config:
        a.config = a.config.expanduser().resolve()
        if not a.config.is_file():
            p.error(f"Missing config: {a.config}")
    if a.output_dir:
        a.output_dir = a.output_dir.expanduser().resolve()
    a.default_stage = a.stage is None
    if a.default_stage:
        task = SUITES.get(a.suite, {}).get(a.bench[0], a.bench[0])
        a.stage = ("infer" if len(a.bench) == 1 and task in
                   ("audio/fdb_v1.5", "mmau_pro", "pa-delegate") else "all")
    if a.stage in ("smoke", "score-smoke") and a.suite == "all":
        p.error("Choose a suite when running a smoke test")
    if a.stage == "smoke" and a.suite.endswith("-offline"):
        a.stage, a.limit = "infer", a.limit or 1
        if not a.output_dir and not a.dry_run:
            p.error("Offline smoke requires --output-dir to keep smoke outputs separate")
    if a.limit is not None:
        ib_smoke = (a.suite == "omni-online" and a.stage == "smoke"
                    and set(a.bench) <= {"interactionbench", "interactionbench-memory", "memory/interactionbench"})
        if a.limit < 1 or (not a.suite.endswith("-offline") and not ib_smoke):
            p.error("--limit requires a positive number and an offline suite or InteractionBench smoke")
        if a.suite == "audio-offline" and a.stage not in ("check", "infer"):
            p.error("For a scored audio subset, prepare a separate split with audio-eval prepare --limit")
    if a.suite != "all":
        names = SUITES[a.suite]
        unknown = set(a.bench) - names.keys() - set(names.values()) - {"all"}
        if unknown:
            p.error(f"Unknown benchmark for {a.suite}: {', '.join(sorted(unknown))}. See --list")
        a.bench = list(dict.fromkeys(names.get(name, name) for name in a.bench))
    if a.stage in ("score", "score-smoke") and "pa-delegate" in a.bench:
        p.error("PA Delegate checks the tool call and reply during replay. Use --stage smoke.")
    if a.stage == "score-smoke" and not a.suite.endswith("-online"):
        p.error("score-smoke requires an online benchmark with a separate scoring step")
    if a.window and (a.suite != "omni-offline" or not set(a.bench) <= DUAL | {"all"}):
        p.error("--window applies to Omni Offline streamingbench, ovobench or all")
    if a.window == "recent16" and a.bench == ["all"]:
        p.error("Select streamingbench and/or ovobench explicitly for --window recent16")
    model = os.getenv("REALTIME_VENUS_MODEL_PATH")
    a.model = Path(model).expanduser().resolve() if model else None
    return a


def execute(a, cmd, extra_env=None):
    env = dict(extra_env or {})
    if a.gpus:
        env["CUDA_VISIBLE_DEVICES"] = a.gpus
    cmd = list(map(str, cmd))
    print("+", shlex.join([*(f"{k}={v}" for k, v in env.items()), *cmd]), flush=True)
    if not a.dry_run:
        pythonpath = os.pathsep.join(filter(None, (
            str(ROOT / "model"), str(AUDIO), str(OMNI), os.getenv("PYTHONPATH"),
        )))
        subprocess.run(cmd, check=True, env={**os.environ, "PYTHONPATH": pythonpath, **env})


def manual_step(a, message):
    if a.dry_run or a.default_stage:
        print(f"Manual step: {message}")
    else:
        raise ValueError(message)


def default_file(directory):
    local = directory / "config.json"
    return local if local.exists() else directory / "config.example.json"


@contextmanager
def configuration(a, source, config):
    # Keep relative paths anchored to the original directory. Never edit the source.
    if a.dry_run or config == json.loads(source.read_bytes()):
        yield source
        return
    tmp = tempfile.NamedTemporaryFile(mode="w", dir=source.parent, prefix=".venus-",
                                      suffix=".local.json", encoding="utf-8", delete=False)
    path = Path(tmp.name)
    try:
        # Shared filesystems may only expose the contents after the writer closes.
        with tmp:
            json.dump(config, tmp)
        yield path
    finally:
        path.unlink(missing_ok=True)


def omni_offline(a, name):
    source = a.config or default_file(OMNI)
    cfg = json.loads(source.read_bytes())
    if a.model:
        cfg["model"]["path"] = str(a.model)
    if a.output_dir:
        cfg["output"] = str(a.output_dir)
    window = (a.window or "official") if name in DUAL | {"all"} else "official"
    pv = name in (PV, "all")
    if pv:
        folder = (source.parent / Path(cfg["output"]).expanduser()).resolve() / PV / "official"
        if a.limit:
            folder /= f"first-{a.limit}"
        options = cfg["benchmarks"][PV].setdefault("options", {})
        if a.output_dir or a.limit or not options.get("judgments"):
            options["judgments"] = str(folder / "ratings.jsonl")
        ratings = (source.parent / Path(options["judgments"]).expanduser()).resolve()
    with configuration(a, source, cfg) as path:
        def command(action, bench=name):
            prefix = [PY, "-m"]
            if action == "run" and a.gpus and "," in a.gpus:
                count = len(a.gpus.split(","))
                prefix += ["torch.distributed.run", "--standalone", f"--nproc-per-node={count}", "-m"]
            cmd = prefix + ["omni_eval", action, "--config", path, "--bench", bench]
            if bench in DUAL | {"all"}:
                cmd += ["--window", window]
            if a.limit:
                cmd += ["--limit", a.limit]
            execute(a, cmd)

        if a.stage in ("check", "all"):
            command("check")
        if a.stage in ("infer", "all"):
            command("run")
        if a.stage == "all" and pv and os.getenv("MOONSHOT_API_KEY", "").strip():
            command("collect", PV)
            execute(a, [PY, "-m", "omni_eval.benchmarks.judge",
                        "--predictions", folder / "predictions.jsonl",
                        "--official-script", OMNI / "tools/ProactiveVideoQA/pauc/judge_llm_scores_openai.py",
                        "--output", ratings])
        if a.stage in ("score", "all"):
            command("score")


def audio_offline(a, names):
    source = a.config or default_file(AUDIO)
    cfg = json.loads(source.read_bytes())

    def setting(key, default=None):
        if cfg.get(key):
            return (source.parent / Path(cfg[key]).expanduser()).resolve()
        value = os.getenv(key.upper())
        return Path(value).expanduser().resolve() if value else default

    model = a.model or setting("model_path", ROOT.parent / "weights/model")
    output = a.output_dir or setting("output_dir", ROOT / "runs/audio-offline")
    data = setting("sharegpt_dir", ROOT / "assets/audio-offline")
    open_data = setting("openaudio_dir", data)
    single = setting("data_file")
    if single and len(names) != 1:
        raise ValueError("Audio Offline data_file requires a single benchmark")
    if a.stage != "score":
        cmd = [PY, "-m", "audio_eval", "check" if a.stage == "check" else "run",
               "--config", source, "--bench", *names, "--model_path", model,
               "--output_dir", output, "--sharegpt_dir", data, "--openaudio_dir", open_data]
        if a.limit:
            cmd += ["--limit", a.limit]
        execute(a, cmd)
    if a.stage in ("all", "score"):
        for task in names:
            if task == "mmau_pro":
                continue
            spec = TASKS[task]
            folder = data if spec.DATA_GROUP == "share" else open_data
            labels = single or folder / spec.INPUT
            if not single and spec.DATA_GROUP == "open" and not labels.is_file():
                nested = folder / task / spec.INPUT
                if nested.is_file():
                    labels = nested
            execute(a, [PY, "-m", "audio_eval", "score", "--bench", task,
                        "--labels", labels,
                        "--predictions", output / task / spec.OUTPUT,
                        "--output", output / task / "accuracy.json"])
        if "mmau_pro" in names:
            manual_step(a, "MMAU-Pro needs the upstream scorer. See audio/offline/README.md.")


def device_env(a, name):
    # Several online launchers select physical devices, overriding the CUDA mask.
    # Never allow a restricted run to spill over to a different user's GPUs.
    if a.stage == "check":
        return {}
    mask = a.gpus or os.getenv("CUDA_VISIBLE_DEVICES")
    if mask is None or a.stage in ("score", "score-smoke"):
        return {}
    if a.dry_run and not a.gpus:
        return {}
    if name == "openmmi":
        return {"VENUS_OPENMMI_ALLOCATED": "1"} if a.gpus else {}
    if name in ("fdbv3", "pa-delegate"):
        return {}  # Native CUDA visibility, including UUID-based masks.
    if not re.fullmatch(r"[0-9]+(,[0-9]+)*", mask):
        raise ValueError("These online launchers require a nonempty list of numeric device IDs.")
    keys = {
        "interactionbench": ["INTERACTION_DEVICES"],
        "memory/interactionbench": ["INTERACTION_MEMORY_CARDS"],
        "omniinteract": ["OMNIINTERACT_DEVICES", "OMNIINTERACT_SMOKE_DEVICES"],
        "omni-life/text": ["OMNILIFE_AUDIO_DEVICES"],
        "omni-life/speech": ["OMNILIFE_AUDIO_DEVICES"],
        "vispeak": ["VISPEAK_DEVICES"],
        "audio/fdb_v1.5": ["GPU_ID"],
    }
    env = {}
    for key in keys.get(name, []):
        if not a.gpus and key in os.environ:
            if not set(os.environ[key].split(",")) <= set(mask.split(",")):
                raise ValueError(f"{key} conflicts with CUDA_VISIBLE_DEVICES")
        elif a.gpus or key in ("INTERACTION_MEMORY_CARDS", "GPU_ID"):
            env[key] = mask.split(",")[0] if key in ("OMNIINTERACT_SMOKE_DEVICES", "GPU_ID") else mask
    return env


def online(a, name):
    if a.default_stage and name == "audio/fdb_v1.5":
        # Its optional ASR scorer needs a separate setup, also in a suite run.
        a.stage = "infer"
    source = a.config or ROOT / "config.json"
    if not a.config and name in {"interactionbench", "memory/interactionbench", "omni-life/text", "omni-life/speech"}:
        catalog = ROOT / ("omnilife.local.json" if name.startswith("omni-life/") else "interactionbench.local.json")
        if catalog.is_file():
            source = catalog
    if not a.config and name == "fdbv3":
        local = ROOT / "fdbv3.local.json"
        source = local if local.exists() else ROOT / "online.fdbv3.config.example.json"
    if not source.exists():
        source = ROOT / "online.config.example.json"
    cfg = json.loads(source.read_bytes())
    if a.model:
        # The dispatcher gives per-benchmark bindings precedence over global ones.
        profile = cfg.setdefault("benchmarks", {}).setdefault(name, {})
        profile.setdefault("bindings", {})["model"] = str(a.model)
    if a.output_dir:
        cfg["work_directory"] = str(a.output_dir)
    env = device_env(a, name)
    if a.output_dir:
        env["VENUS_EVAL_SCOPED_OUTPUT"] = "1"
    actions = {"check": ["check"], "infer": ["run"], "score": ["score"], "smoke": ["smoke"], "score-smoke": ["score"], "all": ["run", "score"]}
    with configuration(a, source, cfg) as path:
        for action in actions[a.stage]:
            if action == "score" and name == "pa-delegate":
                continue
            extra = []
            if a.stage == "score-smoke":
                extra = ["--", "--smoke"]
            elif action == "smoke" and a.limit:
                extra = ["--", "--limit", str(a.limit)]
            execute(a, [PY, ROOT / "online_eval.py", action, "--config", path, "--bench", name, *extra], env)



def task_config(args, suite, name):
    """Resolve each task the same way for single, multi-benchmark and suite runs."""
    if args.config:
        return args.config
    directory = Path(os.getenv("REALTIME_VENUS_EVAL_CONFIG_DIR", ROOT / "configs")).expanduser()
    alias = next(key for key, value in SUITES[suite].items() if value == name)
    group = "online" if suite.endswith("-online") else suite
    for filename in (alias, group):
        candidate = directory / f"{filename}.json"
        if candidate.is_file():
            return candidate.resolve()
    return None


def plan(args, suite):
    tasks = list(SUITES[suite].values()) if args.bench == ["all"] else args.bench
    if args.bench == ["all"] and suite == "omni-online":
        # This is a deployed-service smoke check, outside the scored suites.
        tasks.remove("pa-delegate")
    audio_groups = {}
    for task in tasks:
        config = task_config(args, suite, task)
        if suite == "audio-offline":
            audio_groups.setdefault(config, []).append(task)
        else:
            yield config, task
    yield from audio_groups.items()


def main(argv=None, *, suite=None, bench=None):
    a = parse(argv, suite=suite, bench=bench)
    if a.dry_run:
        print("Preview only. Configuration overrides apply at runtime.")
        if a.model:
            print("Model:", a.model)
        if a.output_dir:
            print("Output or work directory:", a.output_dir)
    failures = []
    for suite in SUITES if a.suite == "all" else [a.suite]:
        for config, job in plan(a, suite):
            selected = copy(a)
            selected.suite, selected.config = suite, config
            label = ", ".join(job) if isinstance(job, list) else job
            print(f"[{suite}] {label}", flush=True)
            try:
                if suite == "omni-offline":
                    omni_offline(selected, job)
                elif suite == "audio-offline":
                    audio_offline(selected, job)
                else:
                    online(selected, job)
            except (subprocess.CalledProcessError, ValueError, OSError, KeyError) as exc:
                failures.append(f"{suite} {label}: {exc}")
    for error in failures:
        print(error, file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
