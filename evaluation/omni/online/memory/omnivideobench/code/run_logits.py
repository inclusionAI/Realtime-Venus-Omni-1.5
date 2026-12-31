"""Run OmniVideoBench Memory evaluation with option logits."""

import argparse
from collections import Counter
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from score_logits import summarize
from venus_merged import merged_manifest


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    tmp.replace(path)


def cards():
    smi = os.getenv("VENUS_DEVICE_SMI", "nvidia-smi")
    output = subprocess.check_output(
        [smi, "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True, timeout=15)
    devices = [tuple(map(int, line.split(","))) for line in output.splitlines()]
    mask = os.getenv("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return devices
    by_id = {device[0]: device for device in devices}
    return [by_id[int(index)] for index in dict.fromkeys(mask.split(",")) if index and int(index) in by_id]


def videos(directory):
    return {f.stem for f in directory.glob("video_*.json")}


def evaluate(root, output, smoke_only):
    cfg = read(root / "RUN_CONFIG.json")
    checkpoint = merged_manifest(cfg["checkpoint"])
    binding = output / "CHECKPOINT.json"
    if binding.exists() and read(binding) != checkpoint:
        raise ValueError("Choose a new Memory output directory for this checkpoint")
    if not binding.exists() and any(output.glob("logits/video_*.json")):
        raise ValueError("Choose a new Memory output directory for the merged checkpoint")
    write(binding, checkpoint)
    manifest = read(Path(cfg["cohort"]))
    expected = set(manifest["entries"])
    assert len(expected) == 628 and sum(len(e["qa"]) for e in manifest["entries"].values()) == 1000

    env = dict(os.environ, USE_TF="0", USE_FLAX="0",
               DISABLE_ADDMM_CUDA_LT="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2",
               NUMBA_CACHE_DIR=str(output / "cache" / "numba"), HF_HOME=str(output / "cache" / "hf"))
    code = root / "code" / "duplex.py"
    flags = ["--root", str(root), "--output", str(output)]

    def status(phase, **data):
        write(output / "STATUS.json", dict(phase=phase, updated=datetime.datetime.now().astimezone().isoformat(),
                                               **data))

    def launch(mode, card, lanes, log):
        cmd = [sys.executable, "-Bu", str(code), mode, *flags]
        for lane in lanes:
            cmd.extend(("--lane", str(lane)))
        log_dir = output / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        with (log_dir / log).open("ab") as log_stream:
            return subprocess.Popen(cmd, env=dict(env, CUDA_VISIBLE_DEVICES=str(card),
                                                      HF_HOME=str(output / "cache" / f"hf_{card}")), stdin=subprocess.DEVNULL,
                                    stdout=log_stream, stderr=subprocess.STDOUT)

    smoke_key, = manifest["smoke"]
    smoke = output / "smoke" / (smoke_key + ".json")
    verified = output / "SMOKE_VERIFIED.json"
    results = output / "logits"
    results.mkdir(exist_ok=True)
    if not verified.exists():
        if not smoke.exists():
            eligible = [card for card, used, _ in cards() if used < 512]
            if not eligible:
                raise RuntimeError("No idle card available for smoke")
            card = eligible[0]
            job = launch("smoke", card, [0], "smoke.log")
            status("smoke", card=card, pid=job.pid)
            if job.wait(timeout=900):
                raise RuntimeError("Native Whisper smoke failed")
        sample = read(smoke)
        audit = sample["audit"]
        widths = audit["native_audio_widths"]
        live = cfg["live_seconds"] * cfg["fps"]
        tail = cfg["structure_chunks"]
        live_audio = sum(widths[-live:])
        historical_audio = sum(widths[-tail:-live])
        assert audit["structure_chunks"] == tail and audit["structure_tokens"] > 0
        assert audit["history_structure_chunks"] == tail - live
        assert audit["visual"] == [live * 64, cfg["visual_l1"], cfg["visual_l2"]]
        assert audit["audio"][:2] == [live_audio, historical_audio // 2]
        assert 0 < audit["audio"][2] <= historical_audio - historical_audio // 2
        assert audit["freeze_level2_scores"] and audit["frozen_update_chunks"] > 0
        assert audit["audio_frontend"] == "native_whisper" and audit["whisper_history_inputs"] > 0
        assert all(len(row["logits"]) == 4 for row in sample["predictions"])
        write(results / smoke.name, sample)
        write(verified, dict(video=smoke_key, visual=audit["visual"], audio=audit["audio"],
                             structure_chunks=tail, whisper_history_inputs=audit["whisper_history_inputs"]))
    if smoke_only:
        status("smoke_complete", video=smoke_key)
        return
    lanes = [set(keys) for keys in manifest["assignments"]]
    target = set().union(*lanes)
    if target != expected or sum(map(len, manifest["assignments"])) != len(expected):
        raise ValueError("Memory assignments must cover the complete cohort exactly once")

    done = videos(results)
    if not done <= target:
        raise ValueError("Memory output contains videos outside the evaluation cohort")
    remaining = [lane for lane, keys in enumerate(lanes) if not keys <= done]
    if remaining:
        deadline = time.monotonic() + 600
        free = [card for card, used, _ in cards() if used < 512]
        while not free:
            status("waiting_for_cards")
            if time.monotonic() >= deadline:
                raise RuntimeError("Timed out waiting for an idle device")
            time.sleep(5)
            free = [card for card, used, _ in cards() if used < 512]

        # Each worker loads one checkpoint and can replay several original lanes.
        free = free[:len(remaining)]
        assignments = {
            card: remaining[index::len(free)] for index, card in enumerate(free)
        }
        targets = {card: set().union(*(lanes[lane] for lane in group))
                   for card, group in assignments.items()}
        live, attempts = {}, Counter()
        started = datetime.datetime.now().astimezone().isoformat()
        try:
            while live or not target <= done:
                for card, job in list(live.items()):
                    if job.poll() is not None:
                        del live[card]
                done = videos(results)
                for card, group in assignments.items():
                    if card in live or targets[card] <= done:
                        continue
                    if attempts[card] >= 2:
                        raise RuntimeError(f"Memory lanes {group} left unfinished videos after two attempts")
                    live[card] = launch("worker", card, group, f"worker_{group[0]}.log")
                    attempts[card] += 1
                workers = [dict(lane=assignments[card][0], lanes=assignments[card],
                                card=card, pid=job.pid) for card, job in live.items()]
                write(output / "WORKERS.json", dict(started=started, host=os.uname().nodename,
                                                   workers=workers, scheduled_cards=free))
                if live or not target <= done:
                    status("running", completed_videos=len(target & done),
                           assigned_videos=len(target), cards=len(live))
                    time.sleep(10)
        finally:
            for job in live.values():
                if job.poll() is None:
                    job.terminate()
            for job in live.values():
                try:
                    job.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    job.kill()
                    job.wait()

    summary = summarize(manifest, results)
    write(output / "SUMMARY.json", summary)
    status("complete", videos=len(expected), questions=summary["overall"]["total"])
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--output", type=Path, default=root / "run")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(root, output, args.smoke_only)


if __name__ == "__main__":
    main()
