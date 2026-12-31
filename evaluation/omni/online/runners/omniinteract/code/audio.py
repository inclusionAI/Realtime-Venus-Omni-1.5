"""Align Talker speech and project word times onto the actual playback clock."""
import os
from pathlib import Path
import shutil
import time

import torch
from venus_model.asr import Qwen3ForcedAligner

import check
from align_wav_transcript import align_one_sample
from omni_playout import project_case
from protocol import digest, locked, read, save
from scoring_inputs import inference_dir

D = Path(os.environ["D"])
RUN = inference_dir(D)


def ready(row):
    return (RUN / "inference" / row["output_name"] / ".done").is_file()


def run_one(row, aligner):
    run = RUN
    name = row["output_name"]
    src = run / "inference" / name
    out = D / "audio" / run.name / name
    mark = out / "aligned.done"
    with locked(out / "aligned.lock"):
        if mark.exists():
            doc = read(mark)
            if (doc["wav"] != read(src / ".done")["wav_sha256"]
                    or doc["sha"] != digest(out / doc["file"])):
                raise ValueError(f"Playback or alignment changed for {name}")
            return
        start = time.monotonic()
        audit = check.source(run, row)
        save(out / "audit.json", audit)
        for rel in ("alignment_input/output.wav", "alignment_input/wav_transcript.json", "playout.json"):
            path = out / rel
            path.parent.mkdir(exist_ok=True)
            if not path.exists():
                shutil.copyfile(src / rel, path)
            if digest(path) != digest(src / rel):
                raise ValueError(f"Alignment input changed for {name}: {rel}")
        target = out / "wav_transcript_aligned.json"
        info = align_one_sample(out / "alignment_input", aligner, target.name, False)
        if info["status"] != "ok":
            raise ValueError(str(info))
        details = project_case(out)
        record = dict(name=name, mode="aligned", source=str(src), file=target.name,
                      sha=digest(target), wav=audit["wav"], events=audit["events"],
                      stats=details, seconds=round(time.monotonic() - start, 3))
        save(mark, record)
        print(time.strftime("%T"), "aligned", name, record["seconds"], details, flush=True)
