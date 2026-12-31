"""Bind scoring to this inference run and the released OmniInteract annotations."""
from pathlib import Path
import re

from build_slots import build_slots
from protocol import MANIFEST, SLOT_COUNTS, digest, read
from runner import select_samples


def inference_dir(root):
    return root if root.name == "pilot" else root / "full"


def scoring_rows(run):
    pilot = run.name == "pilot"
    rows = select_samples(["1q1a/videos__0064"] if pilot else [])
    spec = read(run / "protocol.json")
    if (read(run / "inputs.json") != rows or spec["manifest_sha256"] != digest(MANIFEST)
            or spec["samples"] != [r["output_name"] for r in rows]):
        raise ValueError("OmniInteract inference inputs differ from the fixed manifest")
    result = annotation_rows(rows, Path(spec["data_root"]).resolve(strict=True))
    if not pilot and sum(r["slots"] for r in result) != SLOT_COUNTS[-1]:
        raise ValueError("Incomplete OmniInteract slot coverage")
    return result


def annotation_rows(rows, root):
    """Read the release maps for 1Q1A and mirror the 1QnA videos_bench paths."""
    maps = {}
    result = []
    for row in rows:
        subset = row["subset"]
        video = Path(row["video"]).relative_to(subset)
        if subset == "1qna":
            relative = video.relative_to("videos_bench").with_suffix(".json")
            annotation, scene = Path(subset) / "annotations" / relative, "1QnA"
        else:
            if subset not in maps:
                path = root / subset / "video_json_map.json"
                entries = read(path)["entries"] if path.is_file() else []
                maps[subset] = {Path(e["video"]): e for e in entries}
                if len(maps[subset]) != len(entries):
                    raise ValueError(f"Duplicate video in {path}")
            if video in maps[subset]:
                entry = maps[subset][video]
                annotation, scene = Path(subset) / entry["annotation"], entry["scene_type"]
            elif not maps[subset] and "annotation" in row and "scene" in row:
                annotation, scene = Path(row["annotation"]), row["scene"]
            else:
                raise ValueError(f"Missing video_json_map.json entry for {video}")
        gt = (root / annotation).resolve(strict=True)
        if not gt.is_relative_to(root):
            raise ValueError("Annotation lies outside the OmniInteract data root")
        metadata = dict(annotation=str(annotation), scene=scene, gt_sha256=digest(gt),
                        slots=len(build_slots(read(gt), scene, 60.0)))
        if not metadata["slots"] or any(row.get(k, v) != v for k, v in metadata.items()):
            raise ValueError(f"Inconsistent OmniInteract annotations for {video}")
        sid = row["sample_id"].replace("/", "__")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", sid) or sid in {".", ".."}:
            raise ValueError(f"Invalid scoring ID for {video}")
        result.append(dict(row, sample_id=sid, **metadata))
    if len({r["sample_id"] for r in result}) != len(rows):
        raise ValueError("Duplicate scoring ID")
    return result
