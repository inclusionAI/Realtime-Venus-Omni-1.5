"""Prepare local copies of public benchmark splits and score their predictions."""

import json
import os
import re
import unicodedata
from pathlib import Path
from string import ascii_uppercase
from tempfile import TemporaryDirectory

from .media import input_fingerprint, load_rows
from .storage import atomic_jsonl_dump


OPTION = re.compile(r"^\s*(?:\(([A-Z])\)|([A-Z])[.)、:])\s*(.*)$", re.DOTALL)
LETTER = re.compile(r"\(?([A-Z])\)?[.)、]?")


def source_rows(path):
    if path.suffix == ".parquet":
        try:
            from pyarrow.parquet import ParquetFile
        except ImportError as exc:
            raise RuntimeError("Install audio-eval[parquet] to use Parquet inputs") from exc
        for batch in ParquetFile(path).iter_batches(batch_size=32):
            yield from batch.to_pylist()
    else:
        with path.open(encoding="utf-8") as handle:
            if path.suffix == ".jsonl":
                yield from (json.loads(line) for line in handle if line.strip())
            else:
                rows = json.load(handle)
                if not isinstance(rows, list):
                    raise ValueError(f"Expected a JSON array in {path}")
                yield from rows


def choice_text(value):
    value = str(value).strip()
    match = OPTION.fullmatch(value)
    return match.group(3).strip() if match else value


def public_choices(task, row):
    values = [row.get(f"choice_{letter}") for letter in "abcd"] if task == "mmsu" else row.get("choices")
    return [choice_text(value) for value in values or [] if value is not None and str(value).strip()]


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", str(value)).strip().casefold().split())


def option_index(value, choices):
    label = LETTER.fullmatch(str(value).strip().upper())
    if label:
        index = ascii_uppercase.index(label.group(1))
        if index < len(choices):
            return index
    match = OPTION.fullmatch(str(value).strip())
    if match:
        index = ascii_uppercase.index(match.group(1) or match.group(2))
        if index < len(choices) and normalized(match.group(3)) == normalized(choices[index]):
            return index
    matches = [index for index, choice in enumerate(choices) if normalized(choice) == normalized(value)]
    return matches[0] if len(matches) == 1 else None


def public_id(row):
    attributes = row.get("other_attributes") or {}
    if isinstance(attributes, str):
        attributes = json.loads(attributes)
    value = row.get("id", attributes.get("id"))
    if value is None or value == "":
        raise ValueError("Each public benchmark row needs a sample ID")
    return str(value), attributes


def audio_paths(row, base, media, index):
    audio = next((row[key] for key in ("audio_path", "audio_id", "context", "audio")
                  if row.get(key) is not None), None)
    assets = audio if isinstance(audio, list) else [audio]
    if not assets:
        raise ValueError("Expected at least one audio input")
    resolved = []
    for position, asset in enumerate(assets):
        if isinstance(asset, dict) and asset.get("bytes"):
            data = asset["bytes"]
            suffix = Path(asset.get("path") or "").suffix.lower()
            if not suffix or suffix not in (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus"):
                suffix = ".wav" if data.startswith(b"RIFF") else ".flac" if data.startswith(b"fLaC") else ".audio"
            media.mkdir(parents=True, exist_ok=True)
            path = media / f"{index:06d}-{position:02d}{suffix}"
            with path.open("xb") as stream:
                stream.write(data)
            resolved.append(path)
        else:
            name = asset.get("path") if isinstance(asset, dict) else asset
            if not isinstance(name, str) or not name or "://" in name:
                raise ValueError("Expected local audio or embedded audio bytes")
            resolved.append((base / name).resolve(strict=True))
    if any(not path.is_file() for path in resolved):
        raise ValueError("Expected audio files")
    return resolved


def prepare(task, sources, output, audio_root, *, limit=0):
    media = output.parent / f"{output.stem}_media"
    if output.exists() or media.exists():
        raise FileExistsError("Choose a fresh output path for audio preparation")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".audio-prepare-", dir=output.parent) as temporary:
        staging = Path(temporary)
        rows = prepare_rows(task, sources, staging / media.name, audio_root, output.parent, limit)
        temporary_labels = staging / output.name
        atomic_jsonl_dump(rows, temporary_labels)
        staged_media = staging / media.name
        if staged_media.exists():
            staged_media.rename(media)
        temporary_labels.replace(output)
    print(f"Prepared {len(rows)} samples at {output}")


def prepare_rows(task, sources, media, audio_root, output_directory, limit):
    from itertools import islice

    inputs = ((source, row) for source in sources for row in source_rows(source))
    rows = []
    seen = set()
    for source, raw in islice(inputs, limit or None):
        case_id, attributes = public_id(raw)
        if case_id in seen:
            raise ValueError(f"Duplicate sample ID {case_id}")
        seen.add(case_id)
        if task == "mmau_test" and (raw.get("split") or attributes.get("split")) not in (None, "test-mini"):
            raise ValueError("Select the MMAU test-mini split")
        choices = public_choices(task, raw)
        if len(choices) > len(ascii_uppercase):
            raise ValueError(f"Too many choices for {case_id}")
        answer = raw.get("answer", raw.get("answer_gt", raw.get("Answer")))
        label = option_index(answer, choices) if answer is not None and choices else None
        if task != "mmau_pro" and label is None:
            raise ValueError(f"Missing or unrecognized reference option for {case_id}")
        question = raw.get("question") or raw.get("instruction") or raw.get("Question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Missing question for {case_id}")
        # Speech C-MMLU reads the question and choices aloud in its inputs.
        prompt = raw.get("prompt")
        if prompt is None:
            if task == "speech_cmmlu":
                prompt = "请听音频，直接回答正确的选项字母。"
            elif choices:
                menu = "\n".join(f"({letter}) {choice}" for letter, choice in zip(ascii_uppercase, choices))
                prompt = f"{question}\n{menu}\nAnswer with the option letter."
            else:
                prompt = question
        wavs = audio_paths(raw, audio_root or source.parent, media, len(rows))
        paths = [str(Path(media.name) / path.name) if path.parent == media
                 else os.path.relpath(path, output_directory) for path in wavs]
        rows.append(dict(sample_id=case_id, benchmark=task, WavPath=paths[0] if len(paths) == 1 else paths,
                         prompt=prompt, choices=choices, answer=answer, answer_index=label))
    if not rows:
        raise ValueError("The benchmark split is empty")
    return rows


def score(task, labels, predictions, output, *, public_source=None, aif_evaluator=None):
    if aif_evaluator and (task != "mmau_pro" or not public_source or output.suffix != ".json"):
        raise ValueError("--aif-evaluator requires --bench mmau_pro, --public-source and a .json output")
    metadata = predictions.with_suffix(".metadata.json")
    inputs = (labels, predictions, metadata, *(public_source or []), aif_evaluator)
    if output.resolve() in {path.resolve() for path in inputs if path is not None}:
        raise ValueError("Score output must differ from its inputs")
    if not metadata.is_file():
        raise ValueError("Expected prediction metadata. Run audio-eval inference for this split first.")
    run = json.loads(metadata.read_text(encoding="utf-8"))
    if not run.get("dataset_sha256"):
        raise ValueError("Prediction metadata lacks the input fingerprint. Run inference into a new output directory.")
    references = load_rows(labels.resolve(), run.get("audio_dir", ""), limit=0)
    dataset_sha256 = input_fingerprint(references)
    if run["dataset_sha256"] != dataset_sha256:
        raise ValueError("Prediction dataset fingerprint differs from the current inputs. Rerun inference.")
    reference_by_id = {row["sample_id"]: row for row in references}
    ids = list(reference_by_id)
    if not ids or len(ids) != len(references) or any(row["benchmark"] != task for row in references):
        raise ValueError("Expected unique references from audio-eval prepare")
    answers = {}
    for prediction in source_rows(predictions):
        case_id = prediction["sample_id"]
        response = prediction.get("prediction")
        if prediction.get("dataset_sha256") != dataset_sha256:
            raise ValueError(f"Prediction dataset fingerprint differs for {case_id}. Rerun inference.")
        if (case_id in answers or not isinstance(response, str)
                or prediction.get("benchmark") != task or prediction.get("error")):
            raise ValueError(f"Invalid or duplicate prediction for {case_id}")
        answers[case_id] = response
    if set(ids) != answers.keys():
        raise ValueError("Prediction IDs differ from the prepared split. For a smoke score, prepare a smoke split.")

    if public_source:
        original_rows = []
        original_ids = set()
        for source in public_source:
            for row in source_rows(source):
                case_id, attributes = public_id(row)
                if case_id not in answers or case_id in original_ids:
                    raise ValueError(f"Unexpected or duplicate public source ID {case_id}")
                original_ids.add(case_id)
                clean = {key: value for key, value in row.items() if key not in ("audio", "context")}
                if task == "mmau_test":
                    clean.update(attributes, id=case_id, question=row.get("question") or row["instruction"])
                choices = reference_by_id[case_id]["choices"]
                source_answer = row.get("answer", row.get("answer_gt", row.get("Answer")))
                if public_choices(task, row) != choices or source_answer != reference_by_id[case_id].get("answer"):
                    raise ValueError(f"Public source choices or answer differ from the prepared split for {case_id}")
                index = option_index(answers[case_id], choices)
                if task in ("mmau_test", "mmar"):
                    selected = row["choices"][index] if index is not None else answers[case_id]
                    clean["model_prediction"] = selected
                else:
                    clean["model_output"] = answers[case_id]
                original_rows.append(clean)
        if original_ids != answers.keys():
            raise ValueError("The supplied public source must cover the same split")
        if aif_evaluator:
            from .benchmarks.mmau_pro import score_aif

            report = score_aif(original_rows, aif_evaluator)
            atomic_jsonl_dump(report, output)
            print(json.dumps(report))
            return
        output.parent.mkdir(parents=True, exist_ok=True)
        if task == "mmau_pro":
            if output.suffix != ".parquet":
                raise ValueError("MMAU-Pro's official scorer input must end in .parquet")
            from pyarrow import Table
            from pyarrow.parquet import write_table

            # Preserve nested columns and their types, including the evaluator's kwargs struct.
            table = Table.from_pylist(original_rows)
            temp = output.with_name(output.name + ".tmp")
            write_table(table, temp)
            temp.replace(output)
        else:
            if output.suffix != ".json":
                raise ValueError("Official scorer export must end in .json")
            atomic_jsonl_dump(original_rows, output, json_array=True)
        print(f"Exported {len(original_rows)} predictions to {output}")
        return

    if task == "mmau_pro":
        raise ValueError("Use --public-source to export MMAU-Pro predictions to its official scorer")
    correct = 0
    for row in references:
        index = option_index(answers[row["sample_id"]], row["choices"])
        target = row["answer_index"]
        if type(target) is not int or not 0 <= target < len(row["choices"]):
            raise ValueError(f"Invalid reference option for {row['sample_id']}")
        correct += index == target
    report = dict(benchmark=task, metric="exact_multiple_choice_accuracy", samples=len(ids),
                  correct=correct, accuracy=correct / len(ids))
    atomic_jsonl_dump(report, output)
    print(json.dumps(report))
