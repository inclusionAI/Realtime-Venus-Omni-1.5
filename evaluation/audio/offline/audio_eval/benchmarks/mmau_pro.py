"""MMAU-Pro files and optional offline audio instruction following (AIF) scoring."""

import ast
import hashlib
import re

DATA_GROUP = "share"
INPUT = "mmau_pro.jsonl"
OUTPUT = "mmau_pro.jsonl"


def _sent_tokenize(text):
    # Only sentence-counting rules need NLTK. Never download data at scoring time.
    try:
        from nltk.tokenize import sent_tokenize

        return sent_tokenize(text)
    except (ImportError, LookupError) as exc:
        raise RuntimeError(
            "MMAU-Pro sentence rules require nltk and cached punkt / punkt_tab. "
            "Set NLTK_DATA to the prepared data directory."
        ) from exc


def _load_aif_rule(script, source):
    # The upstream module downloads corpora and imports the model judges at
    # import time. Compile only its AIF entry point and referenced helpers.
    tree = ast.parse(source, filename=str(script))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    entry = "evaluate_aif_sample"
    if entry not in functions:
        raise ValueError(f"Missing {entry} in {script}")
    needed = set()
    pending = [entry]
    while pending:
        name = pending.pop()
        if name not in needed:
            needed.add(name)
            pending.extend(node.id for node in ast.walk(functions[name])
                           if isinstance(node, ast.Name) and node.id in functions)
    rules = [fn for name, fn in functions.items() if name in needed]
    namespace = {"re": re, "sent_tokenize": _sent_tokenize}
    exec(compile(ast.Module(body=rules, type_ignores=[]), str(script), "exec"), namespace)
    return namespace[entry]


def score_aif(rows, script):
    category = "instruction following"
    if not rows or any(row.get("category") != category for row in rows):
        raise ValueError("--aif-evaluator requires an instruction following only split")
    source = script.read_bytes()
    evaluate = _load_aif_rule(script, source)
    results = []
    for row in rows:
        sample = dict(task_identifier=row["task_identifier"], kwargs=row["kwargs"],
                      prompt_transcription=row.get("question", ""))
        results.append(evaluate(row["model_output"], sample))
    summary = dict(type="aif", count=len(results), success_rate=sum(results) / len(results), results=results)
    return dict(benchmark="mmau_pro", evaluator_sha256=hashlib.sha256(source).hexdigest(),
                sample_ids=[row["id"] for row in rows], category_results={category: summary})
