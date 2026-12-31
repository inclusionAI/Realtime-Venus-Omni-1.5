"""Check, materialize, run, or score the online Duplex evaluations."""
import argparse
import json
import os
import re
import runpy
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parent
REPO_ROOT = EVAL_ROOT
SUITES = (EVAL_ROOT / "omni" / "online", EVAL_ROOT / "audio" / "online")
TOKEN = re.compile(r"__VENUS_([A-Z0-9_]+?)__")
LITERAL = re.compile(r"[A-Za-z0-9_.:/@%+,=-]+")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def registered_profiles():
    profiles = {}
    for suite in SUITES:
        for path in sorted((suite / "benchmarks").glob("*.py")):
            for name, profile in runpy.run_path(str(path))["PROFILES"].items():
                if name in profiles:
                    raise ValueError(f"Duplicate online profile: {name}")
                profiles[name] = (suite, profile)
    return profiles


def sources(suite, spec, bench):
    source = suite / spec.get("source_root", "runners") / spec["source"]
    files = {}
    for path in sorted(source.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        rel = path.relative_to(source)
        if bench.startswith("omni-life/") and rel.parts[0] in {"text", "speech"}:
            if rel.parts[0] != bench.split("/")[1]:
                continue
        files[rel] = path
    for destination, original in spec.get("copies", {}).items():
        rel = Path(destination)
        path = REPO_ROOT / original
        if rel in files or not path.is_file():
            raise ValueError(f"Invalid shared file for {bench}: {original} -> {destination}")
        files[rel] = path
    return [(path, rel) for rel, path in sorted(files.items())]


def configured_value(key, raw, contract, base_directory):
    if not isinstance(raw, (str, int)) or isinstance(raw, bool):
        raise ValueError(f"Set {key} to a path, label, integer or SHA-256 string")
    value = str(raw)
    if key == "python":
        return shlex.quote(value)
    kind = contract["kind"]
    if kind in {"asset", "credential_file", "path", "work_path", "model", "model_path", "benchmark_root"}:
        value = str((base_directory / Path(value).expanduser()).resolve())
    if not LITERAL.fullmatch(value):
        raise ValueError(f"Unsupported characters in {key}; use a shell-safe path or label")
    if kind == "sha256" and not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"Use a 64-character lowercase SHA-256 for {key}")
    if kind == "integer" and not value.isdecimal():
        raise ValueError(f"Use a non-negative integer for {key}")
    return value


def runtime_environment(executable):
    # Preserve the interpreter's isolated search order, including the standard
    # library ahead of backports in site-packages and the runtime dependencies.
    paths = subprocess.check_output(
        [executable, "-I", "-c", "import os,sys; print(os.pathsep.join(filter(None, sys.path)))"],
        text=True,
    ).strip()
    inherited = os.environ.get("PYTHONPATH")
    return dict(os.environ, VENUS_RUNTIME_PATH=paths,
                PYTHONNOUSERSITE="1", PYTHONPATH=os.pathsep.join(filter(None, (paths, inherited))))


def process(args):
    profiles = registered_profiles()
    config = read(args.config) if args.config else {}
    examples = read(EVAL_ROOT / "online.config.example.json")
    python = config.get("python") or config.get("bindings", {}).get("python") or sys.executable
    if os.sep in python and not Path(python).is_absolute():
        root = args.config.resolve().parent if args.config else Path.cwd()
        python = os.path.abspath(root / python)
    executable = shutil.which(python) or python
    active = profiles if args.bench == "all" else {args.bench: profiles[args.bench]}
    for bench, (suite, spec) in active.items():
        base_directory = args.config.resolve().parent if args.config else suite
        contracts = read(suite / "bindings.json")
        default_workspace = (EVAL_ROOT / examples["work_directory"]).resolve()
        workspace = (base_directory / config.get("work_directory", default_workspace)).resolve()
        selected = config.get("benchmarks", {}).get(bench, {})
        archive_root = suite / spec.get("source_root", "runners")
        files = sources(suite, spec, bench)
        if not files:
            raise ValueError(f"No runner sources for {bench}")
        values = config.get("bindings", {}) | selected.get("bindings", {})
        for key in ("model", "benchmark_root"):
            default = str((EVAL_ROOT / examples[key]).resolve())
            values.setdefault(key, config.get(key, default))
        override = os.getenv("REALTIME_VENUS_MODEL_PATH")
        if override:
            values["model"] = str(Path(override).expanduser().resolve())
        values["python"] = executable
        # Site-independent defaults. Explicit bindings still take precedence.
        for key, value in spec.get("binding_defaults", {}).items():
            values.setdefault(key, value)
        for key, suffix in spec.get("workspace_paths", {}).items():
            values.setdefault(key, str(workspace / bench.replace("/", "-") / "scratch" / suffix))
        required = set()
        # Limit substitution to declared text templates in runners with binary assets.
        templates = spec.get("templates")
        for key, rel in spec.get("defaults", {}).items():
            values.setdefault(key, str(archive_root / spec["source"] / rel))
        for path, rel in files:
            if templates is not None and rel.as_posix() not in templates:
                continue
            required.update(match.lower() for match in TOKEN.findall(path.read_text(encoding="utf-8")))
        unknown = required - contracts.keys()
        if unknown:
            raise ValueError(f"Unknown bindings in {bench}: {', '.join(sorted(unknown))}")

        def resolve(key):
            return configured_value(key, values[key], contracts[key], base_directory)

        optional = set(spec.get("optional_bindings", ()))
        if args.action == "check":
            print(f"{bench}: {len(files)} files, {len(required - values.keys() - optional)} unconfigured bindings")
            if not args.structure_only:
                for key in sorted(required - values.keys() - optional):
                    print(f"  {key}  {contracts[key]['description']}")
                for key in sorted(required & values.keys()):
                    resolve(key)
            continue

        deferred = set(spec.get("score_only_bindings", ())) if args.action in ("prepare", "run", "smoke") else set()
        deferred.update(optional)
        missing = required - values.keys() - deferred
        if missing:
            raise ValueError(f"Unconfigured bindings for {bench}: {', '.join(sorted(missing))}")
        installed = workspace / bench.replace("/", "-") / "source"
        output = workspace / bench.replace("/", "-") / "results"
        if installed.is_relative_to(archive_root):
            raise ValueError("Choose a work_directory outside the runner source tree")
        for path, rel in files:
            target = installed / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if templates is not None and rel.as_posix() not in templates:
                shutil.copy2(path, target)
                continue
            def substitute(match):
                key = match[1].lower()
                if key in deferred and key not in values:
                    return match[0]
                return resolve(key)

            content = TOKEN.sub(substitute, path.read_text(encoding="utf-8"))
            target.write_text(content, encoding="utf-8")
            shutil.copymode(path, target)
        if args.action == "prepare":
            print(installed)
            continue
        # An external full-run command may silently ignore the smoke flag.
        if args.action == "score" and "--smoke" in args.extra:
            command = spec.get("score")
        else:
            command = selected.get(f"{args.action}_command", spec.get(args.action))
        if not command:
            raise ValueError(f"Set {bench}.{args.action}_command in the local configuration")
        output.mkdir(parents=True, exist_ok=True)
        substitutions = dict(python=executable, output=str(output), source=str(installed))
        for key in required | {"model", "benchmark_root"}:
            if "{" + key + "}" in command:
                substitutions[key] = str((base_directory / Path(values[key]).expanduser()).resolve())
        for key, default in spec.get("path_options", {}).items():
            root = base_directory if key in selected else EVAL_ROOT
            substitutions[key] = str((root / Path(selected.get(key, default)).expanduser()).resolve())
        for key, path in spec.get("repo_paths", {}).items():
            substitutions[key] = str(REPO_ROOT / path)
        argv = [part.format_map(substitutions) for part in command]
        if args.action in ("run", "smoke"):
            for key in spec.get("options", ()):
                if key in selected:
                    argv.extend(["--" + key, str(selected[key])])
        argv.extend(args.extra)
        env = runtime_environment(executable)
        if os.getenv("VENUS_EVAL_SCOPED_OUTPUT") == "1":
            env["VENUS_EVAL_RESULTS"] = str(output)
        subprocess.run(argv, cwd=installed, env=env, check=True)


def main():
    profiles = registered_profiles()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "prepare", "run", "smoke", "score"))
    parser.add_argument("--bench", required=True, choices=(*profiles, "all"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--structure-only", action="store_true")
    args, extra = parser.parse_known_args()
    if extra and extra[0] != "--":
        parser.error("Pass extra runner arguments after --")
    args.extra = extra[1:]
    if args.action not in {"check", "prepare"} and args.bench == "all":
        parser.error("Select one benchmark for execution")
    try:
        process(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
