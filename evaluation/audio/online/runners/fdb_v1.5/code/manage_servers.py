"""Manage one local duplex server without touching unrelated processes."""

import fcntl
import hashlib
import tempfile
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from urllib.request import ProxyHandler, build_opener

HERE = Path(__file__).resolve().parent
BACKEND = HERE / "backend"
HTTP = build_opener(ProxyHandler({}))


def ready(port):
    try:
        with HTTP.open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return json.load(r).get("status") == "ready"
    except (OSError, ValueError):
        return False


def stop(children):
    for proc in children:
        if proc.poll() is None:
            proc.terminate()
    deadline = time.monotonic() + 20
    for proc in children:
        try:
            proc.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def supervise(mode, argv):
    from venus_model.merged import checkpoint_directory, merged_manifest

    model = checkpoint_directory(os.environ["MODEL_PATH"])
    manifest = merged_manifest(model)
    gpu = os.environ["GPU_ID"]
    port = int(os.environ["BASE_PORT"])
    timeout = int(os.environ["READY_TIMEOUT"])
    if not gpu.isdecimal():
        raise SystemExit("GPU_ID must be one GPU index")
    if not 1 <= port <= 65535 or timeout < 1:
        raise SystemExit("Invalid BASE_PORT or READY_TIMEOUT")
    config = json.loads((BACKEND / "config.json").read_text())
    model_config = config["model"]
    if model_config["minicpmo_audio_chunk_seconds"] != 0.5:
        raise SystemExit("Expected 500 ms audio packets")
    required = [
        model / "config.json",
        BACKEND / config["audio"]["ref_audio_path"],
        BACKEND / "py_backend/server.py",
    ]
    for name in ("model.safetensors", "pytorch_model.bin"):
        if (model / name).is_file():
            break
        index = model / (name + ".index.json")
        if index.is_file():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if not shards:
                raise SystemExit(f"Empty weight index: {index}")
            required.extend(model / shard for shard in sorted(shards))
            break
    else:
        raise SystemExit(f"Missing full model weights: {model}")
    for path in required:
        if not path.is_file():
            raise SystemExit(f"Missing file: {path}")
    if mode == "--server-only" and argv:
        raise SystemExit("Use environment variables for --server-only")
    client = [sys.executable, "-Bu", str(HERE / "evaluate_fdb_v1_5.py"), *argv]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(
            None, [env.get("VENUS_RUNTIME_PATH"), str(BACKEND), str(HERE.parent), str(HERE.parent / ".runtime"), env.get("PYTHONPATH")]
        )
    )
    env.update(
        USE_TF="0",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    if any(env.get(k, "1") != "1" for k in ("WORLD_SIZE", "LOCAL_WORLD_SIZE")):
        raise SystemExit("Start a single inference process")
    for key in ("WORLD_SIZE", "LOCAL_RANK", "RANK"):
        env.pop(key, None)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    client_env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        FDB_LOCAL_PORT=str(port),
        FDB_LOCAL_MODEL=hashlib.sha256(
            json.dumps([manifest, model_config], sort_keys=True).encode()
        ).hexdigest(),
    )
    print(f"[server] GPU={gpu}, port={port}")
    if mode == "--with-server":
        check = "--check" in argv or "--dry-run" in argv
        subprocess.run(
            client + ([] if check else ["--check"]), env=client_env, check=True
        )
        if check:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    "from py_backend.server import app; from core.processors.unified import UnifiedProcessor; "
                    "from MiniCPMO45.modeling_minicpmo_unified import MiniCPMO; from stepaudio2 import Token2wav; print('Backend imports OK')",
                ],
                cwd=BACKEND,
                env=env,
                check=True,
            )
            return 0
    cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    logdir = (
        Path(os.getenv("LOG_DIR") or cache / "fdb_v1.5" / "logs").expanduser().resolve()
    )
    logdir.mkdir(parents=True, exist_ok=True)

    def shutdown(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, shutdown)
    with ExitStack() as stack:
        lock = stack.enter_context(
            open(Path(tempfile.gettempdir()) / f"fdb15-{os.getuid()}-{port}.lock", "a")
        )
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
        except OSError as exc:
            raise SystemExit(f"Cannot reserve port {port}: {exc}") from exc
        log = logdir / f"backend-gpu{gpu}-{port}.log"
        cmd = [
            sys.executable,
            "-Bu",
            "py_backend/server.py",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--model-path",
            str(model),
        ]
        with log.open("a") as f:
            proc = subprocess.Popen(
                cmd,
                cwd=BACKEND,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        stack.callback(stop, [proc])
        print(f"[server] pid={proc.pid} log={log.name}")

        def monitor():
            if proc.poll() is not None:
                raise SystemExit(f"Backend exited ({proc.returncode}). Check {log}")

        deadline = time.monotonic() + timeout
        while True:
            monitor()
            if ready(port):
                break
            if time.monotonic() > deadline:
                raise SystemExit(f"Startup timed out. Check {logdir}")
            time.sleep(2)
        print("[server] backend ready")
        if mode == "--server-only":
            while True:
                monitor()
                time.sleep(2)
        job = subprocess.Popen(client, env=client_env, start_new_session=True)
        stack.callback(stop, [job])
        while job.poll() is None:
            monitor()
            time.sleep(0.5)
        return job.returncode


if __name__ == "__main__":
    raise SystemExit(supervise(sys.argv[1], sys.argv[2:]))
