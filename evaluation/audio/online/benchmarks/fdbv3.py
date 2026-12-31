"""Public FDB v3 Duplex inference and scoring."""

PROFILES = {
    "fdbv3": {
        "source": "fdbv3",
        "templates": [],
        "run": [
            "{python}", "code/evaluate_native500_kv.py", "--output-dir", "{output}",
            "--model", "{model}", "--audio-root", "{fdbv3_audio_root}",
            "--upstream", "{fdbv3_upstream}", "--backend", "{fdbv3_backend}",
        ],
        "smoke": [
            "{python}", "code/evaluate_native500_kv.py", "--output-dir", "{output}",
            "--model", "{model}", "--audio-root", "{fdbv3_audio_root}",
            "--upstream", "{fdbv3_upstream}", "--backend", "{fdbv3_backend}",
            "--smoke",
        ],
        "score": [
            "{python}", "code/score.py", "--output-dir", "{output}", "--upstream", "{fdbv3_upstream}",
        ],
        "path_options": {
            "fdbv3_audio_root": "data/fdb_v3_data_released",
            "fdbv3_upstream": "data/Full-Duplex-Bench",
        },
        "repo_paths": {"fdbv3_backend": "audio/online/runners/fdb_v1.5/code/backend"},
    },
}
