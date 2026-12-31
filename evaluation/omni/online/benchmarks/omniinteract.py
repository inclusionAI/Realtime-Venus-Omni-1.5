"""Online evaluation profiles for omniinteract."""

PROFILES = {
    "omniinteract": {
        "source": "omniinteract",
        "workspace_paths": {
            "work_path_012": "runtime",
            "work_path_013": "infer",
            "work_path_015": "aligner",
            "work_path_016": "score-",
        },
        "copies": {
            "code/venus_kimi.py": "omni/venus_kimi.py",
            "code/venus_thinker.py": "model/venus_model/thinker.py",
            "code/venus_whisper.py": "model/venus_model/whisper.py",
            "code/venus_merged.py": "model/venus_model/merged.py",
            "code/venus_talker.py": "model/venus_model/talker.py",
        },
        "score_only_bindings": (
            "path_013",
            "work_path_015",
            "work_path_016",
        ),
        "run": ["bash", "code/launch.sh"],
        "smoke": ["bash", "code/launch.sh", "--smoke"],
        "score": ["bash", "code/score.sh"],
    },
}
