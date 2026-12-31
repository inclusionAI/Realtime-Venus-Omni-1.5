"""Online evaluation profiles for interactionbench."""

PROFILES = {
    "interactionbench": {
        "source": "interactionbench",
        "copies": {
            "code/venus_kimi.py": "omni/venus_kimi.py",
            "code/venus_cache.py": "omni/online/runners/omniinteract/code/venus_cache.py",
            "code/venus_merged.py": "model/venus_model/merged.py",
            "code/venus_interaction.py": "model/venus_model/interaction.py",
            "code/venus_thinker.py": "model/venus_model/thinker.py",
            "dependencies/runner/venus_interaction.py": "model/venus_model/interaction.py",
            "dependencies/runner/venus_thinker.py": "model/venus_model/thinker.py",
        },
        "optional_bindings": (
            "interaction_media_pts",
            "sha256_065",
        ),
        "score_only_bindings": (
            "sha256_046",
            "sha256_047",
            "sha256_048",
            "sha256_059",
            "sha256_060",
            "sha256_061",
            "sha256_062",
            "sha256_063",
            "sha256_064",
        ),
        "run": ["{python}", "code/run.py", "launch"],
        "smoke": ["{python}", "code/run.py", "smoke"],
        "score": ["{python}", "code/run.py", "score"],
    },
}
