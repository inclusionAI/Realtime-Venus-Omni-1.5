"""Online evaluation profiles for memory/omnivideobench."""

PROFILES = {
    "memory/omnivideobench": {
        "source_root": "memory",
        "source": "omnivideobench",
        "copies": {
            "code/venus_cache.py": "omni/online/runners/omniinteract/code/venus_cache.py",
            "code/venus_merged.py": "model/venus_model/merged.py",
            "code/turn_eos.py": "omni/online/memory/turn_eos.py",
            "code/venus_thinker.py": "model/venus_model/thinker.py",
        },
        "run": ["{python}", "code/run_logits.py", "--output", "{output}"],
        "smoke": ["{python}", "code/run_logits.py", "--output", "{output}", "--smoke-only"],
        "score": ["{python}", "code/score_logits.py", "{output}/logits"],
    },
}
