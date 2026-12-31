"""Online evaluation profiles for openmmi."""

PROFILES = {
    "openmmi": {
        "source": "openmmi",
        "binding_defaults": {"run_name_033": "omnimmi_venus"},
        "workspace_paths": {"work_path_005": "cache-"},
        "copies": {
            "code/venus_merged.py": "model/venus_model/merged.py",
            "code/venus_thinker.py": "model/venus_model/thinker.py",
            "code/venus_cache.py": "omni/online/runners/omniinteract/code/venus_cache.py",
        },
        "defaults": {
            "omnimmi_system_prompt": "../interactionbench/dependencies/runner/venus_system_prompt.txt",
        },
        "run": ["bash", "code/launch"],
        "smoke": ["bash", "code/launch", "--smoke"],
        "score": ["bash", "code/finish.sh"],
    },
}
