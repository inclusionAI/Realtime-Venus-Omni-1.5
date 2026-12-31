"""Online evaluation profiles for Omni-Life text and speech."""

INTERACTION = "omni/online/runners/interactionbench"

PROFILES = {
    f"omni-life/{mode}": {
        "source": "omni-life",
        "binding_defaults": {
            ("run_name_020" if mode == "speech" else "run_name_022"): f"venus_omnilife_{mode}",
        },
        "workspace_paths": {"work_path_005": "cache-"},
        "copies": {
            "dependencies/duplex_eval/venus_kimi.py": "omni/venus_kimi.py",
            f"{mode}/venus_cache.py": "omni/online/runners/omniinteract/code/venus_cache.py",
            f"{mode}/venus_merged.py": "model/venus_model/merged.py",
            f"{mode}/venus_thinker.py": "model/venus_model/thinker.py",
            f"{mode}/venus_whisper.py": "model/venus_model/whisper.py",
            f"{mode}/venus_interaction.py": "model/venus_model/interaction.py",
            f"{mode}/venus_stream.py": f"{INTERACTION}/code/venus_stream.py",
            **{
                f"dependencies/runner/{name}": f"{INTERACTION}/dependencies/runner/{name}"
                for name in (
                    "interaction_protocol.py", "native_text_history_window.py", "venus_system_prompt.txt",
                    "native_utterances.py", "runtime/adapters/minicpmo45_av.py",
                    "runtime/adapters/native_duplex_session_state.py",
                )
            },
        },
        "optional_bindings": ("sha256_078", "sha256_083"),  # used only when projecting a catalog
        "score_only_bindings": ("sha256_080",),
        "run": ["{python}", f"{mode}/omnilife_native_worker.py", "launch"],
        "smoke": ["{python}", f"{mode}/omnilife_native_worker.py", "smoke"],
        "score": ["{python}", f"{mode}/omnilife_native_worker.py", "score"],
    }
    for mode in ("text", "speech")
}
