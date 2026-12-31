"""Online evaluation profile for ViSpeak."""

INTERACTION = "omni/online/runners/interactionbench"

PROFILES = {
    "vispeak": {
        "source": "vispeak",
        "binding_defaults": {
            "run_name_039": "venus_",
            "run_name_050": "venus_vispeak",
            # OneStreamer Eval scoring modules at 9e31b7229999af7c053e8b5c7171203c7421ee6e.
            "sha256_104": "65b7e0842e4d0eadd06cb4be42a1e04b9287c59b3388e578c6e2710b6aec360a",
            "sha256_105": "a0bf7a4db8bafcc6922e0d8c9fb7e88bf05f6c22a2b9c80a13be57e97ca8a8cd",
        },
        "workspace_paths": {"work_path_005": "cache-"},
        "copies": {
            "code/venus_kimi.py": "omni/venus_kimi.py",
            "code/venus_cache.py": "omni/online/runners/omniinteract/code/venus_cache.py",
            "code/venus_merged.py": "model/venus_model/merged.py",
            "code/venus_thinker.py": "model/venus_model/thinker.py",
            "code/venus_interaction.py": "model/venus_model/interaction.py",
            "code/venus_stream.py": f"{INTERACTION}/code/venus_stream.py",
            **{
                f"dependencies/runner/{name}": f"{INTERACTION}/dependencies/runner/{name}"
                for name in (
                    "interaction_protocol.py", "native_text_history_window.py", "venus_system_prompt.txt",
                    "native_utterances.py", "runtime/adapters/minicpmo45_av.py",
                    "runtime/adapters/native_duplex_session_state.py",
                )
            },
        },
        "score_only_bindings": (
            "sha256_104",
            "sha256_105",
        ),
        "run": ["bash", "code/infer.sh"],
        "smoke": ["bash", "code/infer.sh", "--smoke"],
        "score": ["bash", "code/judge.sh"],
    },
}
