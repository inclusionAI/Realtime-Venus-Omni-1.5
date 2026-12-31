"""Online evaluation profiles for audio/fdb_v1.5."""

PROFILES = {
    "audio/fdb_v1.5": {
        "source": "fdb_v1.5",
        "options": ["length_penalty", "post_silence_seconds", "frame_ms", "listen_prob_scale"],
        "templates": ["launch.py"],
        "defaults": {"audio_fdb_reference_audio": "code/backend/assets/ref_audio/HT_ref_audio.wav"},
        "copies": {"venus_thinker.py": "model/venus_model/thinker.py"},
        "run": ["{python}", "launch.py", "run", "--output-dir", "{output}"],
        "smoke": ["{python}", "launch.py", "smoke", "--output-dir", "{output}"],
        "path_options": {"score_config": "fdb-v1.5.score.local.json"},
        "score": ["{python}", "score.py", "--data-root", "{audio_fdb_data_root}",
                  "--output-dir", "{output}", "--config", "{score_config}"],
    },
}
