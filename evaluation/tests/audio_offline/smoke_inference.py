import json
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
import wave

from transformers import AutoModel, Qwen3ForCausalLM

from audio_eval.benchmarks import TASKS
import audio_eval.inference as inference


with TemporaryDirectory() as directory:
    root = Path(directory)
    # Exercise merged checkpoint discovery and validation without real weights.
    checkpoint = root / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"model_type": "venus_omni"}))
    shard = "model.safetensors"
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"thinker.llm.weight": shard, "talker.weight": shard}
    }))
    (checkpoint / shard).touch()
    with wave.open(str(root / "example.wav"), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0" * 3200)
    annotations = root / "example.jsonl"
    annotations.write_text(json.dumps({"WavPath": "example.wav", "prompt": "Describe this clip."}) + "\n")
    with (
        patch.object(inference.torch.cuda, "is_available", return_value=True),
        patch.object(inference, "patch_transformers_cache_seen_tokens"),
        patch.object(inference, "patch_minicpm_whisper_encoder"),
        patch.object(AutoModel, "from_pretrained") as load_checkpoint,
        patch.object(inference, "AutoTokenizer", MagicMock()),
    ):
        loaded = load_checkpoint.return_value
        loaded.eval.return_value = loaded
        loaded.thinker.llm = MagicMock(spec=Qwen3ForCausalLM)
        model = loaded.thinker.eval.return_value.to.return_value
        model.chat.return_value = ["mock"]
        for task in TASKS:
            command = shlex.split(subprocess.check_output(
                [sys.executable, "-m", "audio_eval", "run", "--bench", task,
                 "--dry-run", "--limit", "1",
                 "--model_path", str(root), "--data_file", str(annotations), "--output_dir", str(root)],
                text=True,
            ))
            assert command[1:3] == ["-m", "audio_eval.inference"]
            with patch.object(sys, "argv", command[2:]):
                inference.main()
                assert load_checkpoint.call_args.args == (str(checkpoint.resolve()),)
                assert load_checkpoint.call_args.kwargs["skip_talker"] is True
                audio, prompt = model.chat.call_args.kwargs["msgs"][0][-1]["content"]
                assert len(audio) == 1600 and prompt == "Describe this clip."
                output = Path(command[command.index("--output") + 1])
                assert output.parent.name == task
                assert json.loads(output.read_text())["prediction"] == "mock"
                assert json.loads(output.with_suffix(".metadata.json").read_text())["total_input_rows"] == 1
                inference.main()
        assert load_checkpoint.call_count == len(TASKS)
        assert model.chat.call_count == len(TASKS)
    print(f"PASS: {len(TASKS)} tasks, synthetic audio loading, single-GPU mock inference and resume")
