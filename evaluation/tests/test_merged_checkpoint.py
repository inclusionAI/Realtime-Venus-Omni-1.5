"""Check the two merged checkpoint layouts and the native Duplex call order."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from venus_model.merged import (
    init_merged_duplex, load_merged_checkpoint, merged_manifest, merged_weight_map,
)
from venus_model.talker import talker_reference


class MergedCheckpointTest(unittest.TestCase):
    def test_talker_reference_uses_the_checkpoint_ht_recording(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "assets" / "reference"
            folder.mkdir(parents=True)
            (folder / "another.wav").write_bytes(b"another")
            with self.assertRaisesRegex(FileNotFoundError, "HT_ref_audio"):
                talker_reference(root)

            reference = folder / "HT_ref_audio.wav"
            reference.write_bytes(b"speaker")
            self.assertEqual(talker_reference(root), reference)

    def test_manifest_accepts_single_file_and_shards_in_one_checkpoint(self):
        with TemporaryDirectory() as directory:
            parent = Path(directory)
            root = parent / "ckpt"
            root.mkdir()
            tensors = {"thinker.weight": {}, "talker.weight": {}}
            files = {
                "config.json": {"model_type": "venus_omni"},
                "weights.json": {"tensors": tensors},
                "assets.json": {},
                "modeling_venus_omni.py": {},
                "modeling_thinker.py": {},
                "modeling_talker.py": {},
                "tokenizer_config.json": {},
                "added_tokens.json": {},
            }
            for name, value in files.items():
                (root / name).write_text(json.dumps(value))
            single = root / "model.safetensors"
            single.write_bytes(b"single")
            self.assertEqual(merged_manifest(parent)["shards"], {"model.safetensors": 6})
            self.assertEqual(merged_weight_map(root), dict.fromkeys(tensors, "model.safetensors"))

            single.unlink()
            mapping = dict(zip(tensors, ("part-a.safetensors", "part-b.safetensors")))
            for name in mapping.values():
                (root / name).write_bytes(b"shard")
            index = root / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": mapping}))
            manifest = merged_manifest(parent)
            self.assertEqual(set(manifest["shards"]), set(mapping.values()))
            self.assertEqual(Path(manifest["checkpoint"]), root.resolve())
            self.assertIn(index.name, manifest["checkpoint_files"])

    def test_hf_snapshot_needs_only_the_shard_index(self):
        with TemporaryDirectory() as directory:
            parent = Path(directory)
            root = parent / "Realtime-Venus-Omni-1.5"
            root.mkdir()
            (root / "config.json").write_text('{"model_type": "venus_omni"}')
            mapping = {"thinker.weight": "part-a.safetensors", "talker.weight": "part-b.safetensors"}
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
            for name in mapping.values():
                (root / name).write_bytes(b"shard")
            manifest = merged_manifest(parent)
            self.assertEqual(manifest["checkpoint"], str(root.resolve()))
            self.assertEqual(manifest["shards"], dict.fromkeys(mapping.values(), 5))
            self.assertNotIn("weights.json", manifest["checkpoint_files"])
            self.assertNotIn("assets.json", manifest["checkpoint_files"])
            (root / "modeling_venus_omni.py").write_text("# Updated model code\n")
            self.assertNotEqual(merged_manifest(parent)["checkpoint_sha256"], manifest["checkpoint_sha256"])

    def test_talker_switch_depends_on_loader_support(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text('{"model_type": "venus_omni"}')
            mapping = dict.fromkeys(("thinker.weight", "talker.weight"), "model.safetensors")
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
            (root / "model.safetensors").touch()
            fake = SimpleNamespace(
                thinker=SimpleNamespace(config=SimpleNamespace()),
                talker=object(), generation_config=object(), eval=lambda: fake,
            )
            transformers = SimpleNamespace(AutoModel=SimpleNamespace(from_pretrained=Mock()))
            with patch.dict(sys.modules, {"transformers": transformers}), \
                    patch("venus_model.merged.require_transformers"), \
                    patch("venus_model.merged.load_thinker", return_value=fake) as loader:
                self.assertIsNone(load_merged_checkpoint(root, with_talker=False).talker)
                self.assertTrue(loader.call_args.kwargs["skip_talker"])
                (root / "weights.json").write_text('{"tensors": {}}')
                loader.reset_mock()
                loader.side_effect = [TypeError("unexpected keyword argument 'skip_talker'"), fake]
                load_merged_checkpoint(root, with_talker=False)
                self.assertEqual(loader.call_count, 2)
                self.assertNotIn("skip_talker", loader.call_args.kwargs)
                self.assertEqual(fake.thinker.config.name_or_path, str(root.resolve()))
                self.assertIs(fake.thinker.generation_config, fake.generation_config)

    def test_duplex_prefills_text_after_media_and_finalizes(self):
        calls = []
        native = SimpleNamespace(
            prepare=Mock(side_effect=lambda prefix, suffix: prefix + suffix),
            tokenizer=SimpleNamespace(encode=lambda *_args, **_kwargs: [41, 42]),
            decoder=SimpleNamespace(
                embed_tokens=lambda tokens: tokens,
                feed=lambda tokens, **kwargs: (calls.append(("text", tokens)) or "text logits", None),
            ),
            _current_unit_prefill_tokens=[1, ("audio", 5)],
            needs_finalize=False,
        )

        def prefill(**_kwargs):
            calls.append(("media",))
            return {"success": True}

        def generate(**_kwargs):
            calls.append(("generate", native.pending_logits))
            native.needs_finalize = True
            return {"is_listen": True}

        def finalize():
            calls.append(("finalize",))
            native.needs_finalize = False

        native.streaming_prefill = prefill
        native.streaming_generate = generate
        native.finalize_unit = finalize
        thinker = SimpleNamespace(duplex=native, init_unified=Mock(), set_mode=Mock())
        duplex = init_merged_duplex(SimpleNamespace(thinker=thinker, duplex_mode="duplex"), chunk_ms=500)
        self.assertEqual(duplex.prepare(prefix_system_prompt="Hello"), "<|im_start|>system\nHello<|im_end|>")
        duplex.streaming_prefill(audio_waveform=[0.1], text_list=["Question"])
        self.assertEqual(duplex.streaming_generate(), {"is_listen": True})
        self.assertEqual(calls, [("media",), ("text", [41, 42]), ("generate", "text logits"), ("finalize",)])
        self.assertEqual(duplex._current_unit_prefill_tokens, [1, ("audio", 5), 41, 42])

        calls.clear()
        native.unit_token_id = 1
        native.prefill_schema_tokens = []
        native.is_session_stop_set = lambda: False
        native.decoder.register_unit_start = Mock()
        native.decoder.embed_token = lambda token: [token]
        duplex.streaming_prefill(text_list=["Question only"])
        self.assertEqual(native.current_mode, "TEXT")
        self.assertEqual(native.prefill_schema_tokens, [[1, 41, 42]])
        self.assertEqual(calls, [("text", [1]), ("text", [41, 42])])
        native.decoder.register_unit_start.assert_called_once()


if __name__ == "__main__":
    unittest.main()
