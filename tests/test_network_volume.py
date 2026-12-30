import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))
sys.path.insert(0, _REPO_ROOT)
import handler
import network_volume

MAPPING_FILE = os.path.join(_REPO_ROOT, "src", "extra_model_paths.yaml")


class TestNetworkVolume(unittest.TestCase):
    def test_folders_named_in_handler_errors_are_mapped(self):
        with open(MAPPING_FILE) as f:
            mapping = f.read()
        for model_type, _ in handler.MODEL_LOADER_NODES.values():
            self.assertIn(f" models/{model_type}/\n", mapping)

    def test_diagnostics_report_models_and_unmapped_folders(self):
        with tempfile.TemporaryDirectory() as volume:
            for path in (
                "diffusion_models/sub/model.safetensors",
                "vae/notes.txt",
                "lora/misplaced.safetensors",
            ):
                file_path = os.path.join(volume, "models", path)
                os.makedirs(os.path.dirname(file_path))
                open(file_path, "w").close()
            os.makedirs(os.path.join(volume, "shared"))
            open(os.path.join(volume, "shared", "linked.ckpt"), "w").close()
            os.symlink(
                os.path.join(volume, "shared"), os.path.join(volume, "models", "vae", "link")
            )
            os.symlink("/missing", os.path.join(volume, "models", "vae", "broken.pt"))

            out = io.StringIO()
            with patch.object(network_volume, "NETWORK_VOLUME", volume), patch.object(
                network_volume, "EXTRA_MODEL_PATHS_FILE", MAPPING_FILE
            ), redirect_stdout(out):
                network_volume.run_network_volume_diagnostics()

        report = out.getvalue()
        self.assertIn("sub/model.safetensors (0.0 B)", report)
        self.assertIn("notes.txt (⚠️ not a model file extension)", report)
        self.assertIn("link/linked.ckpt (0.0 B)", report)
        self.assertIn("broken.pt (⚠️ No such file or directory)", report)
        self.assertIn("lora/: ⚠️ not listed in [1]", report)
        self.assertNotIn("misplaced.safetensors", report)
        self.assertIn("✓ Models found", report)

    @patch("handler.run_network_volume_diagnostics", side_effect=OSError("boom"))
    @patch("handler.is_network_volume_debug_enabled", return_value=True)
    def test_failing_diagnostics_do_not_fail_the_job(self, mock_enabled, mock_run):
        result = handler.handler({"id": "job-1", "input": None})
        self.assertEqual(result, {"error": "Please provide input"})


if __name__ == "__main__":
    unittest.main()
