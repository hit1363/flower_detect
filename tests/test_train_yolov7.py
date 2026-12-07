import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from scripts.train_yolov7 import (
        NEW_CACHE_SAVE,
        NEW_SAVE_BRANCH,
        NEW_WANDB_IMPORT,
        OLD_CACHE_SAVE,
        OLD_SAVE_BRANCH,
        OLD_WANDB_IMPORT,
        patch_dataset_cache,
        patch_epoch_saves,
        patch_numpy_compat,
        patch_wandb_disabled,
        run_training,
    )
except ImportError:
    from train_yolov7 import (
        NEW_CACHE_SAVE,
        NEW_SAVE_BRANCH,
        NEW_WANDB_IMPORT,
        OLD_CACHE_SAVE,
        OLD_SAVE_BRANCH,
        OLD_WANDB_IMPORT,
        patch_dataset_cache,
        patch_epoch_saves,
        patch_numpy_compat,
        patch_wandb_disabled,
        run_training,
    )


class UpstreamPatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_numpy_shim_is_added_once(self):
        metrics = self.dir / "metrics.py"
        metrics.write_text("import numpy as np\n", encoding="utf-8")
        patch_numpy_compat(metrics)
        patch_numpy_compat(metrics)
        text = metrics.read_text(encoding="utf-8")
        self.assertEqual(text.count("np.trapz = "), 1)
        self.assertIn("np.trapezoid", text)
        import numpy

        self.assertTrue(hasattr(numpy, "trapz"), "preflight-loaded numpy needs the shim too")

    def test_epoch_save_patch_replaces_the_upstream_anchor(self):
        train = self.dir / "train.py"
        train.write_text(f"if False:\n    pass\n{OLD_SAVE_BRANCH}\n", encoding="utf-8")
        patch_epoch_saves(train)
        self.assertIn(NEW_SAVE_BRANCH, train.read_text(encoding="utf-8"))

    def test_epoch_save_patch_rejects_a_changed_upstream(self):
        train = self.dir / "train.py"
        train.write_text("print('upstream changed')\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            patch_epoch_saves(train)

    def test_dataset_cache_patch_survives_a_read_only_dataset(self):
        # Kaggle mounts the dataset read-only, so upstream's unconditional torch.save crashes after the scan.
        datasets = self.dir / "datasets.py"
        datasets.write_text(f"def cache_labels(self):\n{OLD_CACHE_SAVE}", encoding="utf-8")
        patch_dataset_cache(datasets)
        patch_dataset_cache(datasets)
        patch_dataset_cache(datasets)
        text = datasets.read_text(encoding="utf-8")
        self.assertEqual(text.count(NEW_CACHE_SAVE), 1)
        compile(text, "datasets.py", "exec")

    def test_dataset_cache_patch_rejects_a_changed_upstream(self):
        datasets = self.dir / "datasets.py"
        datasets.write_text("print('upstream changed')\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            patch_dataset_cache(datasets)

    def test_wandb_patch_neuters_the_guards_in_disabled_mode(self):
        # Disabled mode leaves wandb importable, so upstream still builds runs and image logs.
        wandb_utils = self.dir / "wandb_utils.py"
        wandb_utils.write_text(OLD_WANDB_IMPORT, encoding="utf-8")
        patch_wandb_disabled(wandb_utils)
        patch_wandb_disabled(wandb_utils)
        text = wandb_utils.read_text(encoding="utf-8")
        self.assertEqual(text.count(NEW_WANDB_IMPORT), 1)
        compile(text, "wandb_utils.py", "exec")
        with mock.patch.dict(sys.modules, {"wandb": mock.MagicMock()}):
            with mock.patch.dict(os.environ, {"WANDB_MODE": "disabled"}):
                namespace = {}
                exec(text, namespace)
                self.assertIsNone(namespace["wandb"])

    def test_wandb_patch_rejects_a_changed_upstream(self):
        wandb_utils = self.dir / "wandb_utils.py"
        wandb_utils.write_text("print('upstream changed')\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            patch_wandb_disabled(wandb_utils)


class RunTrainingTests(unittest.TestCase):
    def test_child_runs_with_wandb_disabled(self):
        # Cloud runtimes preinstall wandb; upstream's trainer then insists on an API key.
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "child.log"
            code = "import os; print(os.environ['WANDB_MODE'])"
            self.assertEqual(run_training([sys.executable, "-c", code], Path(tmp), log), 0)
            self.assertEqual(log.read_text(encoding="utf-8").strip(), "disabled")


if __name__ == "__main__":
    unittest.main()
