from __future__ import annotations

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from scripts import build_submission
from scripts.flower_classes import CLASS_NAMES, NUM_CLASSES, validate_class_config
from scripts.prepare_dataset import _ensure_metadata_rows, choose_group_splits, split_source, validate_source


class DatasetFixture:
    def __init__(self, root: Path, groups: int = 10):
        self.source = root / "source"
        self.images = self.source / "images"
        self.labels = self.source / "labels"
        self.images.mkdir(parents=True)
        self.labels.mkdir()
        rows = []
        for group_index in range(groups):
            for class_id, class_name in enumerate(CLASS_NAMES):
                name = f"g{group_index:02d}_c{class_id}.jpg"
                (self.images / name).write_bytes(f"image-{group_index}-{class_id}".encode())
                (self.labels / f"{Path(name).stem}.txt").write_text(
                    f"{class_id} 0.5 0.5 0.4 0.4\n", encoding="utf-8"
                )
                rows.append({"image": name, "capture_group": f"burst-{group_index:02d}", "collector": "m01"})
        with (self.source / "metadata.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["image", "capture_group", "collector"])
            writer.writeheader()
            writer.writerows(rows)


class PrepareDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fixture = DatasetFixture(self.root)

    def test_class_map_is_strict_and_ordered(self):
        config = {"nc": NUM_CLASSES, "names": list(CLASS_NAMES)}
        self.assertEqual(validate_class_config(config), list(CLASS_NAMES))
        with self.assertRaisesRegex(ValueError, "expects 5 classes"):
            validate_class_config({"nc": 1, "names": ["flower"]})
        with self.assertRaisesRegex(ValueError, "must use this order"):
            validate_class_config({"nc": 5, "names": list(reversed(CLASS_NAMES))})

    def test_group_split_is_deterministic_balanced_and_complete(self):
        images, metadata, image_classes = validate_source(self.fixture.source, 50)
        first = choose_group_splits(images, metadata, image_classes, seed=42)
        second = choose_group_splits(images, metadata, image_classes, seed=42)
        self.assertEqual(first, second)

        split_groups = defaultdict(set)
        split_images = Counter()
        split_classes = {split: Counter() for split in ("train", "val", "test")}
        for image in images:
            split = first[image.name]
            split_groups[split].add(metadata[image.name]["capture_group"])
            split_images[split] += 1
            split_classes[split].update(image_classes[image.name])
        self.assertEqual(sum(split_images.values()), 50)
        self.assertEqual(sorted(split_images.values()), [5, 10, 35])
        all_groups = set().union(*split_groups.values())
        self.assertEqual(sum(map(len, split_groups.values())), len(all_groups))
        for split in split_classes:
            self.assertEqual(set(split_classes[split]), set(range(NUM_CLASSES)))

    def test_split_writes_yolo_layout_and_matching_class_map(self):
        output = self.root / "split"
        split_source(self.fixture.source, output, minimum_images=50, seed=42)
        data = yaml.safe_load((output / "data.yaml").read_text(encoding="utf-8"))
        self.assertEqual(data["nc"], NUM_CLASSES)
        self.assertEqual(data["names"], list(CLASS_NAMES))
        with (output / "split_manifest.csv").open(encoding="utf-8") as stream:
            manifest = list(csv.DictReader(stream))
        self.assertEqual(len(manifest), 50)
        for split in ("train", "val", "test"):
            self.assertTrue((output / "images" / split).is_dir())
            self.assertTrue((output / "labels" / split).is_dir())
            self.assertEqual(len(list((output / "images" / split).iterdir())), len(list((output / "labels" / split).iterdir())))

    def test_metadata_adds_species_hints_without_overwriting_existing_values(self):
        metadata_path = self.fixture.source / "metadata.csv"
        with metadata_path.open("r", newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
            fields = list(rows[0])
        fields.append("source_species")
        rows[0]["collector"] = "member-1"
        rows[0]["source_species"] = ""
        rows[1]["source_species"] = "Marigold"
        with metadata_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

        _ensure_metadata_rows(self.fixture.source, [
            {"image": "g00_c0.jpg", "original_path": "Rose/IMG_0001.HEIC"},
            {"image": "g00_c1.jpg", "original_path": "Rose/IMG_0002.HEIC"},
            {"image": "new.jpg", "original_path": "Ixora_coccinea/IMG_0003.HEIC"},
        ])

        with metadata_path.open("r", newline="", encoding="utf-8") as stream:
            updated = {row["image"]: row for row in csv.DictReader(stream)}
        self.assertEqual(updated["g00_c0.jpg"]["source_species"], "Rose")
        self.assertEqual(updated["g00_c0.jpg"]["collector"], "member-1")
        self.assertEqual(updated["g00_c1.jpg"]["source_species"], "Marigold")
        self.assertEqual(updated["new.jpg"]["source_species"], "Ixora_coccinea")

    def test_validation_rejects_blank_capture_group(self):
        metadata_path = self.fixture.source / "metadata.csv"
        with metadata_path.open("r", newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
            fields = list(rows[0])
        rows[0]["capture_group"] = ""
        with metadata_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "Every metadata row needs a filename and capture_group"):
            validate_source(self.fixture.source, 50)

    def test_validation_rejects_missing_labels_metadata_and_class_coverage(self):
        (self.fixture.labels / "g00_c0.txt").unlink()
        with self.assertRaisesRegex(ValueError, "Missing label file"):
            validate_source(self.fixture.source, 50)

        (self.fixture.labels / "g00_c0.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
        with (self.fixture.source / "metadata.csv").open("r", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        with (self.fixture.source / "metadata.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["image", "capture_group", "collector"])
            writer.writeheader()
            writer.writerows(rows[1:])
        with self.assertRaisesRegex(ValueError, "metadata.csv mismatch"):
            validate_source(self.fixture.source, 50)

        with (self.fixture.source / "metadata.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["image", "capture_group", "collector"])
            writer.writeheader()
            writer.writerows(rows)

        for group_index in range(2, 10):
            (self.fixture.labels / f"g{group_index:02d}_c4.txt").write_text(
                "0 0.5 0.5 0.4 0.4\n", encoding="utf-8"
            )
        # Too few capture groups is a warning now; the split falls back to image level.
        with redirect_stderr(io.StringIO()) as warning:
            validate_source(self.fixture.source, 50)
        self.assertIn("Crown-of-thorns appears in 2 capture groups", warning.getvalue())

    def test_validation_rejects_invalid_class_or_box_and_duplicate_images(self):
        label = self.fixture.labels / "g00_c0.txt"
        label.write_text("5 0.5 0.5 0.4 0.4\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "class ID must be an integer"):
            validate_source(self.fixture.source, 50)

        label.write_text("0 0.9 0.5 0.4 0.4\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "box extends outside"):
            validate_source(self.fixture.source, 50)

        label.write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
        (self.fixture.images / "g00_c1.jpg").write_bytes((self.fixture.images / "g00_c0.jpg").read_bytes())
        with self.assertRaisesRegex(ValueError, "Duplicate image content"):
            validate_source(self.fixture.source, 50)

    def test_split_falls_back_to_image_level_when_groups_are_insufficient(self):
        source = self.root / "sparse"
        images, labels = source / "images", source / "labels"
        images.mkdir(parents=True)
        labels.mkdir()
        rows = []
        # No capture group holds all five classes, so a group-aware split is impossible.
        layout = {0: [0, 1], 1: [0, 1], 2: [2], 3: [2], 4: [3]}
        for class_id, groups in layout.items():
            for group in groups:
                for copy_index in range(6):
                    name = f"g{group}_c{class_id}_{copy_index}.jpg"
                    (images / name).write_bytes(f"{group}-{class_id}-{copy_index}".encode())
                    (labels / f"{Path(name).stem}.txt").write_text(
                        f"{class_id} 0.5 0.5 0.4 0.4\n", encoding="utf-8"
                    )
                    rows.append({"image": name, "capture_group": f"burst-{group:02d}", "collector": "m01"})
        with (source / "metadata.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["image", "capture_group", "collector"])
            writer.writeheader()
            writer.writerows(rows)

        output = self.root / "sparse-split"
        with redirect_stderr(io.StringIO()):
            split_source(source, output, minimum_images=len(rows), seed=42)
        with (output / "split_manifest.csv").open("r", newline="", encoding="utf-8") as stream:
            manifest = list(csv.DictReader(stream))
        self.assertEqual({row["split_strategy"] for row in manifest}, {"image_level_seed42"})
        config = yaml.safe_load((output / "data.yaml").read_text(encoding="utf-8"))
        self.assertEqual(config["nc"], NUM_CLASSES)
        for split in ("train", "val", "test"):
            self.assertTrue(list((output / "images" / split).glob("*.jpg")))

    def test_split_refuses_existing_output(self):
        output = self.root / "split"
        output.mkdir()
        (output / "keep.txt").write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "already contains files"):
            split_source(self.fixture.source, output, minimum_images=50, seed=42)
        self.assertEqual((output / "keep.txt").read_text(encoding="utf-8"), "keep")


class SubmissionBuilderTests(unittest.TestCase):
    def make_table(self):
        return {
            (family, epoch): {
                "classes": "5",
                "trainable_parameters": "12345",
                "precision": "0.5",
                "recall": "0.5",
                "f1": "0.5",
                "map50": "0.5",
                "map50_95": "0.4",
            }
            for family in build_submission.FAMILIES
            for epoch in build_submission.EPOCHS
        }

    def test_results_builder_accepts_five_and_rejects_wrong_class_count(self):
        table = self.make_table()
        self.assertEqual(build_submission.check_complete(table), [])
        self.assertTrue(any(" & 5 & " in row for row in build_submission.tex_rows(table)))
        table[("YOLOv8", 15)]["classes"] = "1"
        self.assertTrue(any("expected 5" in issue for issue in build_submission.check_complete(table)))


if __name__ == "__main__":
    unittest.main()
