#!/usr/bin/env python3
"""Validate five-species YOLO labels and create a deterministic group split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

try:
    from .flower_classes import CLASS_NAMES, NUM_CLASSES
except ImportError:
    from flower_classes import CLASS_NAMES, NUM_CLASSES


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "dataset" / "Annotated" / "source"
ORIGINALS = ROOT / "dataset" / "Original"
DEFAULT_OUTPUT = ROOT / "dataset" / "Annotated" / "split"
CONVERSION_FIELDS = ["image", "original_path"]
METADATA_FIELDS = ["image", "capture_group", "collector", "captured_at", "location", "lighting", "background", "notes", "source_species"]
IMPORT_SUFFIXES = {".heic", ".jpg", ".jpeg"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")
RATIOS = {"train": 0.70, "val": 0.20, "test": 0.10}
MIN_CAPTURE_GROUPS_PER_CLASS = len(SPLITS)


def fail(message: str) -> None:
    raise ValueError(message)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_metadata(source: Path, images: list[Path]) -> dict[str, dict[str, str]]:
    metadata_path = source / "metadata.csv"
    if not metadata_path.is_file():
        fail(f"Missing metadata file: {metadata_path}")
    with metadata_path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or [])
        if not {"image", "capture_group"}.issubset(columns):
            fail("metadata.csv must contain image and capture_group columns.")
        rows = {}
        for row in reader:
            name = (row.get("image") or "").strip()
            group = (row.get("capture_group") or "").strip()
            if not name or not group:
                fail("Every metadata row needs a filename and capture_group.")
            if Path(name).name != name:
                fail(f"Metadata image values must be filenames, not paths: {name}")
            if name in rows:
                fail(f"Duplicate metadata row for {name}")
            rows[name] = {key: (value or "").strip() for key, value in row.items() if key}
    image_names = {image.name for image in images}
    missing = sorted(image_names - rows.keys())
    extra = sorted(rows.keys() - image_names)
    if missing or extra:
        details = []
        if missing:
            details.append(f"no metadata for {len(missing)} images (first: {missing[0]})")
        if extra:
            details.append(f"{len(extra)} metadata rows do not match an image (first: {extra[0]})")
        fail("metadata.csv mismatch: " + "; ".join(details))
    return rows


def validate_source(
    source: Path, minimum_images: int
) -> tuple[list[Path], dict[str, dict[str, str]], dict[str, Counter[int]]]:
    images_dir = source / "images"
    labels_dir = source / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        fail(f"Expected image and label folders under {source}")
    images = sorted(
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(images) < minimum_images:
        fail(f"Found {len(images)} images; at least {minimum_images} are required.")
    stems: set[str] = set()
    hashes: dict[str, str] = {}
    image_classes: dict[str, Counter[int]] = {}
    for image in images:
        stem = image.stem.lower()
        if stem in stems:
            fail(f"Image basenames must be unique across formats: {image.name}")
        stems.add(stem)
        digest = file_hash(image)
        if digest in hashes:
            fail(f"Duplicate image content: {hashes[digest]} and {image.name}")
        hashes[digest] = image.name
        label = labels_dir / f"{image.stem}.txt"
        if not label.is_file():
            fail(f"Missing label file for {image.name}: {label.name}")
        lines = [line.strip() for line in label.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if not lines:
            fail(f"{image.name} has no flower boxes; this project expects positive images.")
        class_counts: Counter[int] = Counter()
        for line_number, line in enumerate(lines, start=1):
            fields = line.split()
            if len(fields) != 5:
                fail(f"{label.name}:{line_number} must contain class, x_center, y_center, width, height.")
            try:
                class_id = int(fields[0])
            except ValueError:
                fail(f"{label.name}:{line_number} class ID must be an integer from 0 to {NUM_CLASSES - 1}.")
            if str(class_id) != fields[0] or not 0 <= class_id < NUM_CLASSES:
                fail(f"{label.name}:{line_number} class ID must be an integer from 0 to {NUM_CLASSES - 1}.")
            try:
                cx, cy, width, height = map(float, fields[1:])
            except ValueError:
                fail(f"{label.name}:{line_number} contains a non-numeric coordinate.")
            if not all(math.isfinite(value) for value in (cx, cy, width, height)):
                fail(f"{label.name}:{line_number} contains a non-finite coordinate.")
            if width <= 0 or height <= 0 or not (0 <= cx <= 1 and 0 <= cy <= 1 and width <= 1 and height <= 1):
                fail(f"{label.name}:{line_number} coordinates must be normalized and box size positive.")
            if cx - width / 2 < -1e-6 or cy - height / 2 < -1e-6 or cx + width / 2 > 1 + 1e-6 or cy + height / 2 > 1 + 1e-6:
                fail(f"{label.name}:{line_number} box extends outside the image.")
            class_counts[class_id] += 1
        image_classes[image.name] = class_counts
    labels = {path.name for path in labels_dir.glob("*.txt")}
    expected_labels = {f"{image.stem}.txt" for image in images}
    if labels != expected_labels:
        fail("Label folder contains unmatched .txt files or non-image labels.")
    metadata = load_metadata(source, images)
    for class_id, class_name in enumerate(CLASS_NAMES):
        class_groups = {
            metadata[image.name]["capture_group"]
            for image in images
            if image_classes[image.name][class_id]
        }
        if len(class_groups) < MIN_CAPTURE_GROUPS_PER_CLASS:
            print(
                f"WARNING: class {class_name} appears in {len(class_groups)} capture groups; "
                f"{MIN_CAPTURE_GROUPS_PER_CLASS} are needed for a group-aware split, "
                "so the split will fall back to image level.",
                file=sys.stderr,
            )
    return images, metadata, image_classes



def _write_csv_atomically(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows({field: row.get(field, "") or "" for field in fieldnames} for row in rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _conversion_number(filename: str) -> int:
    prefix, suffix = "flower_", ".jpg"
    if not filename.startswith(prefix) or not filename.endswith(suffix):
        fail(f"Invalid converted image name in conversion_manifest.csv: {filename}")
    number_text = filename[len(prefix):-len(suffix)]
    if not number_text.isdigit() or int(number_text) < 1:
        fail(f"Invalid converted image name in conversion_manifest.csv: {filename}")
    number = int(number_text)
    if filename != f"flower_{number:03d}.jpg":
        fail(f"Converted image names must use flower_NNN.jpg format: {filename}")
    return number


def _load_conversion_manifest(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not {"image", "original_path"}.issubset(reader.fieldnames or []):
                fail(f"{path.name} must contain image and original_path columns.")
            rows = list(reader)
    except csv.Error as error:
        fail(f"Could not read {path}: {error}")
    images: set[str] = set()
    originals: set[str] = set()
    for row in rows:
        image = (row.get("image") or "").strip()
        original_path = (row.get("original_path") or "").strip().replace("\\", "/")
        relative = PurePosixPath(original_path)
        if not image or not original_path or not relative.parts or relative.is_absolute() or ".." in relative.parts or ":" in relative.parts[0]:
            fail(f"Invalid row in {path.name}: each row needs a safe image name and relative original_path.")
        _conversion_number(image)
        if image.casefold() in images or original_path.casefold() in originals:
            fail(f"{path.name} contains duplicate image names or original paths.")
        images.add(image.casefold())
        originals.add(original_path.casefold())
        row["image"] = image
        row["original_path"] = relative.as_posix()
    return sorted(rows, key=lambda row: _conversion_number(row["image"]))


def _source_from_manifest(originals: Path, record: dict[str, str]) -> Path:
    relative = PurePosixPath(record["original_path"])
    return originals.joinpath(*relative.parts)


def _load_image_tools(needs_heic: bool):
    try:
        from PIL import Image, ImageOps
    except ImportError as error:
        fail("Photo conversion requires Pillow; install project dependencies with uv pip install --python .venv/Scripts/python.exe -r requirements.txt.")
    if needs_heic:
        try:
            from pillow_heif import register_heif_opener
        except ImportError as error:
            fail("HEIC conversion requires pillow-heif; install project dependencies with uv pip install --python .venv/Scripts/python.exe -r requirements.txt.")
        try:
            register_heif_opener()
        except Exception as error:
            fail(f"Could not enable HEIC support: {error}")
    return Image, ImageOps


def _write_jpeg(source: Path, target: Path, image_module, image_ops) -> None:
    temporary = target.with_name(f".{target.stem}.tmp.jpg")
    try:
        if source.suffix.lower() == ".heic":
            with image_module.open(source) as original:
                image_ops.exif_transpose(original).convert("RGB").save(temporary, format="JPEG", quality=95)
        else:
            with image_module.open(source) as original:
                original.load()
            shutil.copy2(source, temporary)
        temporary.replace(target)
    except Exception as error:
        raise ValueError(f"Could not prepare {source}: {error}") from error
    finally:
        temporary.unlink(missing_ok=True)


def _ensure_metadata_rows(source: Path, records: list[dict[str, str]]) -> None:
    metadata_path = source / "metadata.csv"
    if metadata_path.is_file():
        try:
            with metadata_path.open("r", newline="", encoding="utf-8-sig") as stream:
                reader = csv.DictReader(stream)
                fieldnames = reader.fieldnames or []
                if not {"image", "capture_group"}.issubset(fieldnames):
                    fail("metadata.csv must contain image and capture_group columns.")
                rows = list(reader)
        except csv.Error as error:
            fail(f"Could not read {metadata_path}: {error}")
    else:
        fieldnames = METADATA_FIELDS.copy()
        rows = []

    changed = not metadata_path.exists()
    if "source_species" not in fieldnames:
        fieldnames.append("source_species")
        changed = True

    known: set[str] = set()
    rows_by_image: dict[str, dict[str, str]] = {}
    for row in rows:
        image = (row.get("image") or "").strip()
        if not image:
            fail("Every metadata row needs an image filename.")
        if image.casefold() in known:
            fail(f"metadata.csv contains a duplicate row for {image}.")
        known.add(image.casefold())
        rows_by_image[image.casefold()] = row

    for record in records:
        image = record["image"]
        key = image.casefold()
        row = rows_by_image.get(key)
        if row is None:
            row = {field: "" for field in fieldnames}
            row["image"] = image
            rows.append(row)
            rows_by_image[key] = row
            known.add(key)
            changed = True

        if not (row.get("source_species") or "").strip():
            folder = PurePosixPath(record["original_path"].replace("\\", "/")).parent.name
            if folder in CLASS_NAMES:
                row["source_species"] = folder
                changed = True
    if changed:
        _write_csv_atomically(metadata_path, fieldnames, rows)


def convert_originals(originals: Path = ORIGINALS, source: Path = SOURCE) -> None:
    if not originals.is_dir():
        fail(f"Original photo folder does not exist: {originals}")
    source_files = sorted(
        (path for path in originals.rglob("*") if path.is_file() and path.suffix.lower() in IMPORT_SUFFIXES),
        key=lambda path: (path.relative_to(originals).as_posix().casefold(), path.relative_to(originals).as_posix()),
    )
    images_dir = source / "images"
    labels_dir = source / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = source / "conversion_manifest.csv"
    records = _load_conversion_manifest(manifest_path)
    known_originals = {row["original_path"].casefold() for row in records}
    known_images = {row["image"].casefold() for row in records}
    known_stems = {Path(row["image"]).stem.casefold() for row in records}

    untracked_images = [
        path.name for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES | {".heic"} and path.name.casefold() not in known_images
    ]
    untracked_labels = [path.name for path in labels_dir.glob("*.txt") if path.stem.casefold() not in known_stems]
    if untracked_images or untracked_labels:
        details = ", ".join((untracked_images + untracked_labels)[:3])
        fail(f"Found annotation files not recorded in conversion_manifest.csv; refusing to overwrite or rename them: {details}")
    if not source_files and not records:
        fail(f"No .HEIC, .JPG, or .JPEG photos found under {originals}.")

    next_number = max((_conversion_number(row["image"]) for row in records), default=0)
    added_records = False
    for path in source_files:
        original_path = path.relative_to(originals).as_posix()
        if original_path.casefold() in known_originals:
            continue
        next_number += 1
        record = {"image": f"flower_{next_number:03d}.jpg", "original_path": original_path}
        records.append(record)
        known_originals.add(original_path.casefold())
        known_images.add(record["image"].casefold())
        known_stems.add(Path(record["image"]).stem.casefold())
        added_records = True

    records.sort(key=lambda row: _conversion_number(row["image"]))
    if added_records:
        _write_csv_atomically(manifest_path, CONVERSION_FIELDS, records)

    pending: list[tuple[dict[str, str], Path]] = []
    for record in records:
        target = images_dir / record["image"]
        if target.exists():
            continue
        original = _source_from_manifest(originals, record)
        if not original.is_file():
            fail(f"Cannot restore {target.name}; original photo is missing: {original}")
        pending.append((record, original))

    image_module = image_ops = None
    if pending:
        image_module, image_ops = _load_image_tools(any(original.suffix.lower() == ".heic" for _, original in pending))
    for record, original in pending:
        _write_jpeg(original, images_dir / record["image"], image_module, image_ops)

    _ensure_metadata_rows(source, records)
    print(f"Prepared {len(records)} JPEGs in {images_dir} ({len(pending)} added or restored this run).")
    print(f"Original files remain unchanged. Metadata rows are in {source / 'metadata.csv'}; fill capture_group and collection details.")
    print(f"LabelImg: Open Dir {images_dir}, Change Save Dir to {labels_dir}, and select YOLO. Saving each annotation creates its matching .txt file.")


def choose_group_splits(
    images: list[Path],
    metadata: dict[str, dict[str, str]],
    image_classes: dict[str, Counter[int]],
    seed: int,
) -> dict[str, str]:
    by_group: dict[str, list[Path]] = defaultdict(list)
    group_boxes: dict[str, Counter[int]] = defaultdict(Counter)
    group_classes: dict[str, set[int]] = defaultdict(set)
    for image in images:
        group = metadata[image.name]["capture_group"]
        by_group[group].append(image)
        group_boxes[group].update(image_classes[image.name])
        group_classes[group].update(image_classes[image.name].keys())

    rng = random.Random(seed)
    group_order = list(by_group)
    rng.shuffle(group_order)
    tie_order = {group: index for index, group in enumerate(group_order)}
    assignment: dict[str, str] = {}
    covered = {split: set() for split in SPLITS}
    image_counts = {split: 0 for split in SPLITS}
    box_counts = {split: Counter() for split in SPLITS}
    total_boxes = Counter()
    for counts in group_boxes.values():
        total_boxes.update(counts)
    target_images = {split: len(images) * RATIOS[split] for split in SPLITS}
    target_boxes = {
        split: {class_id: total_boxes[class_id] * RATIOS[split] for class_id in range(NUM_CLASSES)}
        for split in SPLITS
    }
    unassigned = set(by_group)

    def cost(group: str, split: str) -> float:
        image_cost = sum(
            ((image_counts[name] + (len(by_group[group]) if name == split else 0) - target_images[name])
             / max(target_images[name], 1)) ** 2
            for name in SPLITS
        )
        class_cost = 0.0
        for class_id in range(NUM_CLASSES):
            for name in SPLITS:
                count = box_counts[name][class_id]
                if name == split:
                    count += group_boxes[group][class_id]
                target = target_boxes[name][class_id]
                class_cost += ((count - target) / max(target, 1)) ** 2
        return image_cost + class_cost

    # Seed coverage first; a species must be present in every split without splitting a capture group.
    while any(len(covered[split]) < NUM_CLASSES for split in SPLITS):
        candidates = []
        for group in unassigned:
            for split in SPLITS:
                gain = len(group_classes[group] - covered[split])
                if not gain:
                    continue
                feasible = True
                remaining_groups = unassigned - {group}
                for class_id in range(NUM_CLASSES):
                    missing_splits = sum(
                        class_id not in covered[name]
                        and not (name == split and class_id in group_classes[group])
                        for name in SPLITS
                    )
                    available_groups = sum(class_id in group_classes[item] for item in remaining_groups)
                    if available_groups < missing_splits:
                        feasible = False
                        break
                if feasible:
                    candidates.append((-gain, cost(group, split), tie_order[group], split, group))
        if not candidates:
            fail("Cannot place every class in all splits while keeping capture groups intact; add or correct capture groups.")
        _, _, _, split, group = min(candidates)
        assignment[group] = split
        covered[split].update(group_classes[group])
        image_counts[split] += len(by_group[group])
        box_counts[split].update(group_boxes[group])
        unassigned.remove(group)

    remaining = sorted(unassigned, key=lambda group: (-len(by_group[group]), tie_order[group]))
    for group in remaining:
        candidates = list(SPLITS)
        rng.shuffle(candidates)
        selected = min(candidates, key=lambda split: cost(group, split))
        assignment[group] = selected
        image_counts[selected] += len(by_group[group])
        box_counts[selected].update(group_boxes[group])

    return {image.name: assignment[metadata[image.name]["capture_group"]] for image in images}


def choose_image_splits(
    images: list[Path],
    image_classes: dict[str, Counter[int]],
    seed: int,
) -> dict[str, str]:
    # Fallback for datasets with too few capture groups: stratify per class, not per group.
    rng = random.Random(seed)
    order = list(images)
    rng.shuffle(order)
    total_boxes = Counter()
    for counts in image_classes.values():
        total_boxes.update(counts)
    target_images = {split: len(images) * RATIOS[split] for split in SPLITS}
    target_boxes = {
        split: {class_id: total_boxes[class_id] * RATIOS[split] for class_id in range(NUM_CLASSES)}
        for split in SPLITS
    }
    image_counts = {split: 0 for split in SPLITS}
    box_counts = {split: Counter() for split in SPLITS}

    def cost(image: Path, split: str) -> float:
        counts = image_classes[image.name]
        image_cost = sum(
            ((image_counts[name] + (1 if name == split else 0) - target_images[name])
             / max(target_images[name], 1)) ** 2
            for name in SPLITS
        )
        class_cost = 0.0
        for class_id in range(NUM_CLASSES):
            for name in SPLITS:
                count = box_counts[name][class_id] + (counts[class_id] if name == split else 0)
                target = target_boxes[name][class_id]
                class_cost += ((count - target) / max(target, 1)) ** 2
        return image_cost + class_cost

    assignment: dict[str, str] = {}
    for image in order:
        selected = min(SPLITS, key=lambda split: cost(image, split))
        assignment[image.name] = selected
        image_counts[selected] += 1
        box_counts[selected].update(image_classes[image.name])
    return assignment


def split_source(source: Path, output: Path, minimum_images: int, seed: int) -> None:
    images, metadata, image_classes = validate_source(source, minimum_images)
    source_resolved = source.resolve()
    output_resolved = output.resolve()
    if output_resolved == source_resolved or source_resolved in output_resolved.parents:
        fail("Split output must be outside the source annotation folder.")
    if output.exists() and any(output.iterdir()):
        fail(f"Split output already contains files; choose a new folder: {output}")

    try:
        assignments = choose_group_splits(images, metadata, image_classes, seed)
        strategy = f"group_seed{seed}"
    except ValueError as error:
        print(f"WARNING: {error} Falling back to an image-level split.", file=sys.stderr)
        assignments = choose_image_splits(images, image_classes, seed)
        strategy = f"image_level_seed{seed}"
    counts = {split: 0 for split in SPLITS}
    class_counts = {split: Counter() for split in SPLITS}
    for image in images:
        split = assignments[image.name]
        counts[split] += 1
        class_counts[split].update(image_classes[image.name])
        for kind, filename in (("images", image.name), ("labels", f"{image.stem}.txt")):
            target = output / kind / split / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2((source / kind / filename), target)
    if any(counts[split] == 0 for split in SPLITS):
        fail("A split is empty. Add capture groups or adjust the collection grouping.")
    if any(class_counts[split][class_id] == 0 for split in SPLITS for class_id in range(NUM_CLASSES)):
        fail("A class is missing from a split. Add capture groups or adjust the collection grouping.")

    with (output / "split_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "capture_group", "collector", "split", "classes", "split_strategy"])
        writer.writeheader()
        for image in images:
            row = metadata[image.name]
            writer.writerow({
                "image": image.name,
                "capture_group": row["capture_group"],
                "collector": row.get("collector", ""),
                "split": assignments[image.name],
                "classes": ";".join(CLASS_NAMES[class_id] for class_id in sorted(image_classes[image.name])),
                "split_strategy": strategy,
            })
    (output / "data.yaml").write_text(
        "path: " + json.dumps(output.resolve().as_posix()) + "\n"
        + "train: " + json.dumps((output / "images" / "train").resolve().as_posix()) + "\n"
        + "val: " + json.dumps((output / "images" / "val").resolve().as_posix()) + "\n"
        + "test: " + json.dumps((output / "images" / "test").resolve().as_posix()) + "\n"
        + f"nc: {NUM_CLASSES}\nnames: {json.dumps(list(CLASS_NAMES))}\n",
        encoding="utf-8",
    )
    print(f"Split {len(images)} images: " + ", ".join(f"{key}={counts[key]}" for key in SPLITS))
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(f"  {class_name}: " + ", ".join(f"{split}={class_counts[split][class_id]}" for split in SPLITS))
    print(f"Created {output / 'data.yaml'} with {strategy}.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("convert", help="stage Original HEIC/JPG photos as numbered JPEGs for annotation")
    validate = subparsers.add_parser("validate", help="check source images, labels, duplicates and metadata")
    validate.add_argument("--source", type=Path, default=SOURCE)
    validate.add_argument("--minimum-images", type=int, default=400)
    split = subparsers.add_parser("split", help="copy source annotations into a deterministic group-aware split")
    split.add_argument("--source", type=Path, default=SOURCE)
    split.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    split.add_argument("--minimum-images", type=int, default=400)
    split.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        if args.command == "convert":
            convert_originals()
        elif args.command == "validate":
            images, metadata, image_classes = validate_source(args.source, args.minimum_images)
            box_counts = Counter()
            for counts in image_classes.values():
                box_counts.update(counts)
            print(f"Valid: {len(images)} images, {len(metadata)} metadata rows, {NUM_CLASSES} classes.")
            for class_id, class_name in enumerate(CLASS_NAMES):
                print(f"  {class_id}: {class_name} ({box_counts[class_id]} boxes)")
        else:
            split_source(args.source, args.output, args.minimum_images, args.seed)
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
