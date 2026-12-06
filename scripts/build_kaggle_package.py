"""Package the frozen split as a Kaggle dataset ZIP (relative data.yaml, no absolute paths)."""

from __future__ import annotations

import csv
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "dataset" / "Annotated" / "split"
METADATA = ROOT / "dataset" / "Annotated" / "source" / "metadata.csv"
ARCHIVE = ROOT / "flower_kaggle_upload.zip"
SPLITS = ("train", "val", "test")

if not (SPLIT / "data.yaml").is_file():
    sys.exit("Run prepare_dataset.py split first: dataset/Annotated/split/data.yaml is missing.")

config = yaml.safe_load((SPLIT / "data.yaml").read_text(encoding="utf-8"))
assignment, strategies = {}, set()
with (SPLIT / "split_manifest.csv").open("r", newline="", encoding="utf-8") as stream:
    for row in csv.DictReader(stream):
        assignment[row["image"]] = row["split"]
        strategies.add(row.get("split_strategy", ""))
strategy = ", ".join(sorted(strategies))

counts = {split: len(list((SPLIT / "images" / split).glob("*.jpg"))) for split in SPLITS}
if sum(counts.values()) == 0:
    sys.exit("The split contains no images.")

with METADATA.open("r", newline="", encoding="utf-8") as stream:
    reader = csv.DictReader(stream)
    fieldnames = [*reader.fieldnames, "split"]
    metadata_rows = [{**row, "split": assignment.get(row["image"], "")} for row in reader]

with tempfile.TemporaryDirectory() as temporary:
    stage = Path(temporary)
    (stage / "data.yaml").write_text(
        "".join(f"{split}: images/{split}\n" for split in SPLITS)
        + f"nc: {config['nc']}\n"
        + "names: " + str(list(config["names"])).replace("'", "") + "\n",
        encoding="utf-8",
    )
    with (stage / "metadata.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metadata_rows)
    shutil.copy2(SPLIT / "split_manifest.csv", stage / "split_manifest.csv")
    (stage / "README.md").write_text(
        f"""# Flower detection Kaggle package

Five-class flower object detection in YOLO layout: `images/{{train,val,test}}`, `labels/{{train,val,test}}`, `data.yaml`.

- {sum(counts.values())} labeled photos, split train {counts['train']} / val {counts['val']} / test {counts['test']} ({strategy}).
- `metadata.csv` keeps the original capture metadata plus the assigned `split`; `split_manifest.csv` is the authoritative per-image record.

## Data limitation

Only three capture sessions exist, which cannot put all five classes in all three splits with sessions intact, so images are split at image level. Near-duplicate frames from one session can straddle splits, so test scores are optimistic. No capture groups were invented.

## Use

Upload this ZIP as a Kaggle dataset, enable Internet and a GPU, then run `notebooks/flower_ultralytics_kaggle_prepared.ipynb` (YOLOv8/9/10/11/26) or `notebooks/flower_yolov7_kaggle_prepared.ipynb` (YOLOv7). Both accept this dataset either as the ZIP or already extracted.
""",
        encoding="utf-8",
    )
    for split in SPLITS:
        shutil.copytree(SPLIT / "images" / split, stage / "images" / split)
        # Ultralytics writes label caches during training; never ship them.
        shutil.copytree(SPLIT / "labels" / split, stage / "labels" / split, ignore=shutil.ignore_patterns("*.cache"))

    if ARCHIVE.exists():
        ARCHIVE.unlink()
    with zipfile.ZipFile(ARCHIVE, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(stage).as_posix())

print(f"Wrote {ARCHIVE} ({ARCHIVE.stat().st_size / 1e9:.2f} GB): " + ", ".join(f"{split}={counts[split]}" for split in SPLITS))
