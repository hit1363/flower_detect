# Flower Detection Project

Five-class flower object detection, four-member group project: six YOLO families trained at epoch 15 and 30, one IEEE conference paper.

## Current state

- The prep and training workflow expects five labeled species; test and GPU runs are separate steps.
- `dataset/Annotated/source/` holds 686 labeled JPEGs, matching YOLO boxes and capture metadata; `validate` and `split` both pass. Three byte-identical duplicate imports were removed.
- The dataset has only three capture groups, so a group-aware split cannot cover every class in all splits. `split` warns and falls back to a seeded image-level 70/20/10 split; `split_manifest.csv` records which strategy ran.
- `paper/main.pdf` builds offline with `.tools\tectonic.exe`; its results table is still placeholder rows until all 12 evaluations exist.

## Quick start

1. Read [Project plan](PROJECT_PLAN.md) and [annotation protocol](docs/annotation_protocol.md).
2. Keep original photographs under `dataset/Original/`; conversion leaves them unchanged.
3. Stage HEIC/JPG photos as numbered JPEGs and add filenames to metadata:

       python scripts/prepare_dataset.py convert

4. Annotate in LabelImg. Open `dataset/Annotated/source/images/`, set `dataset/Annotated/source/labels/` as the save directory, and select YOLO. LabelImg creates the matching `.txt` file when each annotation is saved. Fill `metadata.csv`, including capture groups.
5. Validate and split:

       python scripts/prepare_dataset.py validate
       python scripts/prepare_dataset.py split

6. Train on a cloud GPU with `notebooks/flower_ultralytics_kaggle_prepared.ipynb` or `notebooks/flower_yolov7_kaggle_prepared.ipynb` (the `_prepared` variants use the published pre-split Kaggle dataset; the others rebuild the split from source).
7. Build the paper table and run log from the real results, then compile:

       python scripts/build_submission.py --dry-run
       python scripts/build_submission.py
       .tools\tectonic.exe -X compile paper\main.tex

## Layout

- `dataset/Original/` — unchanged photos as collected.
- `dataset/Annotated/source/` — labeled images, YOLO labels, capture metadata.
- `dataset/Annotated/split/` — deterministic train/val/test copies, `data.yaml`, `split_manifest.csv`.
- `scripts/` — `prepare_dataset.py` (JPEG conversion and five-class validate/split), `flower_classes.py` (shared ID map), `train_ultralytics.py`, `train_yolov7.py`, `build_kaggle_package.py` (packages the split as the Kaggle dataset ZIP), `build_submission.py`.
- `notebooks/` — Colab and Kaggle workflows for YOLOv7 and Ultralytics YOLOv8/9/10/11/26.
- `requirements.txt` — shared Python dependency for the runners and tests.
- `supplementary/` — collection log, team sheet, run log, combined `benchmark_results.csv`, `runs/`.
- `paper/` — `main.tex`, `references.bib`, compiled `main.pdf`.
- `docs/` — annotation protocol.

Every run records exact model name, package versions, device, seed and metrics under `supplementary/runs/<model>/`, and `benchmark_results.csv` combines all 12 evaluations. YOLOv7 uses the upstream WongKinYiu repository; the other five families use Ultralytics 8.4.218.

## Local environment (optional)

Install the shared runner and test dependency with `uv pip install --python .venv\Scripts\python.exe -r requirements.txt`. GPU training packages are runtime-specific; see [cloud training](docs/cloud_training.md).

`.venv` holds CPU torch + Ultralytics for validation and smoke runs only — it cannot train on a GPU. `.tools\tectonic.exe` compiles the paper offline. Both are gitignored.

## Important

This workspace contains the original photos and annotations, but no group names, course sheet or Drive folder. The scripts cannot create authentic collected data or fill a remote sheet without those inputs.
