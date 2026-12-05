# Flower Detection Project

Five-class flower object detection, four-member group project: six YOLO families trained at epoch 15 and 30, one IEEE conference paper.

## Current state

- The prep and training workflow expects five labeled species; test and GPU runs are separate steps.
- `dataset/Annotated/source/` is empty. A partial download under `dataset/Original/` is not input to the pipeline until it is complete, extracted, and annotated with YOLO boxes.
- `paper/main.pdf` is still the earlier draft: the local Tectonic build could not fetch its missing bundle, so rebuild from `paper/main.tex` before printing.

## Quick start

1. Read [Project plan](PROJECT_PLAN.md) and [annotation protocol](docs/annotation_protocol.md).
2. Put original photographs under `dataset/Original/`.
3. Annotate with LabelImg into `dataset/Annotated/source/images/` + `labels/` using the five class names and fixed ID order in [the annotation protocol](docs/annotation_protocol.md); fill `metadata.csv`.
4. Validate and split:

       python scripts/prepare_dataset.py validate
       python scripts/prepare_dataset.py split

5. Train on a cloud GPU with `notebooks/flower_ultralytics_kaggle.ipynb` or `notebooks/flower_yolov7_kaggle.ipynb` (see [cloud training](docs/cloud_training.md)).
6. Build the paper table and run log from the real results, then compile:

       python scripts/build_submission.py --dry-run
       python scripts/build_submission.py
       .tools\tectonic.exe -X compile paper\main.tex

## Layout

- `dataset/Original/` — unchanged photos as collected.
- `dataset/Annotated/source/` — labeled images, YOLO labels, capture metadata.
- `dataset/Annotated/split/` — deterministic train/val/test copies, `data.yaml`, `split_manifest.csv`.
- `scripts/` — `prepare_dataset.py` (five-class validate/split), `flower_classes.py` (shared ID map), `train_ultralytics.py`, `train_yolov7.py`, `build_submission.py`.
- `notebooks/` — Colab and Kaggle workflows for YOLOv7 and Ultralytics YOLOv8/9/10/11/26.
- `requirements.txt` — shared Python dependency for the runners and tests.
- `supplementary/` — collection log, team sheet, run log, combined `benchmark_results.csv`, `runs/`.
- `paper/` — `main.tex`, `references.bib`, compiled `main.pdf`.
- `docs/` — annotation protocol, cloud training, paper outline.

Every run records exact model name, package versions, device, seed and metrics under `supplementary/runs/<model>/`, and `benchmark_results.csv` combines all 12 evaluations. YOLOv7 uses the upstream WongKinYiu repository; the other five families use Ultralytics 8.4.218.

## Local environment (optional)

Install the shared runner and test dependency with `python -m pip install -r requirements.txt`. GPU training packages are runtime-specific; see [cloud training](docs/cloud_training.md).

`.venv` holds CPU torch + Ultralytics for validation and smoke runs only — it cannot train on a GPU. `.tools\tectonic.exe` compiles the paper offline. Both are gitignored.

## Important

This workspace does not contain original photos, annotations, group names, a course sheet, or a Drive folder. The scripts cannot create authentic collected data or fill a remote sheet without those inputs.
