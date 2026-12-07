
"""Build the 10-slide 10-minute group presentation deck from the paper's measured results."""
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "paper" / "figures" / "slides"
FIG.mkdir(parents=True, exist_ok=True)
SPLIT = ROOT / "dataset" / "Annotated" / "split"

INK = "#16202B"
ACCENT = "#C2410C"
TEAL = "#0E7490"
MUTED = "#94A3B8"
CLASSES = ["Rose", "Marigold", "Allamanda", "Ixora", "Crown"]
BOXES = [181, 372, 192, 326, 305]

RESULTS = [
    ("YOLOv7", "tiny", 6025812, [0.4447, 0.1742], [0.7321, 0.4722]),
    ("YOLOv8", "n", 3138975, [0.8173, 0.7404], [0.8231, 0.7585]),
    ("YOLOv9", "t", 2110495, [0.7721, 0.7032], [0.8330, 0.7512]),
    ("YOLOv10", "n", 2739070, [0.7741, 0.6894], [0.8411, 0.7706]),
    ("YOLO11", "n", 2605855, [0.8334, 0.7494], [0.8342, 0.7641]),
    ("YOLO26", "n", 2535830, [0.8546, 0.7538], [0.8351, 0.7693]),
]
PER_CLASS = {
    "YOLOv7": [0.891, 0.831, 0.927, 0.671, 0.342],
    "YOLOv8": [0.944, 0.897, 0.942, 0.676, 0.657],
    "YOLOv9": [0.942, 0.915, 0.945, 0.648, 0.715],
    "YOLOv10": [0.945, 0.925, 0.945, 0.667, 0.723],
    "YOLO11": [0.945, 0.929, 0.945, 0.693, 0.660],
    "YOLO26": [0.938, 0.928, 0.945, 0.736, 0.629],
}

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def fig_class_dist():
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=300)
    bars = ax.bar(CLASSES, BOXES, color=[ACCENT if b == max(BOXES) else TEAL for b in BOXES])
    for b, v in zip(bars, BOXES):
        ax.text(b.get_x() + b.get_width() / 2, v + 8, str(v), ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("Bounding boxes", fontsize=9)
    ax.set_ylim(0, 420)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)
    ax.set_title("1,376 instances across 5 species", fontsize=10, loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "class_distribution.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_mAP_bars():
    names = [f"{f}{v}" for f, v, _, _, _ in RESULTS]
    e15 = [r[3][0] for r in RESULTS]
    e30 = [r[4][0] for r in RESULTS]
    x = range(len(names))
    fig, ax = plt.subplots(figsize=(6.6, 3.6), dpi=300)
    ax.bar([i - 0.2 for i in x], e15, 0.4, label="Epoch 15", color=MUTED)
    ax.bar([i + 0.2 for i in x], e30, 0.4, label="Epoch 30", color=ACCENT)
    for i, v in enumerate(e30):
        ax.text(i + 0.2, v + 0.012, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Test mAP@0.5", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG / "map_bars.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_heatmap():
    names = list(PER_CLASS)
    grid = [PER_CLASS[n] for n in names]
    fig, ax = plt.subplots(figsize=(6.2, 3.7), dpi=300)
    im = ax.imshow(grid, cmap="OrRd", vmin=0.3, vmax=1.0, aspect="auto")
    ax.set_xticks(range(5))
    ax.set_xticklabels(CLASSES, fontsize=9)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.75 else INK)
    ax.set_title("Per-class mAP@0.5 at epoch 30", fontsize=10, loc="left", fontweight="bold")
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "per_class_heatmap.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_pipeline():
    steps = [("Collect\n686 photos", "HEIC + JPG, 3 sessions"),
             ("Convert &\nValidate", "hash, boxes, classes"),
             ("Annotate", "YOLO format, 1,376 boxes"),
             ("Split\n70/20/10", "465 / 145 / 76 images"),
             ("Train\n6 families", "640 px, 30 epochs, T4"),
             ("Evaluate", "P, R, F1, mAP@0.5")]
    fig, ax = plt.subplots(figsize=(11.4, 2.5), dpi=300)
    ax.set_xlim(0, 11.4); ax.set_ylim(0, 2.5); ax.axis("off")
    w, h, gap = 1.62, 1.05, 0.27
    for i, (title, sub) in enumerate(steps):
        x = 0.18 + i * (w + gap)
        box = FancyBboxPatch((x, 1.05), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                             facecolor="#F1F5F9", edgecolor=TEAL if i % 2 else INK, linewidth=1.2)
        ax.add_patch(box)
        ax.text(x + w / 2, 1.05 + h * 0.68, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=INK)
        ax.text(x + w / 2, 1.05 + h * 0.26, sub, ha="center", va="center", fontsize=7, color="#475569")
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.04, 1.05 + h / 2), xytext=(x + w + 0.03, 1.05 + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.6))
    fig.tight_layout()
    fig.savefig(FIG / "pipeline.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_pipeline_small():
    """Vertical variant for the preprocessing slide (narrow column)."""
    steps = [("HEIC -> JPEG", "686 photos, EXIF stripped"),
             ("Hash dedup", "3 duplicate pairs removed"),
             ("Label validation", "class id, coords, box in frame"),
             ("Split 70/20/10", "seed 42, 465 / 145 / 76")]
    fig, ax = plt.subplots(figsize=(5.6, 3.5), dpi=300)
    ax.set_xlim(0, 5.6); ax.set_ylim(0, 3.5); ax.axis("off")
    w, h, gap = 4.6, 0.62, 0.22
    for i, (title, sub) in enumerate(steps):
        y = 3.5 - 0.16 - h - i * (h + gap)
        box = FancyBboxPatch((0.5, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                             facecolor="#F1F5F9", edgecolor=TEAL if i % 2 else INK, linewidth=1.2)
        ax.add_patch(box)
        ax.text(0.72, y + h * 0.66, title, ha="left", va="center",
                fontsize=10, fontweight="bold", color=INK)
        ax.text(0.72, y + h * 0.28, sub, ha="left", va="center", fontsize=7.5, color="#475569")
        if i < len(steps) - 1:
            ax.annotate("", xy=(2.8, y - gap + 0.03), xytext=(2.8, y - 0.03),
                        arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.6))
    fig.tight_layout()
    fig.savefig(FIG / "pipeline_small.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_samples():
    """Six annotated test images in a 3x2 grid, boxes drawn from the YOLO labels."""
    test_dir = SPLIT / "images" / "test"
    label_dir = SPLIT / "labels" / "test"
    scored = []
    for img in sorted(test_dir.iterdir()):
        lbl = label_dir / (img.stem + ".txt")
        if lbl.exists():
            n = len(lbl.read_text().strip().splitlines())
            scored.append((n, img, lbl))
    scored.sort(key=lambda t: -t[0])
    picks = scored[:6]
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 4.3), dpi=300)
    colors = [ACCENT, TEAL, "#7C3AED", "#15803D", "#B91C1C"]
    for ax, (_, img, lbl) in zip(axes.ravel(), picks):
        ax.imshow(Image.open(img).convert("RGB"))
        w, h = Image.open(img).size
        for line in lbl.read_text().strip().splitlines():
            c, cx, cy, bw, bh = line.split()
            c, cx, cy, bw, bh = int(c), float(cx), float(cy), float(bw), float(bh)
            ax.add_patch(Rectangle(((cx - bw / 2) * w, (cy - bh / 2) * h), bw * w, bh * h,
                                   fill=False, edgecolor=colors[c], linewidth=1.4))
            ax.text((cx - bw / 2) * w, (cy - bh / 2) * h - 4, CLASSES[c], fontsize=5.5,
                    color="white", bbox=dict(facecolor=colors[c], pad=0.9, linewidth=0))
        ax.set_title(img.name, fontsize=7, color="#475569")
        ax.axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "samples.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_figures():
    fig_class_dist()
    fig_mAP_bars()
    fig_heatmap()
    fig_pipeline()
    fig_pipeline_small()
    fig_samples()
    print("figures ->", FIG)
