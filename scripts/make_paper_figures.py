import csv
import re
from pathlib import Path
import matplotlib.pyplot as plt

plt.rcParams.update({'font.sans-serif': 'DejaVu Sans', 'font.size': 10})

out_dir = Path("paper/figures")
out_dir.mkdir(parents=True, exist_ok=True)

# 1. Parse Ultralytics runs
families = ['yolov8', 'yolov9', 'yolov10', 'yolo11', 'yolo26']
curves = {}

for fam in families:
    p = Path(f"supplementary/runs/{fam}/results.csv")
    with open(p, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        epochs = []
        map50 = []
        for row in reader:
            # strip keys
            row = {k.strip(): v.strip() for k, v in row.items()}
            epochs.append(int(row['epoch']))
            map50.append(float(row['metrics/mAP50(B)']))
        curves[fam] = (epochs, map50)

# 2. Parse YOLOv7 results.txt
y7_p = Path("supplementary/yolov7/supplementary/runs/yolov7/results.txt")
y7_epochs = []
y7_map50 = []
with open(y7_p, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        # epoch format e.g. 0/29 -> epoch 1
        ep_idx = int(parts[0].split('/')[0]) + 1
        # P, R, mAP@0.5, mAP@0.5:0.95 are parts[8], [9], [10], [11]
        m50 = float(parts[10])
        y7_epochs.append(ep_idx)
        y7_map50.append(m50)

curves['yolov7'] = (y7_epochs, y7_map50)

# 3. Epoch 30 params vs mAP50-95
# Read from supplementary/yolov7/supplementary/benchmark_results.csv
bench_p = Path("supplementary/yolov7/supplementary/benchmark_results.csv")
ep30_data = []
with open(bench_p, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if int(row['epoch']) == 30:
            ep30_data.append({
                'model': row['model_family'],
                'params_m': float(row['trainable_parameters']) / 1e6,
                'map50_95': float(row['map50_95']),
                'map50': float(row['map50'])
            })

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)

# Panel A: Training Curves (Val mAP@0.5 vs Epoch)
labels = {
    'yolov7': 'YOLOv7-tiny (scratch)',
    'yolov8': 'YOLOv8n (pretrained)',
    'yolov9': 'YOLOv9t (pretrained)',
    'yolov10': 'YOLOv10n (pretrained)',
    'yolo11': 'YOLO11n (pretrained)',
    'yolo26': 'YOLO26n (pretrained)'
}
colors = {
    'yolov7': '#7f7f7f',
    'yolov8': '#1f77b4',
    'yolov9': '#ff7f0e',
    'yolov10': '#2ca02c',
    'yolo11': '#d62728',
    'yolo26': '#9467bd'
}
markers = {
    'yolov7': 's',
    'yolov8': 'o',
    'yolov9': '^',
    'yolov10': 'D',
    'yolo11': 'v',
    'yolo26': 'P'
}

for fam in ['yolov7', 'yolov8', 'yolov9', 'yolov10', 'yolo11', 'yolo26']:
    eps, m50 = curves[fam]
    ax1.plot(eps, m50, label=labels[fam], color=colors[fam], marker=markers[fam], markevery=5, linewidth=1.8, markersize=5)

ax1.set_xlabel("Epoch", fontweight='bold')
ax1.set_ylabel("Validation mAP@0.5", fontweight='bold')
ax1.set_title("(a) Validation mAP@0.5 across 30 Epochs", fontsize=11, fontweight='bold')
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.set_xlim(1, 30)
ax1.set_ylim(0, 1.0)
ax1.legend(loc='lower right', frameon=True, fontsize=8.5)

# Panel B: Efficiency at Epoch 30
for item in ep30_data:
    key = item['model'].lower().replace(' ', '')
    # map name
    c = colors.get(key, '#333333')
    m = markers.get(key, 'o')
    ax2.scatter(item['params_m'], item['map50_95'], color=c, marker=m, s=80, label=item['model'])
    offset_y = 0.015 if item['model'] not in ['YOLO26', 'YOLO11'] else (-0.02 if item['model']=='YOLO11' else 0.015)
    offset_x = 0.05
    ax2.annotate(f"{item['model']}\n({item['map50_95']:.3f})", 
                 (item['params_m'], item['map50_95']),
                 textcoords="offset points", 
                 xytext=(offset_x, offset_y*500), 
                 fontsize=8, ha='left')

ax2.set_xlabel("Trainable Parameters (Millions)", fontweight='bold')
ax2.set_ylabel("Test mAP@0.5:0.95 (Epoch 30)", fontweight='bold')
ax2.set_title("(b) Test mAP@0.5:0.95 vs. Model Size", fontsize=11, fontweight='bold')
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.set_xlim(1.5, 6.5)
ax2.set_ylim(0.4, 0.85)

plt.tight_layout()
fig.savefig(out_dir / "training_curves.png", bbox_inches='tight')
print("Successfully generated paper/figures/training_curves.png")
