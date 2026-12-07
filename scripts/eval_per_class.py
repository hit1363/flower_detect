import csv
from pathlib import Path
from ultralytics import YOLO

# Classes: 0: Rose, 1: Marigold, 2: Allamanda_blanchetii, 3: Ixora_coccinea, 4: Crown-of-thorns
classes = ['Rose', 'Marigold', 'Allamanda_blanchetii', 'Ixora_coccinea', 'Crown-of-thorns']
ultralytics_fams = ['yolov8', 'yolov9', 'yolov10', 'yolo11', 'yolo26']

results = {}

for fam in ultralytics_fams:
    ckpt = Path(f"supplementary/runs/{fam}/checkpoints/checkpoint_epoch30.pt")
    m = YOLO(str(ckpt))
    val_res = m.val(data="dataset/Annotated/split/data.yaml", split="test", imgsz=640, batch=8, device="cpu", conf=0.001, iou=0.65, plots=False, verbose=False)
    # val_res.box.ap50 is per-class mAP@0.5, val_res.box.maps is per-class mAP@0.5:0.95
    ap50 = [float(x) for x in val_res.box.ap50]
    maps = [float(x) for x in val_res.box.maps]
    results[fam] = {
        'all_ap50': float(val_res.box.map50),
        'all_maps': float(val_res.box.map),
        'per_class_ap50': ap50,
        'per_class_maps': maps
    }
    print(f"{fam}: all mAP50={val_res.box.map50:.4f}, per-class: {[round(x, 4) for x in ap50]}")

# Clean up any ultralytics cache if needed
