# Annotation Protocol

## Classes and object definition

Use five species classes in this exact YOLO class-ID order:

| ID | Class name |
|---:|---|
| 0 | Rose |
| 1 | Marigold |
| 2 | Allamanda_blanchetii |
| 3 | Ixora_coccinea |
| 4 | Crown-of-thorns |

Draw a tight box around each clearly identifiable flower head or bloom and assign its species class. Exclude stems and leaves. A photograph may contain more than one flower and more than one species; annotate each identifiable bloom separately.

## Include and exclude

- Include a bloom when its visible petals or flower structure are sufficient to identify it as a flower.
- Include a partly occluded bloom if its visible portion is still identifiable.
- In dense groups, draw separate boxes around blooms that can be visually separated. If individual blooms cannot be separated reliably, record the image for team review instead of switching between a cluster box and individual boxes.
- Exclude buds that have not opened, unless the team explicitly changes the target definition before annotation begins.
- Do not include an image with no identifiable flower in the positive dataset.

## Quality review

- Use the same annotation tool and rules for all four members.
- Peer-review at least 20% of images, sampled across all four annotators; resolve disagreements and update the rules before continuing.
- Before splitting, check every image-label pair, class ID, box bounds, duplicate image hash and capture-group metadata using scripts/prepare_dataset.py.
- Do not modify the original photographs. Store labels and reviewed copies separately.

## Annotation tool

Use LabelImg, which is free, offline and writes YOLO `.txt` files directly. Install it once per member:

    uv pip install --python .venv\Scripts\python.exe labelImg
    labelImg

Then, in LabelImg: **Open Dir** the images folder, **Change Save Dir** to the labels folder, and tick the **YOLO** format button on the toolbar (it shows `.txt` when active). In `data/predefined_classes.txt`, enter these five names in this exact order so class IDs match the training configuration:

    Rose
    Marigold
    Allamanda_blanchetii
    Ixora_coccinea
    Crown-of-thorns

Copy `dataset/Annotated/source/metadata.csv` next to the images and fill one row per image before annotation is called finished.

## YOLO label format

Each image has a matching .txt file. Each object is one row:

    0 x_center y_center width height
    4 x_center y_center width height

Each row describes one flower box. Coordinates are normalized to the image width and height and must lie between 0 and 1. The first value must be an integer from 0 to 4 and maps to the class table above.

## Collection metadata

Fill one row per annotated source image in metadata.csv. Use capture_group for a burst or set of photos taken from the same spot during the same short session; this prevents near-duplicate leakage across train, validation and test splits.

The optional `source_species` column is copied from the original collection folder as an annotation hint. Verify the visible blooms in each photo and label every identifiable species; a hint does not replace YOLO boxes or determine the capture group.
