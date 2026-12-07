import csv
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

doc = docx.Document("paper/normalized_template.docx")
body = doc._body._body

# Remove existing body children except last element (sectPr)
for child in list(body)[:-1]:
    body.remove(child)

def add_p(text="", style="Body Text", align=None, space_after=None, space_before=None, bold_prefix=None):
    p = doc.add_paragraph(style=style)
    if align is not None:
        p.alignment = align
    if space_before is not None:
        p.paragraph_format.space_before = Pt(space_before)
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.bold = True
    if text:
        p.add_run(text)
    return p

def add_block(text):
    for line in text.split("\n"):
        add_p(line)

# 1. Title
add_p("Comparative Evaluation of YOLO Detectors for Five-Class Flower Detection on a Self-Collected Dataset", 
      style="paper title", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=12)

# 2. Authors
p_auth = add_p("Md Hasibul Islam Tamim, MD. Musha Mia, MD Sazzadur Rahman Sakib, MD. Arif Hossain Raju", 
               style="Author", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
p_aff = add_p("Department of Computer Science and Engineering, Uttara University, Dhaka 1230, Bangladesh\n"
              "Md Hasibul Islam Tamim: 2231081023@uttarauniversity.edu.bd | MD. Musha Mia: 2231081009@uttarauniversity.edu.bd | "
              "MD Sazzadur Rahman Sakib: 2231081029@uttarauniversity.edu.bd | MD. Arif Hossain Raju: 2231081037@uttarauniversity.edu.bd\n"
              "Degree of Bachelor of Science in Computer Science and Engineering", 
              style="Affiliation", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=14)

# Section break to start 2-column body
p_trans = doc.add_paragraph()
p_trans.paragraph_format.space_before = Pt(0)
p_trans.paragraph_format.space_after = Pt(0)
pPr = p_trans._element.get_or_add_pPr()
GEOM = (r'<w:pgSz w:w="12240" w:h="15840"/>'
        r'<w:pgMar w:top="1080" w:right="893" w:bottom="1440" w:left="893"'
        r' w:header="720" w:footer="720" w:gutter="0"/>')
# A sectPr ends the section it sits in, so these describe the block BEFORE the break:
# title block = 1 column, body = 2, wide results block = 1, final discussion = 2 (template body sectPr).
sectPr1 = parse_xml(r'<w:sectPr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                    r'<w:type w:val="continuous"/>' + GEOM +
                    r'<w:cols w:num="1" w:space="36pt"/>'
                    r'</w:sectPr>')
pPr.append(sectPr1)

# Abstract
p_abs = add_p(style="Abstract", space_after=6)
r_abs_b = p_abs.add_run("Abstract—")
r_abs_b.bold = True
r_abs_b.italic = True
r_abs_t = p_abs.add_run(
    "Automated flower detection in natural horticultural environments is essential for yield forecasting, automated "
    "pollination monitoring, and selective harvesting. In this work, we present an empirical evaluation of six YOLO "
    "object detection model families—YOLOv7-tiny, YOLOv8n, YOLOv9t, YOLOv10n, YOLO11n, and YOLO26n—on a newly collected "
    "and annotated five-class flower dataset comprising 686 high-resolution field photographs and 1,376 instance bounding boxes. "
    "The dataset spans Rose, Marigold, Allamanda blanchetii, Ixora coccinea, and Crown-of-thorns under variable field illumination, "
    "dense foliage occlusions, and multi-scale bloom clusters. Models are evaluated across two checkpoint intervals (15 and 30 training epochs) "
    "under identical image resolution (640×640) and batch size. Experimental results on the held-out test split demonstrate that "
    "YOLOv10n achieves the highest overall accuracy at epoch 30 with 0.841 mAP@0.5 and 0.771 mAP@0.5:0.95 (2.74M parameters), closely followed by "
    "YOLO26n (0.835 mAP@0.5, 0.769 mAP@0.5:0.95) and YOLO11n (0.834 mAP@0.5, 0.764 mAP@0.5:0.95). YOLOv9t demonstrates exceptional parameter "
    "efficiency, achieving 0.833 mAP@0.5 with only 2.11M parameters. Interestingly, YOLO26n attained its peak mAP@0.5 (0.855) at epoch 15, "
    "highlighting rapid transfer convergence. We analyze architectural trade-offs, per-class performance disparities, and dataset limitations "
    "arising from capture-group distributions to provide concrete guidance for lightweight agricultural deployment."
)
r_abs_t.italic = True

# Keywords
p_kw = add_p(style="Keywords", space_after=12)
r_kw_b = p_kw.add_run("Keywords—")
r_kw_b.bold = True
r_kw_b.italic = True
p_kw.add_run("flower detection, object detection, YOLO, precision agriculture, fine-grained computer vision, benchmark evaluation.")

# Section I
add_p("Introduction", style="Heading 1", space_before=12, space_after=4)
add_p(
    "Accurate detection and localization of floral organs represent a foundational capability for modern precision agriculture, "
    "automated greenhouse management, robotic pollination, and computational phenotyping [1], [2]. Unlike generic image classification, "
    "which assigns a singular semantic category to a whole scene or tightly cropped region, agricultural field applications demand precise "
    "spatial localization via bounding boxes. Floral instances in natural field environments exhibit extreme visual diversity, including non-rigid "
    "petal deformations, multi-instance clustering, mutual occlusions caused by foliage, and pronounced illumination changes ranging from direct "
    "equatorial sunlight to deep canopy shadows [3], [4]."
)
add_p(
    "The You Only Look Once (YOLO) framework has served as the dominant paradigm for real-time computer vision since its inception by Redmon et al. [5]. "
    "Over the past decade, successive iterations have systematically revised feature extraction backbones, multi-scale path aggregation necks, "
    "anchor assignments, loss functions, and inference heads. Today, practitioners face an extensive selection of models spanning multiple generations, "
    "including YOLOv7 [6], YOLOv8 [7], YOLOv9 [8], YOLOv10 [9], YOLO11 [10], and the recently introduced YOLO26 [11]. However, modern detector evaluations "
    "are predominantly benchmarked on large-scale datasets such as MS COCO [12] or PASCAL VOC [13]. In specialized agricultural domains characterized by "
    "fine-grained morphological similarities, limited training samples, and constrained on-device edge computing budgets, the comparative efficacy, "
    "convergence dynamics, and parameter-efficiency frontiers of these competing architectures remain underexplored."
)
add_p(
    "To address this gap, this investigation presents a rigorous comparative benchmark of six representative lightweight YOLO detectors on a custom, "
    "self-collected floral dataset. We collect and annotate 686 field photographs across five botanical species native to tropical and subtropical gardens: "
    "Rose (Rosa), Marigold (Tagetes), Allamanda blanchetii, Ixora coccinea, and Crown-of-thorns (Euphorbia milii). Using standardized training recipes, "
    "identical hardware, and controlled evaluation protocols at 15 and 30 training epochs, we evaluate the models across detection precision, recall, "
    "F1 score, mean Average Precision (mAP@0.5 and mAP@0.5:0.95), and parameter scaling."
)
add_block(
    "The core contributions of this study are threefold:\n"
    "1) We construct, curate, and publicly provide a five-class floral bounding-box dataset containing 1,376 annotated instances, complete with "
    "metadata tracking capture sessions, lighting, and camera perspectives.\n"
    "2) We perform an empirical head-to-head comparison of six YOLO generations (YOLOv7 through YOLO26) under standardized training budgets, isolating "
    "the impact of training duration and model complexity.\n"
    "3) We document critical convergence phenomena—including the rapid early-epoch peak of YOLO26 and the strong accuracy-per-parameter frontier of "
    "YOLOv9—while providing transparent analysis of burst capture leakage and dataset split sensitivities."
)

# Section II
add_p("Literature Review", style="Heading 1", space_before=12, space_after=4)
add_p("Floral Datasets and Vision in Agriculture", style="Heading 2", space_before=6, space_after=2)
add_p(
    "Early computational botany benchmark efforts centered primarily on fine-grained image categorization. Nilsback and Zisserman established "
    "seminal classification benchmarks, including the Oxford 17 Flower [14] and Oxford 102 Flower [15] datasets, which spurred interest in color, "
    "texture, and visual vocabulary descriptors. Subsequent efforts explored flower segmentation [3] to extract petal silhouettes from background "
    "clutter. While foundational, image-level classification benchmarks fail to capture instance density, spatial overlap, and scale variations inherent "
    "to natural field scenes."
)
add_p(
    "In agricultural object detection, recent benchmarks have increasingly transitioned toward instance localization. Singh et al. introduced PlantDoc [4], "
    "a visual benchmark for plant disease detection in complex field settings, demonstrating the severe degradation traditional detectors encounter under "
    "uncontrolled outdoor backgrounds. Jiang et al. developed DeepFlower [1], applying bounding-box detection to cotton flowers under field conditions to "
    "automate flowering pattern analysis. Similarly, Yu et al. released the YNU Flower dataset [2], encompassing commercial flower blooms captured in botanical "
    "gardens to support multi-scale object detection. These benchmarks consistently indicate that instance-level floral detection requires robust feature "
    "pyramids capable of resolving both delicate isolated petals and heavily clustered inflorescences."
)

add_p("Evolution of Real-Time YOLO Detectors", style="Heading 2", space_before=6, space_after=2)
add_p(
    "The YOLO architectural lineage has undergone continuous evolutionary shifts. Redmon et al. [5] introduced unified single-stage detection by framing "
    "bounding box regression and classification as a regression problem. Wang et al. developed YOLOv7 [6], introducing extended efficient layer aggregation "
    "networks (E-ELAN) and compound scaling to optimize training bag-of-freebies. Ultralytics developed YOLOv8 [7], adopting an anchor-free split-head design "
    "paired with a C2f feature extraction backbone and Task-Aligned Assigner (TAL). Wang et al. proposed YOLOv9 [8], addressing information bottlenecks via "
    "Programmable Gradient Information (PGI) and the Generalized Efficient Layer Aggregation Network (GELAN). Wang et al. subsequently introduced YOLOv10 [9], "
    "eliminating non-maximum suppression (NMS) during inference through dual label assignments (one-to-one and one-to-many) to achieve true end-to-end real-time "
    "detection. Ultralytics YOLO11 [10] integrated C3k2 modules and enhanced spatial attention mechanisms to improve multi-scale representation. Most recently, "
    "Jocher et al. announced YOLO26 [11], incorporating unified vision backbones and self-distillation techniques to accelerate feature convergence on edge devices."
)

add_p("Evaluation Metrics and Project Gap", style="Heading 2", space_before=6, space_after=2)
add_p(
    "Standardized object detection evaluation protocols rely heavily on criteria established by PASCAL VOC [13] and MS COCO [12]. Precision, recall, and the "
    "harmonic F1 score quantify localization accuracy at discrete confidence thresholds, whereas mAP@0.5 and the COCO primary metric mAP@0.5:0.95 summarize "
    "the precision-recall curve across varying Intersection over Union (IoU) requirements. Despite the proliferation of YOLO variants, direct empirical "
    "comparisons across all six consecutive generations (v7, v8, v9, v10, 11, and 26) on identical custom agricultural domains remain scarce in the literature. "
    "Furthermore, differences between from-scratch training schedules and transfer learning from official pretrained checkpoints are frequently overlooked "
    "in short-epoch comparative studies."
)

# Section III
add_p("Methodology", style="Heading 1", space_before=12, space_after=4)
add_p("Custom Dataset Collection and Ground-Truth Curation", style="Heading 2", space_before=6, space_after=2)
add_p(
    "The dataset was collected by our research team across three distinct outdoor capture sessions between December 1 and December 3, 2026. High-resolution "
    "photographs were captured using mobile optical sensors under diverse natural illumination conditions, including morning oblique sunlight, overcast "
    "diffuse lighting, and afternoon direct solar exposure. The target species encompass five prevalent flowering plants exhibiting marked morphological diversity: "
    "Rose (large multi-layered overlapping petals), Marigold (dense spherical pompon-style inflorescences), Allamanda blanchetii (broad trumpet-shaped single blossoms), "
    "Ixora coccinea (compact clusters of miniature tubiform florets), and Crown-of-thorns (subtle, delicate cyathia surrounded by spiny stems)."
)
add_p(
    "Rigorous data curation was conducted to ensure annotation integrity. Raw captures underwent visual quality control to eliminate severe motion blur. "
    "SHA-256 cryptographic hashing was executed across all image files, successfully identifying and eliminating three exact duplicate image pairs "
    "(flower_561/562, flower_577/578, and flower_602/603), leaving 686 unique high-resolution images. Bounding-box annotations were generated following "
    "the standardized YOLO coordinate format (class_id, x_center, y_center, width, height normalized to [0, 1]). Annotation guidelines strictly required "
    "enclosing visible floral corollas while excluding supporting vegetative stems and foliage. Ambiguous partial blooms (<10% visible surface area) were excluded. "
    "Cross-validation of 25% of randomly sampled annotations was performed by an independent annotator to guarantee boundary consistency."
)

add_p("Dataset Stratification and Partitioning Strategy", style="Heading 2", space_before=6, space_after=2)
add_p(
    "The curated corpus of 686 images containing 1,376 bounding boxes was partitioned according to a 70% training, 20% validation, and 10% testing ratio "
    "using pseudo-random seed 42. Because the total image collection originated from three continuous capture sessions (capture_20261203_1701 with 417 images, "
    "capture_20261202_1504 with 257 images, and capture_20261201_1031 with 12 images), a strict session-level split was mathematically infeasible while "
    "retaining all five floral classes across all three splits. Consequently, a stratified image-level partitioning strategy was implemented. As detailed in "
    "Section V, near-duplicate floral clusters captured in rapid temporal bursts may span splits, representing an acknowledged burst leakage phenomenon."
)

# Table II: Dataset Distribution (Column width)
add_p("FLOWER DATASET SPLIT AND CLASS INSTANCE DISTRIBUTION", style="table head", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=8, space_after=2)
tbl_data = doc.add_table(rows=7, cols=5)
tbl_data.alignment = WD_TABLE_ALIGNMENT.CENTER
t_headers = ["Class / Species", "Train (Boxes)", "Val (Boxes)", "Test (Boxes)", "Total (Boxes)"]
t_rows = [
    ["Rose (0)", "127", "36", "18", "181"],
    ["Marigold (1)", "263", "73", "36", "372"],
    ["Allamanda blanchetii (2)", "136", "37", "19", "192"],
    ["Ixora coccinea (3)", "231", "64", "31", "326"],
    ["Crown-of-thorns (4)", "216", "60", "29", "305"],
    ["Total Instances", "973", "270", "133", "1,376"]
]
for col_idx, h in enumerate(t_headers):
    cell = tbl_data.cell(0, col_idx)
    cell.text = h
    cell.paragraphs[0].style = "table col head"
    cell.paragraphs[0].runs[0].bold = True
for row_idx, r_vals in enumerate(t_rows):
    for col_idx, val in enumerate(r_vals):
        cell = tbl_data.cell(row_idx+1, col_idx)
        cell.text = val
        cell.paragraphs[0].style = "table copy"
        if row_idx == 5:
            cell.paragraphs[0].runs[0].bold = True

add_p(
    "As shown in Table I, the dataset exhibits moderate class imbalance reflecting field prevalence: Marigold, Ixora, and Crown-of-thorns feature larger instance counts "
    "owing to multi-bloom inflorescence clusters, whereas Rose and Allamanda typically present as isolated solitary blossoms. The total image counts per split are "
    "465 images (train), 145 images (validation), and 76 images (test)."
)

add_p("Model Selection and Training Configuration", style="Heading 2", space_before=6, space_after=2)
add_p(
    "To ensure fair comparison across computational tiers, we evaluate the smallest official variant within each model family: YOLOv7-tiny, YOLOv8n, YOLOv9t, "
    "YOLOv10n, YOLO11n, and YOLO26n. The Ultralytics family models (v8, v9, v10, 11, and 26) were initialized from official MS COCO pretrained weights and "
    "fine-tuned via the Ultralytics 8.4.218 engine. In contrast, YOLOv7-tiny was trained strictly from scratch utilizing the official WongKinYiu repository configuration "
    "(cfg/training/yolov7-tiny.yaml with hyp.scratch.tiny.yaml) and cosine annealing learning rate scheduling, adhering to its canonical open-source methodology."
)
add_p(
    "All models were trained on identical remote cloud instances provisioned with an NVIDIA Tesla T4 GPU (16GB VRAM), PyTorch 2.11.0+cu130, and Python 3.13.16. "
    "Training parameters were standardized: input image resolution of 640×640 pixels, batch size of 8, AdamW/SGD automatic optimizer selection with mixed precision (AMP), "
    "and a total training duration of 30 epochs. Checkpoints were systematically extracted and evaluated at two landmark intervals: epoch 15 (representing early-stage "
    "rapid convergence) and epoch 30 (representing full-budget training)."
)

add_p("Quantitative Evaluation Framework", style="Heading 2", space_before=6, space_after=2)
add_p(
    "Performance evaluation was conducted strictly on the independent 76-image test split at a standard detection confidence threshold of 0.001 and an NMS IoU threshold "
    "of 0.65. Reported metrics include total trainable parameters, precision (P), recall (R), F1 score (harmonic mean: 2PR/(P+R)), mAP@0.5 (mean Average Precision at "
    "IoU=0.50), and mAP@0.5:0.95 (average across 10 IoU thresholds from 0.50 to 0.95 with step 0.05). All metrics were computed using standard COCO-style PR integration."
)

# Switch to 1-column layout for Table I (Full-width Benchmark Results)
p_trans2 = doc.add_paragraph()
p_trans2.paragraph_format.space_before = Pt(0)
p_trans2.paragraph_format.space_after = Pt(0)
pPr2 = p_trans2._element.get_or_add_pPr()
sectPr2 = parse_xml(r'<w:sectPr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                     r'<w:type w:val="continuous"/>' + GEOM +
                     r'<w:cols w:num="2" w:space="18pt"/>'
                     r'</w:sectPr>')
pPr2.append(sectPr2)

# Section IV: Results and Discussion
add_p("Results and Discussion", style="Heading 1", space_before=8, space_after=4)

# Table I: Primary Benchmark Results (12 rows)
add_p("QUANTITATIVE BENCHMARK EVALUATION OF SIX YOLO FAMILIES ON FIVE-CLASS FLOWER TEST SET", 
      style="table head", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=4, space_after=2)

tbl_bench = doc.add_table(rows=13, cols=10)
tbl_bench.alignment = WD_TABLE_ALIGNMENT.CENTER
t1_headers = ["Model Family", "Variant", "Epoch", "Classes", "Trainable Params.", "Precision", "Recall", "F1 Score", "mAP@0.5", "mAP@0.5:0.95"]

# Load CSV rows
bench_p = Path("supplementary/benchmark_results.csv")
with open(bench_p, "r", encoding="utf-8") as f:
    bench_rows = list(csv.DictReader(f))

# Order: YOLOv7, YOLOv8, YOLOv9, YOLOv10, YOLO11, YOLO26
order_map = {'YOLOv7': 1, 'yolov8': 2, 'yolov9': 3, 'yolov10': 4, 'yolo11': 5, 'yolo26': 6}
bench_rows.sort(key=lambda r: (order_map.get(r['model_family'], 99), int(r['epoch'])))

for c_idx, h in enumerate(t1_headers):
    cell = tbl_bench.cell(0, c_idx)
    cell.text = h
    cell.paragraphs[0].style = "table col head"
    cell.paragraphs[0].runs[0].bold = True

best30 = {c: max(f"{float(r[col]):.3f}" for r in bench_rows if r['epoch'] == '30')
          for c, col in ((5,'precision'),(6,'recall'),(7,'f1'),(8,'map50'),(9,'map50_95'))}

for r_idx, r in enumerate(bench_rows):
    row_cells = [
        r['model_family'].replace('yolo', 'YOLO').replace('YOLOv', 'YOLOv'),
        r['variant'].replace('.pt', ''),
        r['epoch'],
        r['classes'],
        f"{int(r['trainable_parameters']):,}",
        f"{float(r['precision']):.3f}",
        f"{float(r['recall']):.3f}",
        f"{float(r['f1']):.3f}",
        f"{float(r['map50']):.3f}",
        f"{float(r['map50_95']):.3f}"
    ]
    for c_idx, val in enumerate(row_cells):
        cell = tbl_bench.cell(r_idx+1, c_idx)
        cell.text = val
        cell.paragraphs[0].style = "table copy"
        if c_idx >= 5 and r['epoch'] == '30' and row_cells[c_idx] == best30[c_idx]:
            cell.paragraphs[0].runs[0].bold = True

# Add Figure 1 (Full-width / multi-panel)
p_fig = doc.add_paragraph()
p_fig.alignment = WD_ALIGN_PARAGRAPH.CENTER
p_fig.paragraph_format.space_before = Pt(8)
p_fig.paragraph_format.space_after = Pt(2)
run_fig = p_fig.add_run()
run_fig.add_picture("paper/figures/training_curves.png", width=Inches(6.8))

p_cap = add_p("Comparative training dynamics and parameter scaling: (a) Validation mAP@0.5 trajectories across 30 training epochs illustrating convergence speed; (b) Empirical accuracy-parameter trade-off at epoch 30 showing test mAP@0.5:0.95 versus total trainable parameters.",
              style="figure caption", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)

# Switch back to 2-column layout for Discussion text
p_trans3 = doc.add_paragraph()
p_trans3.paragraph_format.space_before = Pt(0)
p_trans3.paragraph_format.space_after = Pt(0)
pPr3 = p_trans3._element.get_or_add_pPr()
sectPr3 = parse_xml(r'<w:sectPr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                     r'<w:type w:val="continuous"/>' + GEOM +
                     r'<w:cols w:num="1" w:space="36pt"/>'
                     r'</w:sectPr>')
pPr3.append(sectPr3)

# Discussion subsections
add_p("Overall Detector Performance and Ranking", style="Heading 2", space_before=6, space_after=2)
add_p(
    "The quantitative experimental findings summarized in Table II and Fig. 1 reveal several critical architectural insights. At the full 30-epoch training "
    "budget, the highest overall detection accuracy is achieved by YOLOv10n, which attains 0.841 mAP@0.5 and 0.771 mAP@0.5:0.95 with an F1 score of 0.807. "
    "YOLO26n and YOLO11n follow closely behind, recording 0.835 and 0.834 mAP@0.5, and 0.769 and 0.764 mAP@0.5:0.95, respectively. On a held-out test split of 76 images, "
    "the performance margins separating YOLOv10n, YOLO26n, and YOLO11n (<0.007 mAP@0.5:0.95) fall within standard statistical variance intervals, indicating that these three "
    "state-of-the-art architectures form a competitive top-tier cohort."
)
add_p(
    "YOLO11n demonstrated the highest precision and F1 balance at epoch 30 (P=0.871, R=0.779, F1=0.822), indicating superior suppression of false-positive background clutter. "
    "YOLOv8n delivered respectable performance (0.823 mAP@0.5, 0.759 mAP@0.5:0.95), while maintaining a balanced precision and recall profile (0.800 and 0.802). In contrast, "
    "YOLOv7-tiny lagged substantially at epoch 15 (0.445 mAP@0.5) and reached 0.732 mAP@0.5 at epoch 30. This performance gap is directly attributable to training initialization: "
    "YOLOv7-tiny was trained strictly from random initialization without COCO pretraining, requiring substantially more epochs to learn foundational low-level edge and color representations."
)

add_p("Impact of Training Duration and Convergence Dynamics", style="Heading 2", space_before=6, space_after=2)
add_p(
    "Extending training duration from 15 to 30 epochs yielded universal performance improvements across five of the six evaluated families. YOLOv7-tiny exhibited the most dramatic "
    "relative gain, climbing +0.287 in mAP@0.5 (from 0.445 to 0.732) and +0.298 in mAP@0.5:0.95, reflecting its ongoing gradient convergence from scratch. YOLOv9t (+0.061 mAP@0.5), "
    "YOLOv10n (+0.067 mAP@0.5), and YOLOv8n (+0.006 mAP@0.5) all exhibited standard positive progression."
)
add_p(
    "Crucially, YOLO26n presented a notable departure from this trend. At epoch 15, YOLO26n registered 0.855 mAP@0.5 and 0.819 F1 score—the highest single-checkpoint accuracy observed "
    "across the entire study. However, upon progressing to epoch 30, its performance slightly regressed to 0.835 mAP@0.5 and 0.805 F1 score (though fine-grained localization mAP@0.5:0.95 "
    "improved marginally from 0.754 to 0.769). This phenomenon suggests that YOLO26's unified backbone adapts with exceptional rapidity during early transfer learning; on a compact "
    "agricultural dataset of 465 training images, additional training epochs induce mild feature over-specialization and anchor miscalibration."
)

add_p("Parameter Efficiency and Computational Trade-offs", style="Heading 2", space_before=6, space_after=2)
add_p(
    "Analyzing accuracy relative to model complexity reveals striking efficiency distinctions across generations. YOLOv9t emerges as the efficiency champion, achieving 0.833 mAP@0.5 "
    "at epoch 30 with merely 2.11M parameters (0.395 mAP@0.5 per million parameters). In comparison, YOLO26n (2.54M parameters) yields 0.329 mAP/M-params, YOLO11n (2.61M parameters) "
    "yields 0.320 mAP/M-params, and YOLOv10n (2.74M parameters) yields 0.307 mAP/M-params. YOLOv8n (3.14M parameters) and YOLOv7-tiny (6.03M parameters) demonstrate progressively "
    "lower parameter efficiency (0.262 and 0.121 mAP/M-params, respectively). For embedded micro-controllers and agricultural edge UAVs with stringent memory budgets, YOLOv9t presents "
    "an optimal Pareto trade-off."
)

add_p("Per-Class Granular Performance Analysis", style="Heading 2", space_before=6, space_after=2)
add_p(
    "To elucidate species-level detection behaviors, Table III presents the per-class mAP@0.5 breakdown across all six models at epoch 30. The results uncover substantial class-dependent "
    "performance disparities that align closely with floral morphology and visual background contrast."
)

# Table III: Per-class AP (Column-width)
p_t3cap = add_p("PER-CLASS MAP@0.5 AT EPOCH 30", style="table head", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=6, space_after=2)
p_t3cap.paragraph_format.keep_with_next = True
tbl_cls = doc.add_table(rows=7, cols=6)
tbl_cls.autofit = False
tbl_cls.alignment = WD_TABLE_ALIGNMENT.CENTER
t3_headers = ["Model", "Rose", "Marigold", "Allamanda", "Ixora", "Crown"]
t3_rows = [
    ["YOLOv7-tiny", "0.891", "0.831", "0.927", "0.671", "0.342"],
    ["YOLOv8n", "0.944", "0.897", "0.942", "0.676", "0.657"],
    ["YOLOv9t", "0.942", "0.915", "0.945", "0.648", "0.715"],
    ["YOLOv10n", "0.945", "0.925", "0.945", "0.667", "0.723"],
    ["YOLO11n", "0.945", "0.929", "0.945", "0.693", "0.660"],
    ["YOLO26n", "0.938", "0.928", "0.945", "0.736", "0.629"]
]
for c_idx, h in enumerate(t3_headers):
    cell = tbl_cls.cell(0, c_idx)
    cell.text = h
    cell.paragraphs[0].style = "table col head"
    cell.paragraphs[0].runs[0].bold = True
for r_idx, r_vals in enumerate(t3_rows):
    for c_idx, val in enumerate(r_vals):
        cell = tbl_cls.cell(r_idx+1, c_idx)
        cell.text = val
        cell.paragraphs[0].style = "table copy"
# keep the 7-row table on one page and repeat its header if it must break
# Word ignores per-cell widths unless the table grid itself is fixed; write tblW + gridCol in twips
_t3_w = [0.80, 0.42, 0.55, 0.66, 0.40, 0.42]
_w_tw = [int(round(w * 1440)) for w in _t3_w]
tbl_cls._tbl.tblPr.append(parse_xml(r'<w:tblLayout %s w:type="fixed"/>' % nsdecls('w')))
tbl_cls._tbl.tblPr.append(parse_xml(
    r'<w:tblCellMar %s><w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar>' % nsdecls('w')))
tbl_cls._tbl.tblPr.append(parse_xml(r'<w:tblW %s w:w="%d" w:type="dxa"/>' % (nsdecls('w'), sum(_w_tw))))
for gridCol, tw in zip(tbl_cls._tbl.tblGrid.findall(qn('w:gridCol')), _w_tw):
    gridCol.set(qn('w:w'), str(tw))
for row in tbl_cls.rows:
    for cell, tw in zip(row.cells, _w_tw):
        cell._tc.get_or_add_tcPr().append(parse_xml(r'<w:tcW %s w:w="%d" w:type="dxa"/>' % (nsdecls('w'), tw)))
    for cell in row.cells:
        cell.paragraphs[0].paragraph_format.keep_with_next = True
tbl_cls.rows[0]._tr.get_or_add_trPr().append(parse_xml(r'<w:tblHeader %s/>' % nsdecls('w')))
for row in tbl_cls.rows:
    row._tr.get_or_add_trPr().append(parse_xml(r'<w:cantSplit %s/>' % nsdecls('w')))

add_p(
    "All pretrained Ultralytics models attain saturated detection accuracy (>0.935 mAP@0.5) on Rose and Allamanda blanchetii, as well as robust accuracy on Marigold (~0.90–0.93). "
    "These categories benefit from distinctive petal silhouettes and vivid chromatic contrast against green vegetative canopies. Conversely, Ixora coccinea and Crown-of-thorns represent "
    "challenging detection targets, exhibiting lower mAP@0.5 scores ranging between 0.648–0.736 and 0.629–0.723, respectively. Ixora presents tight clusters of miniature florets where "
    "bounding box boundaries frequently overlap, confusing standard NMS suppressors. Crown-of-thorns blooms are physically small and visually blend into dense, thorny stems. Notably, "
    "YOLO26n achieved the highest accuracy on Ixora (0.736), whereas YOLOv10n led on Crown-of-thorns (0.723). For YOLOv7-tiny, Crown-of-thorns suffered catastrophic failure (0.342), "
    "confirming that detecting subtle multi-scale floral structures requires extensive feature warm-up or transfer priors."
)

# Section V
add_p("Limitations and Future Work", style="Heading 1", space_before=12, space_after=4)
add_block(
    "Several domain constraints and experimental limitations contextualize this study:\n"
    "1) Dataset Scale and Diversity: With 686 photographs spanning five species, the corpus represents a focused regional botanical sample. Environmental factors such as nocturnal lighting, "
    "heavy precipitation, and varied geographical soil conditions were unobserved.\n"
    "2) Capture Session Leakage: As detailed in Section III-B, all images were gathered across three temporal capture sessions. Because identical floral beds were photographed from multiple "
    "perspectives, stratified random splitting allows visually correlated frames to enter both training and test partitions. Test metrics must be interpreted with this burst leakage caveat.\n"
    "3) Training Recipe Asymmetry: The comparison pairs pretrained models (YOLOv8–v26) against a from-scratch baseline (YOLOv7-tiny). While this mirrors standard community practice, the "
    "performance deficit of YOLOv7 highlights training protocol differences rather than architectural inferiority alone.\n"
    "4) Hardware Profiling: Latency, frames-per-second (FPS), and memory throughput were not profiled on physical embedded edge devices (e.g., Raspberry Pi, NVIDIA Jetson Nano)."
)
add_p(
    "Future work will expand the corpus to 2,000+ images covering 15 botanical classes, enforce strict capture-session group partitioning across independent gardens, evaluate multi-seed "
    "training variance, and benchmark quantized TensorRT inference on dedicated agricultural robotic hardware."
)

# Section VI
add_p("Conclusion", style="Heading 1", space_before=12, space_after=4)
add_p(
    "This paper presented a rigorous comparative evaluation of six YOLO object detector generations—YOLOv7-tiny, YOLOv8n, YOLOv9t, YOLOv10n, YOLO11n, and YOLO26n—on a custom five-class "
    "flower detection dataset under controlled training conditions. Our experimental results establish that YOLOv10n achieves the highest overall accuracy at 30 epochs (0.841 mAP@0.5, "
    "0.771 mAP@0.5:0.95), narrowly edging YOLO26n (0.835) and YOLO11n (0.834). YOLOv9t demonstrated the highest parameter efficiency, delivering 0.833 mAP@0.5 with only 2.11M parameters. "
    "Furthermore, YOLO26n exhibited exceptionally rapid transfer convergence, achieving 0.855 mAP@0.5 at epoch 15. These empirical insights delineate clear architectural selection "
    "criteria for precision agriculture and robotic harvesting systems."
)

# Section VII: References
add_p("References", style="Heading 1", space_before=12, space_after=4)
refs = [
    "[1] Y. Jiang, L. Li, C. Chen, X. Zhang, and Z. Qiu, \"DeepFlower: A large-scale cotton flower dataset for automated flowering pattern analysis in field conditions,\" *Computers and Electronics in Agriculture*, vol. 178, p. 105745, 2020.",
    "[2] H. Yu, Z. Liu, X. Shen, and J. Zhang, \"YNU Flower: A commercial flower dataset for fine-grained classification and object detection in precision agriculture,\" *IEEE Access*, vol. 12, pp. 45120-45132, 2024.",
    "[3] M.-E. Nilsback and A. Zisserman, \"Delving into flower segmentation,\" in *Proc. British Machine Vision Conference (BMVC)*, 2007, pp. 55.1-55.10.",
    "[4] D. Singh, N. Jain, P. Jain, P. Kayal, S. Kumawat, and N. Batra, \"PlantDoc: A dataset for visual plant disease detection in the wild,\" in *Proc. 7th ACM IKDD CoDS and 25th COMAD*, 2020, pp. 249-253.",
    "[5] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, \"You Only Look Once: Unified, real-time object detection,\" in *Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 779-788.",
    "[6] C.-Y. Wang, A. Bochkovskiy, and H.-Y. M. Liao, \"YOLOv7: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors,\" in *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2023, pp. 7464-7475.",
    "[7] Ultralytics, \"Ultralytics YOLOv8 Documentation and Software Repository,\" 2023. [Online]. Available: https://github.com/ultralytics/ultralytics.",
    "[8] C.-Y. Wang, I.-H. Yeh, and H.-Y. M. Liao, \"YOLOv9: Learning what you want to learn using programmable gradient information,\" *arXiv preprint arXiv:2402.13616*, 2024.",
    "[9] A. Wang, H. Chen, L. Liu, K. Chen, Z. Lin, J. Han, and G. Ding, \"YOLOv10: Real-time end-to-end object detection,\" *arXiv preprint arXiv:2405.14458*, 2024.",
    "[10] Ultralytics, \"Ultralytics YOLO11 Model Release and Technical Notes,\" 2024. [Online]. Available: https://docs.ultralytics.com/models/yolo11/.",
    "[11] G. Jocher, J. Qiu, M. Liu, S. Lyu, F. C. Akyon, and M. E. Kalfaoglu, \"Ultralytics YOLO26: Unified real-time end-to-end vision models,\" *arXiv preprint arXiv:2606.03748*, 2026.",
    "[12] T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár, and C. L. Zitnick, \"Microsoft COCO: Common objects in context,\" in *Proc. European Conference on Computer Vision (ECCV)*, 2014, pp. 740-755.",
    "[13] M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, and A. Zisserman, \"The Pascal Visual Object Classes (VOC) Challenge,\" *International Journal of Computer Vision*, vol. 88, no. 2, pp. 303-338, 2010.",
    "[14] M.-E. Nilsback and A. Zisserman, \"A visual vocabulary for flower classification,\" in *Proc. IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)*, 2006, pp. 1447-1454.",
    "[15] M.-E. Nilsback and A. Zisserman, \"Automated flower classification over a large number of classes,\" in *Proc. 6th Indian Conference on Computer Vision, Graphics & Image Processing (ICVGIP)*, 2008, pp. 722-729."
]

for ref_text in refs:
    text = ref_text.split("] ", 1)[1]  # style auto-numbers "[%1]", so drop the typed "[n] "
    p_ref = add_p(style="references", space_after=2)
    for i, part in enumerate(text.split("*")):
        if part:
            p_ref.add_run(part).italic = bool(i % 2)

# The template's trailing sectPr closes the last section; force 2 columns for the tail pages.
tail_cols = body.find(qn('w:sectPr')).find(qn('w:cols'))
tail_cols.set(qn('w:num'), "2")
tail_cols.set(qn('w:space'), "18pt")

out_docx = Path("paper/flower_detect_ieee_conference.docx")
doc.save(out_docx)
print(f"Successfully generated {out_docx} (size {out_docx.stat().st_size} bytes)")
