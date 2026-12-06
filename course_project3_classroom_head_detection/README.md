# Project 3: Classroom Head Detection (`course_project3_classroom_head_detection`)

An end-to-end **object detection** project on a 1,300-image classroom dataset: build a browser annotation tool, audit annotation quality, evaluate a YOLO head detector, fine-tune it on classroom scenes, compare before/after performance, and run it live on a USB webcam.

- **Model**: YOLOv8n one-stage detector (3.01M parameters, 129 layers), class `head`
- **Hardware**: Apple M4, MPS acceleration (16 GB unified memory)
- **Baseline → Fine-tuned**: recall **24.47% → 86.96%**, AP50 **45.17% → 88.13%**, AP50-95 **13.66% → 37.72%**
- **Web application**: Flask annotation + inspection + inference studio on port **5055**

Documentation:
- [Presentation Guide & Defense Prep](./PRESENTATION_GUIDE.md)
- [Model Comparison Table (Task 5)](./reports/model_comparison_results.md)
- [Annotation Inspection Log (Task 2)](./reports/annotation_inspection_log.md)

---

## Results (150 fixed classroom test images, conf = 0.25, IoU = 0.50)

| Metric | Starting Detector (Baseline) | Fine-tuned (Champion) | Delta |
| :--- | :---: | :---: | :---: |
| Precision | 0.7891 | 0.7800 | −0.9% |
| Recall | 0.2447 | **0.8696** | **+62.5 pts** |
| AP50 | 0.4517 | **0.8813** | **+43.0 pts** |
| AP50:95 (COCO) | 0.1366 | **0.3772** | **+24.1 pts** |
| Latency / image (MPS) | 160.05 ms (6.2 FPS) | **47.33 ms (21.1 FPS)** | **3.4× faster** |

The starting checker is precise but extremely conservative: it finds only a quarter of the heads (24.5% recall) because back-row and partly occluded heads sit outside its training distribution. Classroom fine-tuning keeps precision essentially flat while recovering the missing heads, and trims latency because far fewer low-confidence candidates survive post-processing.

---

## Repository Structure

```text
course_project3_classroom_head_detection/
├── app/
│   ├── server.py                        # Flask API: annotation, inspection, inference, webcam stream
│   ├── upload_portal.py                 # Sandboxed streaming upload portal with quota ledger
│   └── static/
│       ├── index.html                   # Annotation & inference studio UI
│       ├── app.js                       # Canvas engine (zoom / pan / draw / edit / save)
│       ├── style.css                    # Dark-mode styling
│       ├── presentation.html            # Slide deck (Task 1–6 narrative)
│       └── upload.html                  # Upload portal UI
├── scripts/
│   ├── data_checks.py                   # Dataset integrity & duplicate-box collision check
│   ├── prepare_dataset.py               # Non-destructive label merge for training
│   ├── inspect_and_annotate.py          # 50-image quality inspection & screenshot generator
│   ├── iou_matching.py                  # IoU, bipartite matcher, AP calculator + demo figure
│   ├── eval_pipeline.py                 # Task 3 & 5 benchmark on the 150 test images
│   ├── train_yolo.py                    # Task 4 fine-tuning / controlled experiment pipeline
│   ├── train_baseline_and_final.py      # Baseline + final checkpoint training runner
│   ├── webcam_demo.py                   # Task 6 real-time USB webcam demonstration
│   ├── generate_5_comparisons.py        # Before/after prediction panels
│   └── generate_presentation.py         # Rebuilds the HTML presentation deck
├── models/
│   └── final_classroom_model.pt         # Champion checkpoint produced by this project
├── reports/
│   ├── model_comparison_results.md/.json# Task 5 comparison table
│   ├── annotation_inspection_log.md/.csv# Task 2 log (50 inspected images)
│   ├── iou_matching_demo.png            # TP / FP / FN matching visual demo
│   ├── presentation.html                # Copy of the slide deck
│   ├── 5_comparison_examples/           # Baseline vs fine-tuned prediction panels
│   ├── baseline_samples/                # Baseline predictions on sample images
│   ├── my_trained_samples/              # Fine-tuned predictions on the same images
│   ├── finetuned_samples/               # Additional fine-tuned outputs
│   └── inspection_screenshots/          # Before/after annotation screenshots (6 sampled)
└── dataset/
    ├── README.txt, classes.txt          # Dataset description and class list
    ├── data_classroom.yaml              # Classroom split config
    ├── data_mixed.yaml                  # Mixed split config
    ├── data_general.yaml                # General-scene split config
    ├── dataset_stats.json               # Box / image statistics
    ├── split_manifest.csv               # Fixed train / val / test assignment
    └── labels_corrected/                # Task 2 corrections (originals untouched)
```

**Not included in this repository:** the instructor-supplied images and original annotations (use your own copy of the course dataset), the instructor-supplied starting checkpoint, and any third-party model weights. The `.yaml` files point at `path: .`, so drop the dataset folder in place and the splits resolve as-is.

---

## Quick Start

```bash
# Environment
conda activate pytorch_env
pip install flask pillow opencv-python matplotlib pyyaml ultralytics
```

### Task 1 — Annotation & inspection studio

```bash
export ACCESS_CODE=<your-passcode>          # the API fails closed without it
python app/server.py
```

Open `http://127.0.0.1:5055`.

Controls: `A` / `D` or arrow keys to step images; drag on empty space to draw a `head` box; click a box to reveal 8 resize handles; `Delete` / `Backspace` to remove; mouse wheel to zoom at cursor; `Space` + drag to pan. **Save Labels** writes to `dataset/labels_corrected/` and never overwrites the supplied annotations.

### Task 2 — Integrity check and 50-image audit

```bash
python scripts/data_checks.py            # 1,300 images / 38,031 boxes: overflow, size, collisions
python scripts/inspect_and_annotate.py   # writes reports/annotation_inspection_log.{md,csv} + screenshots
```

### Task 3 — IoU / matching demonstration

```bash
python scripts/iou_matching.py           # prints TP/FP/FN maths, saves reports/iou_matching_demo.png
```

### Task 4 — Fine-tuning

```bash
python scripts/train_baseline_and_final.py   # baseline eval -> fine-tune -> final checkpoint
python scripts/train_yolo.py                 # controlled ablation variants
```

### Task 5 — Comparison benchmark

```bash
python scripts/eval_pipeline.py          # 150 test images: Precision / Recall / AP50 / AP50:95 / latency
```

### Task 6 — Live webcam

```bash
python scripts/webcam_demo.py            # OpenCV window, live confidence filtering
```

---

## Notes on Security and Data

- The access passcode is **never** stored in this repository. Set `ACCESS_CODE` (studio API) and `UPLOAD_ACCESS_CODE` (upload portal) as environment variables before starting the server.
- The dataset images, the instructor's starting checkpoint and a colleague's optimized checkpoint are **not redistributed** here. Only this project's own trained checkpoint is shipped, so reviewers can reproduce Task 5 from a fresh dataset copy.
- The upload portal writes into `isolated_uploads/` next to the project root (override with `WSL_ISOLATED_UPLOAD_DIR`), and its bandwidth ledger keeps uploads from filling the disk.
