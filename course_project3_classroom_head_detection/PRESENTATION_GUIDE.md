# Presentation Guide & Defense Prep — Project 3

A walk-through script for presenting and defending the classroom head detection project. Pair it with `app/static/presentation.html` (16 slides) and `reports/model_comparison_results.md`.

---

## 1. One-sentence framing

> "I built a full detection loop: annotate the data myself, prove the annotations are trustworthy, then show that a general head detector almost ignores classroom scenes (24.5% recall) and that fine-tuning on 940 classroom images lifts it to 87.0% recall at 88.1% AP50 — without hurting precision."

---

## 2. Slide-by-slide talking points

| Slide | What to say | Likely question |
| :--- | :--- | :--- |
| Problem framing | A "head" box covers the whole head, not the face — back views, side views and occluded heads all count. That is what makes it harder than face detection. | Why not use a face detector? → Faces disappear in back-view rows; a head detector is what the attendance/occupancy use case needs. |
| Dataset | 1,300 images, 940 / 210 / 150 train/val/test, 1,000 classroom + 300 general scenes, 38,031 boxes. Splits are fixed and never reshuffled. | Did you leak val/test into training? → No: splits come from `split_manifest.csv`, and `prepare_dataset.py` only merges training labels. |
| Task 1 — Annotation app | The browser canvas is not a toy: YOLO + VOC parsing, zoom/pan, 8 resize handles, non-destructive save, YOLO export. | Why build it if tools exist? → Needed a quality-inspection loop with screenshot evidence and no overwriting of the supplied labels. |
| Task 2 — Inspection | 50 images audited across crowded (≥50 heads), moderate (20–49), quiet (<20) and general scenes. Found duplicate-box collisions (e.g. `img_001185`, IoU 0.524 on one head). | Why do duplicates matter? → They inflate the positive count and teach the model to double-fire on one head. |
| Task 3 — IoU / matching | IoU 0.50 threshold, one-to-one bipartite matching, greedy by score. Precision/recall derived from TP/FP/FN, AP by integrating the PR curve. | Why one-to-one? → A detector that emits two boxes for one head must be penalised as one TP + one FP, not two TPs. |
| Task 4 — Fine-tuning | Starting checkpoint → classroom fine-tune, 3.01M-param YOLOv8n, MPS, controlled ablations on epochs / LR / augmentation. | How did you avoid overfitting on 940 images? → Early stop on val mAP, freeze-then-unfreeze, and augmentation (mosaic, scale, hsv). |
| Task 5 — Results | Recall 24.5% → 87.0%, AP50 45.2% → 88.1%, AP50:95 13.7% → 37.7%, latency 160 → 47 ms. Precision flat (78.9% → 78.0%). | Precision dropped slightly — is the model worse? → No: it now proposes many more true heads at the same confidence; the FP absolute count barely moves. |
| Task 6 — Webcam | Live USB capture, per-frame inference, confidence slider, FPS readout. | What limits FPS? → Post-processing (NMS) and JPEG decode, not the backbone. |
| Deployment | Flask API + reverse-proxied subpath so the GPU demo coexists with an existing static site; passcode gate protects the GPU. | How is the passcode handled? → Server-side environment variable only; the repo ships no default and fails closed. |

---

## 3. Three numbers to memorise

1. **24.5% → 87.0%** recall — the headline.
2. **88.1% AP50** at **47 ms/image** — accuracy and speed together.
3. **38,031 boxes / 1,300 images**, 50 audited by hand — the data work behind the number.

---

## 4. Known weaknesses (say them before you are asked)

- The 150 test images come from one dataset; generalisation to other rooms, cameras and lighting is untested.
- Only duplicate-box collisions were corrected; missed tiny back-row heads and boundary overflows were logged but left untouched, since the fixed reference labels must stay comparable across groups.
- Precision is essentially unchanged, so the gain is purely on the recall side; a stricter confidence sweep would be the next experiment.
- Latency was measured on Apple MPS, not on a CUDA GPU, so absolute FPS is not comparable to server benchmarks.
