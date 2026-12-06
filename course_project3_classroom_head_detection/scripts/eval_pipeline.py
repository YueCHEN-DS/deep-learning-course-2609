#!/usr/bin/env python3
"""
Model Evaluation Pipeline for Baseline & Fine-Tuned Checkpoints
Task 3 & Task 5 Implementation:
- Evaluates model on the 150 classroom test images.
- Measures inference latency (batch size 1, with GPU/CPU warmup).
- Calculates Precision and Recall at confidence 0.25 and IoU 0.50.
- Calculates AP50 and AP50 to 95.
- Exports visual prediction comparisons on 5 representative test images.
- Outputs the required comparison table.
"""

import os
import sys
import time
import argparse
import glob
import cv2  # Must be imported first to avoid macOS OpenMP deadlock
import numpy as np
from PIL import Image, ImageDraw

from iou_matching import compute_box_iou, match_predictions_to_ground_truth, compute_ap

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TEST_IMAGES_DIR = os.path.join(DATASET_DIR, "images", "classroom", "test")
TEST_LABELS_DIR = os.path.join(DATASET_DIR, "labels", "classroom", "test")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

def load_ground_truth(label_path, img_w, img_h):
    gt_boxes = []
    if not os.path.exists(label_path):
        return gt_boxes
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                cls_id = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
                xmin = (xc - w / 2.0) * img_w
                ymin = (yc - h / 2.0) * img_h
                xmax = (xc + w / 2.0) * img_w
                ymax = (yc + h / 2.0) * img_h
                gt_boxes.append([xmin, ymin, xmax, ymax])
    return gt_boxes

def evaluate_model(model_path, device="cpu", img_sz=640, output_prefix="baseline"):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Ultralytics library not found. Install via 'pip install ultralytics'.")
        return None

    print("=" * 70)
    print(f"EVALUATING MODEL: {model_path}")
    print(f"Device: {device} | Image Size: {img_sz} | Output: {output_prefix}")
    print("=" * 70)

    model = YOLO(model_path)
    test_images = sorted(glob.glob(os.path.join(TEST_IMAGES_DIR, "*.jpg")))
    print(f"Loaded {len(test_images)} test images from {TEST_IMAGES_DIR}")

    # 1. Warm-up (as required by Task 5)
    print("Warming up model with batch size 1...")
    warmup_img = np.zeros((img_sz, img_sz, 3), dtype=np.uint8)
    for _ in range(10):
        _ = model.predict(warmup_img, imgsz=img_sz, device=device, verbose=False)

    # 2. Benchmark Inference Speed
    latencies = []
    all_predictions = {}
    all_ground_truths = {}

    print("Running inference and measuring latency...")
    for img_path in test_images:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        with Image.open(img_path) as im:
            w, h = im.size

        # Time the forward pass and postprocessing
        t0 = time.perf_counter()
        results = model.predict(img_path, conf=0.01, imgsz=img_sz, device=device, verbose=False)[0]
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0) # in ms

        # Collect detections
        boxes_xyxy = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()

        all_predictions[stem] = {"boxes": boxes_xyxy, "scores": scores, "w": w, "h": h}
        gt_path = os.path.join(TEST_LABELS_DIR, f"{stem}.txt")
        all_ground_truths[stem] = load_ground_truth(gt_path, w, h)

    avg_latency = np.mean(latencies)
    print(f"Average processing time per image: {avg_latency:.2f} ms ({1000.0 / avg_latency:.1f} FPS)")

    # 3. Precision & Recall @ conf 0.25, IoU 0.50
    total_tp = 0
    total_fp = 0
    total_gt = sum(len(gts) for gts in all_ground_truths.values())

    for stem, pred_data in all_predictions.items():
        gts = all_ground_truths[stem]
        preds = pred_data["boxes"]
        scores = pred_data["scores"]

        # Filter at conf >= 0.25
        mask = scores >= 0.25
        filt_preds = preds[mask]
        filt_scores = scores[mask]

        tp_list, fp_list, _, _ = match_predictions_to_ground_truth(
            gts, filt_preds, filt_scores, iou_threshold=0.50
        )
        total_tp += sum(tp_list)
        total_fp += sum(fp_list)

    precision_25 = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall_25 = total_tp / total_gt if total_gt > 0 else 0.0

    # 4. Multi-threshold AP (AP50 and AP50-95)
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    ap_per_iou = []

    for iou_th in iou_thresholds:
        # Aggregate all predictions across the entire test set
        global_tp = []
        global_fp = []
        global_scores = []

        for stem, pred_data in all_predictions.items():
            gts = all_ground_truths[stem]
            preds = pred_data["boxes"]
            scores = pred_data["scores"]

            tp_list, fp_list, _, _ = match_predictions_to_ground_truth(
                gts, preds, scores, iou_threshold=iou_th
            )
            global_tp.extend(tp_list)
            global_fp.extend(fp_list)
            global_scores.extend(scores)

        # Sort all matched preds by score descending
        if len(global_scores) > 0:
            sort_idx = np.argsort(-np.array(global_scores))
            sorted_tp = np.array(global_tp)[sort_idx]
            sorted_fp = np.array(global_fp)[sort_idx]
            ap = compute_ap(sorted_tp, sorted_fp, total_gt)
        else:
            ap = 0.0
        ap_per_iou.append(ap)

    ap50 = ap_per_iou[0]
    ap50_95 = float(np.mean(ap_per_iou))

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS SUMMARY")
    print("=" * 50)
    print(f"Precision @ conf 0.25 : {precision_25:.4f} ({precision_25 * 100:.1f}%)")
    print(f"Recall    @ conf 0.25 : {recall_25:.4f} ({recall_25 * 100:.1f}%)")
    print(f"AP50                  : {ap50:.4f} ({ap50 * 100:.1f}%)")
    print(f"AP50 to 95            : {ap50_95:.4f} ({ap50_95 * 100:.1f}%)")
    print(f"Latency per image     : {avg_latency:.2f} ms")
    print("=" * 50)

    # 5. Render 5 Baseline Comparison Examples
    five_sample_stems = ["img_000007", "img_000014", "img_000021", "img_000035", "img_000049"]
    out_dir = os.path.join(REPORTS_DIR, f"{output_prefix}_samples")
    os.makedirs(out_dir, exist_ok=True)

    for stem in five_sample_stems:
        if stem not in all_predictions:
            continue
        img_p = os.path.join(TEST_IMAGES_DIR, f"{stem}.jpg")
        with Image.open(img_p) as im:
            im = im.convert("RGB")
            draw = ImageDraw.Draw(im)

            # Draw Ground Truth in Cyan
            for gt in all_ground_truths[stem]:
                draw.rectangle(gt, outline=(56, 189, 248), width=2)

            # Draw Predictions in Lime (conf >= 0.25)
            preds = all_predictions[stem]["boxes"]
            scores = all_predictions[stem]["scores"]
            for p_box, sc in zip(preds, scores):
                if sc >= 0.25:
                    draw.rectangle(list(p_box), outline=(34, 197, 94), width=2)

            im.save(os.path.join(out_dir, f"{stem}_evaluated.jpg"))

    print(f"Saved sample visualizations in {out_dir}")
    return {
        "precision": precision_25,
        "recall": recall_25,
        "ap50": ap50,
        "ap50_95": ap50_95,
        "latency_ms": avg_latency
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Head Detector on Classroom Test Set")
    parser.add_argument("--model", type=str, required=True, help="Path to YOLO checkpoint weights (.pt)")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu, mps, or cuda)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference resolution")
    parser.add_argument("--prefix", type=str, default="baseline", help="Output prefix name")
    args = parser.parse_args()

    evaluate_model(args.model, device=args.device, img_sz=args.imgsz, output_prefix=args.prefix)
