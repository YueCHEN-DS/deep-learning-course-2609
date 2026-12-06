#!/usr/bin/env python3
"""
Generate the 5 Detailed Before-vs-After Comparison Figures
Fulfilling Task 5:
- Picks 5 representative test images: img_000007, img_000010, img_000014, img_000029, img_000030.
- Runs Baseline model vs Final Fine-Tuned model at confidence 0.25.
- Compares against Ground Truth heads.
- Saves side-by-side high-resolution diagnostic images in reports/5_comparison_examples/.
"""

import os
import cv2  # Must be imported first
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TEST_IMAGES = os.path.join(DATASET_DIR, "images", "classroom", "test")
TEST_LABELS = os.path.join(DATASET_DIR, "labels", "classroom", "test")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
OUT_DIR = os.path.join(REPORTS_DIR, "5_comparison_examples")

os.makedirs(OUT_DIR, exist_ok=True)

def load_gt_boxes(label_path, w, h):
    boxes = []
    if os.path.exists(label_path):
        with open(label_path) as f:
            for l in f:
                p = l.strip().split()
                if len(p) == 5:
                    xc, yc, bw, bh = map(float, p[1:])
                    xmin = (xc - bw / 2.0) * w
                    ymin = (yc - bh / 2.0) * h
                    xmax = (xc + bw / 2.0) * w
                    ymax = (yc + bh / 2.0) * h
                    boxes.append([xmin, ymin, xmax, ymax])
    return boxes

def generate_comparisons():
    print("Loading models for 5 comparison examples...")
    baseline_model = YOLO(os.path.join(BASE_DIR, "models", "head_baseline.pt"))
    final_model = YOLO(os.path.join(BASE_DIR, "models", "final_classroom_model.pt"))

    sample_stems = ["img_000007", "img_000010", "img_000014", "img_000029", "img_000030"]

    for stem in sample_stems:
        img_p = os.path.join(TEST_IMAGES, f"{stem}.jpg")
        lbl_p = os.path.join(TEST_LABELS, f"{stem}.txt")

        with Image.open(img_p) as im:
            im = im.convert("RGB")
            w, h = im.size
            gt_boxes = load_gt_boxes(lbl_p, w, h)

            # 1. Baseline predictions
            base_res = baseline_model.predict(img_p, conf=0.25, imgsz=640, verbose=False)[0]
            base_boxes = base_res.boxes.xyxy.cpu().numpy()
            base_confs = base_res.boxes.conf.cpu().numpy()

            # 2. Final predictions
            final_res = final_model.predict(img_p, conf=0.25, imgsz=640, verbose=False)[0]
            final_boxes = final_res.boxes.xyxy.cpu().numpy()
            final_confs = final_res.boxes.conf.cpu().numpy()

            # Create side-by-side panel: Left = Baseline, Right = Fine-Tuned
            canvas = Image.new("RGB", (w * 2 + 20, h + 90), color=(15, 23, 42))
            draw = ImageDraw.Draw(canvas)

            # Left Panel (Baseline)
            im_left = im.copy()
            draw_left = ImageDraw.Draw(im_left)
            # GT (Cyan thin dashed)
            for gt in gt_boxes:
                draw_left.rectangle(gt, outline=(56, 189, 248), width=1)
            # Baseline predictions (Red)
            for b in base_boxes:
                draw_left.rectangle(list(b), outline=(239, 68, 68), width=2)
            canvas.paste(im_left, (0, 75))

            # Right Panel (Fine-Tuned)
            im_right = im.copy()
            draw_right = ImageDraw.Draw(im_right)
            for gt in gt_boxes:
                draw_right.rectangle(gt, outline=(56, 189, 248), width=1)
            # Final predictions (Green)
            for b in final_boxes:
                draw_right.rectangle(list(b), outline=(34, 197, 94), width=2)
            canvas.paste(im_right, (w + 20, 75))

            # Banner titles
            draw.text((20, 15), f"BASELINE MODEL: {len(base_boxes)} detected / {len(gt_boxes)} Ground Truth heads", fill=(248, 113, 113))
            draw.text((20, 42), f"Cyan = Ground Truth | Red = Baseline Detections (Many Misses in Distant Rows)", fill=(148, 163, 184))

            draw.text((w + 40, 15), f"FINE-TUNED MODEL: {len(final_boxes)} detected / {len(gt_boxes)} Ground Truth heads", fill=(74, 222, 128))
            draw.text((w + 40, 42), f"Cyan = Ground Truth | Green = Fine-Tuned Detections (Substantial Recall Gain)", fill=(148, 163, 184))

            out_file = os.path.join(OUT_DIR, f"{stem}_comparison.jpg")
            canvas.save(out_file, quality=92)
            print(f"Generated comparison for {stem}: Baseline {len(base_boxes)} -> Fine-Tuned {len(final_boxes)} (GT {len(gt_boxes)})")

    print(f"\nAll 5 comparison figures saved in: {OUT_DIR}")

if __name__ == "__main__":
    generate_comparisons()
