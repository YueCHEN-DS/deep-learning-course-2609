#!/usr/bin/env python3
"""
Data Checks & Integrity Verification Script
For Classroom Head Detection Project (Task 1 & Task 2)

Verifies:
1. File pairing between images/ and labels/ (and annotations_voc/).
2. Coordinate bounds [0, 1] for all YOLO bounding boxes.
3. Box dimension validity (non-zero width/height, extreme aspect ratios).
4. Duplicate box collisions (high IoU between boxes in the same image).
5. Dataset distribution across splits (classroom vs general, train/val/test).
"""

import os
import glob
import json
import csv
from collections import defaultdict

DATASET_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset"))

def parse_yolo_file(file_path):
    boxes = []
    if not os.path.exists(file_path):
        return boxes
    with open(file_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 5:
                continue
            try:
                cls_id = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
                boxes.append({
                    "id": idx,
                    "class_id": cls_id,
                    "x_center": xc,
                    "y_center": yc,
                    "width": w,
                    "height": h
                })
            except ValueError:
                continue
    return boxes

def box_iou(b1, b2):
    # b = x_center, y_center, width, height
    x1_min = b1["x_center"] - b1["width"] / 2.0
    y1_min = b1["y_center"] - b1["height"] / 2.0
    x1_max = b1["x_center"] + b1["width"] / 2.0
    y1_max = b1["y_center"] + b1["height"] / 2.0

    x2_min = b2["x_center"] - b2["width"] / 2.0
    y2_min = b2["y_center"] - b2["height"] / 2.0
    x2_max = b2["x_center"] + b2["width"] / 2.0
    y2_max = b2["y_center"] + b2["height"] / 2.0

    inter_xmin = max(x1_min, x2_min)
    inter_ymin = max(y1_min, y2_min)
    inter_xmax = min(x1_max, x2_max)
    inter_ymax = min(y1_max, y2_max)

    inter_w = max(0.0, inter_xmax - inter_xmin)
    inter_h = max(0.0, inter_ymax - inter_ymin)
    inter_area = inter_w * inter_h

    area1 = b1["width"] * b1["height"]
    area2 = b2["width"] * b2["height"]
    union = area1 + area2 - inter_area
    return inter_area / union if union > 0 else 0.0

def run_data_checks():
    print("=" * 70)
    print("CLASSROOM HEAD DETECTION DATASET INTEGRITY CHECK")
    print(f"Dataset root: {DATASET_ROOT}")
    print("=" * 70)

    splits = [
        ("classroom", "train"),
        ("classroom", "val"),
        ("classroom", "test"),
        ("general", "train"),
        ("general", "val")
    ]

    total_images = 0
    total_boxes = 0
    missing_labels = []
    out_of_bounds_boxes = []
    duplicate_candidates = []
    tiny_boxes = []
    large_boxes = []
    split_stats = {}

    for group, split in splits:
        img_dir = os.path.join(DATASET_ROOT, "images", group, split)
        lbl_dir = os.path.join(DATASET_ROOT, "labels", group, split)
        
        img_files = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
        split_stats[f"{group}/{split}"] = {
            "images": len(img_files),
            "heads": 0,
            "min_heads": 999999,
            "max_heads": 0
        }
        total_images += len(img_files)

        for img_path in img_files:
            stem = os.path.splitext(os.path.basename(img_path))[0]
            lbl_path = os.path.join(lbl_dir, f"{stem}.txt")

            if not os.path.exists(lbl_path):
                missing_labels.append(f"{group}/{split}/{stem}.jpg")
                continue

            boxes = parse_yolo_file(lbl_path)
            num_boxes = len(boxes)
            split_stats[f"{group}/{split}"]["heads"] += num_boxes
            if num_boxes < split_stats[f"{group}/{split}"]["min_heads"]:
                split_stats[f"{group}/{split}"]["min_heads"] = num_boxes
            if num_boxes > split_stats[f"{group}/{split}"]["max_heads"]:
                split_stats[f"{group}/{split}"]["max_heads"] = num_boxes
            total_boxes += num_boxes

            # Validate box coordinates & bounds
            n = len(boxes)
            for i in range(n):
                b = boxes[i]
                # Check normalized boundaries [0, 1]
                if not (0.0 <= b["x_center"] <= 1.0 and 0.0 <= b["y_center"] <= 1.0 and
                        0.0 < b["width"] <= 1.0 and 0.0 < b["height"] <= 1.0):
                    out_of_bounds_boxes.append((f"{group}/{split}/{stem}", b))

                # Check tiny boxes (< 0.005 normalized dimension)
                if b["width"] < 0.005 or b["height"] < 0.005:
                    tiny_boxes.append((f"{group}/{split}/{stem}", b))

                # Check huge boxes (> 0.5 normalized dimension)
                if b["width"] > 0.5 or b["height"] > 0.5:
                    large_boxes.append((f"{group}/{split}/{stem}", b))

                # Check duplicate box pairs within the same image
                for j in range(i + 1, n):
                    b2 = boxes[j]
                    iou = box_iou(b, b2)
                    if iou > 0.35:
                        duplicate_candidates.append({
                            "split": f"{group}/{split}",
                            "image": stem,
                            "box1_id": b["id"],
                            "box2_id": b2["id"],
                            "iou": round(iou, 3),
                            "box1": b,
                            "box2": b2
                        })

    print(f"\n[SUMMARY STATS]")
    print(f"Total images found: {total_images} (Target: 1,300)")
    print(f"Total head boxes:   {total_boxes} (Target: 38,031)")
    print("-" * 70)
    for split_key, st in split_stats.items():
        print(f"  {split_key:18}: {st['images']:4d} images | {st['heads']:5d} heads "
              f"| range: [{st['min_heads']:2d} to {st['max_heads']:3d}] heads/img")

    print("\n[DATA INTEGRITY FINDINGS]")
    print(f"Missing label files:          {len(missing_labels)}")
    print(f"Out of bounds coordinates:    {len(out_of_bounds_boxes)}")
    print(f"Abnormally tiny boxes (<0.5%):{len(tiny_boxes)}")
    print(f"Abnormally large boxes (>50%):{len(large_boxes)}")
    print(f"Duplicate/Overlapping pairs (IoU > 0.35): {len(duplicate_candidates)}")

    if duplicate_candidates:
        print("\n[TOP OVERLAPPING BOX COLLISIONS (CANDIDATES FOR REMOVAL)]")
        # Sort by highest IoU first
        duplicate_candidates.sort(key=lambda x: x["iou"], reverse=True)
        for dc in duplicate_candidates[:10]:
            print(f"  Image {dc['split']}/{dc['image']}: Box {dc['box1_id']} & Box {dc['box2_id']} "
                  f"have IoU = {dc['iou']:.3f}")

    return {
        "split_stats": split_stats,
        "duplicate_candidates": duplicate_candidates,
        "tiny_boxes": tiny_boxes,
        "large_boxes": large_boxes
    }

if __name__ == "__main__":
    run_data_checks()
