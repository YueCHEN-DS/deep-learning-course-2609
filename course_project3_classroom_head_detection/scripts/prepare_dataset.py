#!/usr/bin/env python3
"""
Dataset Preparation Script for YOLO Training
Merges original annotations with Task 2 corrected annotations non-destructively
into dataset/labels_integrated/ for clean fine-tuning with Ultralytics YOLO.
"""

import os
import shutil
import glob

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
ORIG_LABELS = os.path.join(DATASET_DIR, "labels")
CORR_LABELS = os.path.join(DATASET_DIR, "labels_corrected")
INTEG_LABELS = os.path.join(DATASET_DIR, "labels_integrated")

def prepare_integrated_dataset():
    print("Preparing integrated dataset labels for YOLO training...")
    if os.path.exists(INTEG_LABELS):
        shutil.rmtree(INTEG_LABELS)
    shutil.copytree(ORIG_LABELS, INTEG_LABELS)

    # Overwrite with corrected labels
    corrected_files = glob.glob(os.path.join(CORR_LABELS, "**", "*.txt"), recursive=True)
    count = 0
    for corr_p in corrected_files:
        rel = os.path.relpath(corr_p, CORR_LABELS)
        dest = os.path.join(INTEG_LABELS, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy2(corr_p, dest)
        count += 1

    print(f"Successfully integrated {count} corrected training label files into:")
    print(f"  {INTEG_LABELS}")
    print("Original labels remain untouched in dataset/labels/.")

if __name__ == "__main__":
    prepare_integrated_dataset()
