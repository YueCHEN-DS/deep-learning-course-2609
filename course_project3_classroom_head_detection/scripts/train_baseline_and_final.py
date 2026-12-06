#!/usr/bin/env python3
"""
Full Autonomous Training & Evaluation Pipeline
Orchestrates:
1. Training Baseline Head Detector on general scenes (data_general.yaml).
2. Evaluating Baseline on the 150 classroom test images (Task 3).
3. Fine-Tuning Classroom Model on classroom training images (data_classroom.yaml) (Task 4).
4. Evaluating Fine-Tuned Model on the 150 classroom test images (Task 5).
5. Outputting the official Before vs After Comparison Table.
"""

import os
import sys
import json
import time
import cv2  # Must be imported first
import numpy as np
from ultralytics import YOLO

from eval_pipeline import evaluate_model
from prepare_dataset import prepare_integrated_dataset

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

def train_baseline_detector(device="mps", epochs=15):
    print("\n" + "=" * 70)
    print("STEP 1: PREPARING & TRAINING BASELINE HEAD DETECTOR (DATA_GENERAL.YAML)")
    print("=" * 70)
    general_yaml = os.path.join(DATASET_DIR, "data_general.yaml")

    # Start from yolov8n base architecture
    model = YOLO("yolov8n.pt")
    
    # Train on general scene images only (240 train, 60 val)
    # Output class is single class: head (ID 0)
    results = model.train(
        data=general_yaml,
        epochs=epochs,
        batch=16,
        imgsz=640,
        device=device,
        project=os.path.join(BASE_DIR, "runs", "train"),
        name="baseline_head_detector",
        seed=42,
        workers=2,
        verbose=True
    )

    baseline_best = os.path.join(BASE_DIR, "runs", "train", "baseline_head_detector", "weights", "best.pt")
    target_baseline = os.path.join(MODELS_DIR, "head_baseline.pt")
    if os.path.exists(baseline_best):
        import shutil
        shutil.copy2(baseline_best, target_baseline)
        print(f"Baseline model checkpoint saved to: {target_baseline}")
        return target_baseline
    else:
        raise RuntimeError(f"Could not find trained baseline weights at {baseline_best}")

def finetune_classroom_detector(baseline_weights, device="mps", epochs=20):
    print("\n" + "=" * 70)
    print("STEP 3: FINE-TUNING ON CLASSROOM IMAGES (TASK 4)")
    print("=" * 70)

    # 1. Prepare integrated dataset with Task 2 corrections
    prepare_integrated_dataset()

    classroom_yaml = os.path.join(DATASET_DIR, "data_classroom.yaml")

    # Start strictly from the baseline checkpoint
    model = YOLO(baseline_weights)

    results = model.train(
        data=classroom_yaml,
        epochs=epochs,
        batch=16,
        imgsz=640,
        lr0=0.01,
        device=device,
        project=os.path.join(BASE_DIR, "runs", "train"),
        name="classroom_finetuned",
        seed=42,
        workers=2,
        verbose=True
    )

    finetuned_best = os.path.join(BASE_DIR, "runs", "train", "classroom_finetuned", "weights", "best.pt")
    target_final = os.path.join(MODELS_DIR, "final_classroom_model.pt")
    if os.path.exists(finetuned_best):
        import shutil
        shutil.copy2(finetuned_best, target_final)
        print(f"Final classroom model saved to: {target_final}")
        return target_final
    else:
        raise RuntimeError(f"Could not find fine-tuned weights at {finetuned_best}")

def run_full_pipeline(device="mps", baseline_epochs=12, finetune_epochs=18):
    start_total_time = time.time()

    # 1. Train Baseline
    baseline_path = train_baseline_detector(device=device, epochs=baseline_epochs)

    # 2. Evaluate Baseline on 150 Classroom Test Images (Task 3)
    print("\n" + "=" * 70)
    print("STEP 2: EVALUATING BASELINE MODEL ON 150 CLASSROOM TEST IMAGES (TASK 3)")
    print("=" * 70)
    baseline_metrics = evaluate_model(
        baseline_path,
        device=device,
        img_sz=640,
        output_prefix="baseline"
    )

    # 3. Fine-Tune on Classroom Data (Task 4)
    final_path = finetune_classroom_detector(
        baseline_path,
        device=device,
        epochs=finetune_epochs
    )

    # 4. Evaluate Fine-Tuned Model on 150 Classroom Test Images (Task 5)
    print("\n" + "=" * 70)
    print("STEP 4: EVALUATING FINE-TUNED MODEL ON 150 CLASSROOM TEST IMAGES (TASK 5)")
    print("=" * 70)
    finetuned_metrics = evaluate_model(
        final_path,
        device=device,
        img_sz=640,
        output_prefix="finetuned"
    )

    # 5. Build Comparison Table (Task 5)
    comparison_data = {
        "device": device,
        "baseline_model": os.path.relpath(baseline_path, BASE_DIR),
        "finetuned_model": os.path.relpath(final_path, BASE_DIR),
        "metrics": {
            "Precision_0.25": {
                "Before fine tuning": round(baseline_metrics["precision"], 4),
                "After fine tuning": round(finetuned_metrics["precision"], 4)
            },
            "Recall_0.25": {
                "Before fine tuning": round(baseline_metrics["recall"], 4),
                "After fine tuning": round(finetuned_metrics["recall"], 4)
            },
            "AP50": {
                "Before fine tuning": round(baseline_metrics["ap50"], 4),
                "After fine tuning": round(finetuned_metrics["ap50"], 4)
            },
            "AP50_to_95": {
                "Before fine tuning": round(baseline_metrics["ap50_95"], 4),
                "After fine tuning": round(finetuned_metrics["ap50_95"], 4)
            },
            "Latency_ms": {
                "Before fine tuning": round(baseline_metrics["latency_ms"], 2),
                "After fine tuning": round(finetuned_metrics["latency_ms"], 2)
            }
        }
    }

    # Save JSON
    json_path = os.path.join(REPORTS_DIR, "model_comparison_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(comparison_data, f, indent=2)

    # Save Markdown Table
    md_path = os.path.join(REPORTS_DIR, "model_comparison_results.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Task 5: Model Evaluation Comparison Table\n\n")
        f.write("Comparison on the 150 fixed classroom test images before and after classroom fine-tuning:\n\n")
        f.write("| Metric | Before fine tuning (Baseline) | After fine tuning (Final) | Improvement |\n")
        f.write("| :--- | :---: | :---: | :---: |\n")

        p_before = baseline_metrics["precision"]
        p_after = finetuned_metrics["precision"]
        f.write(f"| **Precision at confidence 0.25** | {p_before:.4f} ({p_before*100:.1f}%) | {p_after:.4f} ({p_after*100:.1f}%) | **{'+' if p_after>=p_before else ''}{(p_after-p_before)*100:.1f}%** |\n")

        r_before = baseline_metrics["recall"]
        r_after = finetuned_metrics["recall"]
        f.write(f"| **Recall at confidence 0.25** | {r_before:.4f} ({r_before*100:.1f}%) | {r_after:.4f} ({r_after*100:.1f}%) | **{'+' if r_after>=r_before else ''}{(r_after-r_before)*100:.1f}%** |\n")

        ap50_b = baseline_metrics["ap50"]
        ap50_a = finetuned_metrics["ap50"]
        f.write(f"| **AP50** | {ap50_b:.4f} ({ap50_b*100:.1f}%) | {ap50_a:.4f} ({ap50_a*100:.1f}%) | **{'+' if ap50_a>=ap50_b else ''}{(ap50_a-ap50_b)*100:.1f}%** |\n")

        ap95_b = baseline_metrics["ap50_95"]
        ap95_a = finetuned_metrics["ap50_95"]
        f.write(f"| **AP50 to 95** | {ap95_b:.4f} ({ap95_b*100:.1f}%) | {ap95_a:.4f} ({ap95_a*100:.1f}%) | **{'+' if ap95_a>=ap95_b else ''}{(ap95_a-ap95_b)*100:.1f}%** |\n")

        lat_b = baseline_metrics["latency_ms"]
        lat_a = finetuned_metrics["latency_ms"]
        f.write(f"| **Processing time per image** | {lat_b:.2f} ms ({1000/lat_b:.1f} FPS) | {lat_a:.2f} ms ({1000/lat_a:.1f} FPS) | - |\n")

    total_elapsed = time.time() - start_total_time
    print("\n" + "=" * 70)
    print(f"PIPELINE COMPLETED IN {total_elapsed / 60.0:.2f} MINUTES!")
    print(f"Baseline Checkpoint:    {baseline_path}")
    print(f"Final Model Checkpoint: {final_path}")
    print(f"Results Summary:        {md_path}")
    print("=" * 70)

if __name__ == "__main__":
    device_arg = "mps" if os.environ.get("USE_MPS", "1") == "1" else "cpu"
    run_full_pipeline(device=device_arg, baseline_epochs=10, finetune_epochs=15)
