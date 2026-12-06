#!/usr/bin/env python3
"""
YOLO Head Detector Fine-Tuning Pipeline
Task 4 Implementation:
- Fine-tunes model on classroom images (or mixed images).
- Supports hyperparameter logging (seed, imgsz, batch, lr, freeze layers).
- Saves training logs and best weights.
- Supports running controlled improvement experiments.
"""

import os
import argparse
import sys
import cv2  # Must be imported first to avoid macOS OpenMP library deadlock

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

def train_head_detector(
    weights,
    data_yaml="dataset/data_classroom.yaml",
    epochs=30,
    batch=16,
    imgsz=640,
    lr0=0.01,
    freeze=0,
    seed=42,
    device="mps",
    project="runs/train",
    name="classroom_head_finetune"
):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Ultralytics library not found. Install via 'pip install ultralytics'.")
        sys.exit(1)

    print("=" * 70)
    print("STARTING CLASSROOM HEAD DETECTOR FINE-TUNING (TASK 4)")
    print(f"Starting weights: {weights}")
    print(f"Data config:      {data_yaml}")
    print(f"Hyperparameters:  Epochs={epochs}, Batch={batch}, ImgSz={imgsz}, LR0={lr0}, Seed={seed}")
    print(f"Frozen layers:    {freeze}")
    print(f"Target device:    {device}")
    print("=" * 70)

    # Convert relative data yaml to absolute if needed
    if not os.path.isabs(data_yaml):
        data_yaml = os.path.abspath(data_yaml)

    model = YOLO(weights)

    # Train
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        lr0=lr0,
        freeze=freeze,
        seed=seed,
        device=device,
        project=project,
        name=name,
        workers=4,
        verbose=True
    )

    print("\nFine-tuning completed successfully!")
    print(f"Best model weights saved in: {os.path.join(project, name, 'weights', 'best.pt')}")
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune YOLO Head Detector on Classroom Data")
    parser.add_argument("--weights", type=str, required=True, help="Path to starting checkpoint (.pt)")
    parser.add_argument("--data", type=str, default="dataset/data_classroom.yaml", help="Path to data YAML")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Input resolution")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate")
    parser.add_argument("--freeze", type=int, default=0, help="Number of backbone layers to freeze")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default="mps", help="Device (cpu, mps, cuda:0)")
    parser.add_argument("--name", type=str, default="classroom_finetune", help="Experiment name")
    args = parser.parse_args()

    train_head_detector(
        weights=args.weights,
        data_yaml=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr0,
        freeze=args.freeze,
        seed=args.seed,
        device=args.device,
        name=args.name
    )
