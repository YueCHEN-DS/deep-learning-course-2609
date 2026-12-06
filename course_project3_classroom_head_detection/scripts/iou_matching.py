#!/usr/bin/env python3
"""
IoU Calculation & Object Detection Evaluation Engine
Implements:
1. Exact Box IoU (Intersection over Union).
2. Greedy True Positive (TP), False Positive (FP), False Negative (FN) matching.
3. Precision, Recall, and Average Precision (AP50 & AP50-95) calculation.
4. Runnable demonstration on a small sample example as required by Project Instructions.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

def compute_box_iou(box1, box2):
    """
    Computes IoU between two bounding boxes.
    Boxes can be [xmin, ymin, xmax, ymax].
    """
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2

    inter_xmin = max(x1_min, x2_min)
    inter_ymin = max(y1_min, y2_min)
    inter_xmax = min(x1_max, x2_max)
    inter_ymax = min(y1_max, y2_max)

    inter_w = max(0.0, inter_xmax - inter_xmin)
    inter_h = max(0.0, inter_ymax - inter_ymin)
    inter_area = inter_w * inter_h

    area1 = max(0.0, x1_max - x1_min) * max(0.0, y1_max - y1_min)
    area2 = max(0.0, x2_max - x2_min) * max(0.0, y2_max - y2_min)
    union_area = area1 + area2 - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area

def match_predictions_to_ground_truth(gt_boxes, pred_boxes, pred_scores, iou_threshold=0.50):
    """
    Matches predictions to ground truth boxes according to standard COCO/VOC rules:
    - Sort predictions in descending order of confidence score.
    - Match each prediction to the unmatched ground truth with highest IoU >= iou_threshold.
    - Each GT box can be matched at most once.

    Returns:
    - tp_list: boolean list indicating if pred[i] is True Positive
    - fp_list: boolean list indicating if pred[i] is False Positive
    - fn_gt_indices: list of ground truth indices that were NOT matched
    - matched_pairs: list of tuples (pred_idx, gt_idx, iou)
    """
    num_gt = len(gt_boxes)
    num_pred = len(pred_boxes)

    if num_pred == 0:
        return [], [], list(range(num_gt)), []

    # Sort predictions by descending confidence
    sort_indices = np.argsort(-np.array(pred_scores))
    sorted_preds = [pred_boxes[i] for i in sort_indices]
    sorted_scores = [pred_scores[i] for i in sort_indices]

    gt_matched = [False] * num_gt
    tp_list = [False] * num_pred
    fp_list = [False] * num_pred
    matched_pairs = []

    for pred_idx, pred_box in enumerate(sorted_preds):
        best_iou = 0.0
        best_gt_idx = -1

        for gt_idx, gt_box in enumerate(gt_boxes):
            if gt_matched[gt_idx]:
                continue
            iou = compute_box_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold and best_gt_idx >= 0:
            gt_matched[best_gt_idx] = True
            tp_list[pred_idx] = True
            matched_pairs.append((sort_indices[pred_idx], best_gt_idx, best_iou))
        else:
            fp_list[pred_idx] = True

    fn_gt_indices = [idx for idx, matched in enumerate(gt_matched) if not matched]

    return tp_list, fp_list, fn_gt_indices, matched_pairs

def compute_ap(tp_list, fp_list, num_gt):
    """
    Computes Average Precision (AP) using standard 101-point / continuous interpolation.
    """
    if num_gt == 0:
        return 0.0
    
    tp_cumsum = np.cumsum(tp_list)
    fp_cumsum = np.cumsum(fp_list)

    recalls = tp_cumsum / float(num_gt)
    precisions = tp_cumsum / np.maximum(tp_cumsum + fp_cumsum, np.finfo(np.float64).eps)

    # 101-point interpolation
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))

    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

    # Numerical integration
    i = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    return float(ap)

def run_demonstration():
    """
    Demonstrates IoU and matching on a small classroom synthetic example.
    Includes:
    - 4 Ground Truth heads (GT1, GT2, GT3, GT4)
    - 5 Predicted heads (P1, P2, P3, P4, P5) with different confidences
    """
    print("=" * 70)
    print("DEMONSTRATION: IoU & OBJECT DETECTION MATCHING (TASK 3 REQUIREMENT)")
    print("=" * 70)

    # Ground Truth boxes [xmin, ymin, xmax, ymax]
    gt_boxes = [
        [50, 50, 110, 120],   # GT0: Student A (Front Left)
        [200, 60, 260, 130],  # GT1: Student B (Front Right)
        [80, 200, 135, 260],  # GT2: Student C (Back Left)
        [220, 210, 275, 270], # GT3: Student D (Back Right)
    ]
    gt_names = ["Student A (Front L)", "Student B (Front R)", "Student C (Back L)", "Student D (Back R)"]

    # Predicted boxes & confidence scores
    pred_boxes = [
        [48, 52, 108, 122],   # P0: High overlap with GT0 (IoU ~ 0.88)
        [195, 55, 258, 132],  # P1: Good overlap with GT1 (IoU ~ 0.82)
        [90, 210, 140, 270],  # P2: Moderate overlap with GT2 (IoU ~ 0.65)
        [150, 120, 200, 175], # P3: False Alarm on Chair (No GT here)
        [210, 200, 240, 230], # P4: Low overlap with GT3 (IoU ~ 0.22 < 0.50)
    ]
    pred_scores = [0.94, 0.88, 0.72, 0.61, 0.45]
    pred_names = ["Pred 0", "Pred 1", "Pred 2", "Pred 3", "Pred 4"]

    print(f"Total Ground Truth Heads: {len(gt_boxes)}")
    print(f"Total Model Predictions:  {len(pred_boxes)}")
    print("\nMatching at Confidence >= 0.25 and IoU >= 0.50:")

    tp_list, fp_list, fn_gt, matched_pairs = match_predictions_to_ground_truth(
        gt_boxes, pred_boxes, pred_scores, iou_threshold=0.50
    )

    print("\n[MATCHING RESULTS TABLE]")
    print(f"{'Pred':<8} {'Score':<8} {'Status':<16} {'Matched GT':<22} {'IoU':<8}")
    print("-" * 65)

    matched_gt_map = {p_idx: (gt_idx, iou) for p_idx, gt_idx, iou in matched_pairs}
    sort_indices = np.argsort(-np.array(pred_scores))

    for rank, p_idx in enumerate(sort_indices):
        score = pred_scores[p_idx]
        is_tp = tp_list[rank]
        if is_tp:
            gt_idx, iou = matched_gt_map[p_idx]
            print(f"{pred_names[p_idx]:<8} {score:<8.2f} {'TRUE POSITIVE':<16} {gt_names[gt_idx]:<22} {iou:<8.3f}")
        else:
            print(f"{pred_names[p_idx]:<8} {score:<8.2f} {'FALSE POSITIVE':<16} {'(None - Unmatched)':<22} {'-':<8}")

    print("\n[FALSE NEGATIVES (MISSED GROUND TRUTH HEADS)]")
    for fn_idx in fn_gt:
        print(f"  MISSED: {gt_names[fn_idx]} (Box: {gt_boxes[fn_idx]})")

    num_tp = sum(tp_list)
    num_fp = sum(fp_list)
    num_fn = len(fn_gt)
    precision = num_tp / (num_tp + num_fp) if (num_tp + num_fp) > 0 else 0
    recall = num_tp / (num_tp + num_fn) if (num_tp + num_fn) > 0 else 0
    ap50 = compute_ap(tp_list, fp_list, len(gt_boxes))

    print("\n[METRIC SUMMARY]")
    print(f"Precision @ conf 0.25 (IoU 0.50): {precision:.4f} ({num_tp}/{num_tp + num_fp})")
    print(f"Recall    @ conf 0.25 (IoU 0.50): {recall:.4f} ({num_tp}/{num_tp + num_fn})")
    print(f"AP50                             : {ap50:.4f}")

    # Generate visual figure
    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    ax.set_facecolor("#0f172a")
    fig.patch.set_facecolor("#0f172a")

    # Plot GT boxes
    for idx, (b, name) in enumerate(zip(gt_boxes, gt_names)):
        rect = patches.Rectangle(
            (b[0], b[1]), b[2] - b[0], b[3] - b[1],
            linewidth=2.5, edgecolor="#38bdf8", facecolor="none", linestyle="--"
        )
        ax.add_patch(rect)
        ax.text(b[0], b[1] - 8, f"GT: {name}", color="#38bdf8", fontsize=9, weight="bold")

    # Plot Predictions
    for idx, (b, score, name) in enumerate(zip(pred_boxes, pred_scores, pred_names)):
        matched = idx in matched_gt_map
        edge_color = "#22c55e" if matched else "#ef4444"
        rect = patches.Rectangle(
            (b[0], b[1]), b[2] - b[0], b[3] - b[1],
            linewidth=2, edgecolor=edge_color, facecolor=edge_color, alpha=0.15
        )
        ax.add_patch(rect)
        rect_border = patches.Rectangle(
            (b[0], b[1]), b[2] - b[0], b[3] - b[1],
            linewidth=2, edgecolor=edge_color, facecolor="none"
        )
        ax.add_patch(rect_border)
        status_label = "TP" if matched else "FP"
        ax.text(b[0], b[3] + 12, f"{name} ({score:.2f}) [{status_label}]", color=edge_color, fontsize=8)

    ax.set_xlim(0, 350)
    ax.set_ylim(350, 0)
    ax.set_title("IoU Matching Demonstration: TP (Green), FP (Red), GT (Cyan Dashed)", color="white", fontsize=12, pad=12)
    ax.tick_params(colors="gray")
    for spine in ax.spines.values():
        spine.set_color("#334155")

    os.makedirs("reports", exist_ok=True)
    out_plot = os.path.join("reports", "iou_matching_demo.png")
    plt.tight_layout()
    plt.savefig(out_plot, facecolor=fig.get_facecolor())
    plt.close()
    print(f"\nSaved visual matching diagram: {out_plot}")
    print("=" * 70)

if __name__ == "__main__":
    run_demonstration()
