#!/usr/bin/env python3
"""
Webcam Real-Time Demonstration Script
Task 6 Implementation:
- Reads frames using cv2.VideoCapture(0).
- Loads fine-tuned or baseline head detector model.
- Draws head boxes and confidence scores.
- Displays detection count and measured frame rate (FPS).
- Includes dynamic confidence slider/control.
- Press 's' to capture and save a demonstration screenshot.
- Press 'q' or ESC to quit.
"""

import sys
import time
import os
import argparse

def run_webcam(model_path=None, conf_thresh=0.35, device="cpu"):
    try:
        import cv2
    except ImportError:
        print("Error: OpenCV (cv2) is required. Run 'pip install opencv-python'.")
        sys.exit(1)

    print("=" * 65)
    print("TASK 6: WEBCAM HEAD DETECTION DEMONSTRATION")
    print(f"Model Checkpoint: {model_path or 'No model provided (Camera test mode)'}")
    print("Controls:")
    print("  - Trackbar 'Conf Threshold': dynamically filters detections")
    print("  - Press 's': Save current frame screenshot to reports/")
    print("  - Press 'q' or 'ESC': Exit demonstration")
    print("=" * 65)

    model = None
    if model_path and os.path.exists(model_path):
        try:
            from ultralytics import YOLO
            print(f"Loading YOLO model from {model_path}...")
            model = YOLO(model_path)
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Warning: Could not load model via Ultralytics ({e}). Running in stream mode.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam device (index 0). Check camera connection and permissions.")
        return

    window_name = "Classroom Head Detection - Webcam Demo (Task 6)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 640)

    # Confidence trackbar [0 to 100%]
    def on_trackbar(val):
        pass
    cv2.createTrackbar("Conf %", window_name, int(conf_thresh * 100), 100, on_trackbar)

    prev_time = time.time()
    fps = 0.0
    frame_count = 0
    save_idx = 1
    os.makedirs("reports/webcam_demos", exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        current_time = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(1e-5, current_time - prev_time))
        prev_time = current_time

        active_conf = cv2.getTrackbarPos("Conf %", window_name) / 100.0
        head_count = 0

        if model is not None:
            # Inference with model
            results = model.predict(frame, conf=active_conf, verbose=False, device=device)
            for r in results:
                boxes = r.boxes
                for b in boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    conf = float(b.conf[0])
                    head_count += 1

                    # Draw head box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 229, 255), 2)
                    label = f"head {conf:.2f}"
                    cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 229, 255), 2)

        # Draw Heads Count and FPS Overlay
        h, w, _ = frame.shape
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (320, 85), (20, 25, 40), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 128), 2)
        cv2.putText(frame, f"Heads Detected: {head_count}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(frame, f"Conf Threshold: {active_conf:.2f}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27: # q or ESC
            break
        elif key == ord("s"):
            out_file = f"reports/webcam_demos/webcam_frame_{save_idx}.png"
            cv2.imwrite(out_file, frame)
            print(f"Saved demo frame: {out_file}")
            save_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    print("Webcam demonstration ended.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Webcam Head Detection Demo (Task 6)")
    parser.add_argument("--model", type=str, default=None, help="Path to trained YOLO weights (.pt)")
    parser.add_argument("--conf", type=float, default=0.30, help="Initial confidence threshold")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu, mps, or cuda)")
    args = parser.parse_args()

    run_webcam(model_path=args.model, conf_thresh=args.conf, device=args.device)
