#!/usr/bin/env python3
"""
Unified Server for Classroom Head Detection:
- Annotation & Inspection Engine (Tasks 1 & 2)
- Model Inference & Live Playground (Tasks 3, 4, 5)
- Real-Time Webcam / Camera Streaming API (Task 6)
- System Hardware & Benchmark Analytics
"""

import os
import sys
import glob
import time
import json
import base64
import io
import xml.etree.ElementTree as ET
import cv2  # Must be imported first
from flask import Flask, request, jsonify, send_file, send_from_directory
from PIL import Image

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
ORIGINAL_LABELS_DIR = os.path.join(DATASET_DIR, "labels")
CORRECTED_LABELS_DIR = os.path.join(DATASET_DIR, "labels_corrected")
ANNOTATIONS_VOC_DIR = os.path.join(DATASET_DIR, "annotations_voc")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
SCREENSHOTS_DIR = os.path.join(REPORTS_DIR, "inspection_screenshots")
COMPARISONS_DIR = os.path.join(REPORTS_DIR, "5_comparison_examples")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(CORRECTED_LABELS_DIR, exist_ok=True)
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
os.makedirs(COMPARISONS_DIR, exist_ok=True)

app = Flask(__name__, static_folder="static", static_url_path="")
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024 * 1024  # 10 GB upload limit

try:
    from app.upload_portal import upload_bp
except ImportError:
    from upload_portal import upload_bp
app.register_blueprint(upload_bp)

# Security access passcode to prevent abusive use of the GPU backend.
# No default is shipped: run with ACCESS_CODE=<your-code> python app/server.py
# When the variable is empty the API fails closed (every /api/ call is rejected).
ACCESS_CODE = os.environ.get("ACCESS_CODE", "").strip()

def is_authorized():
    if not ACCESS_CODE:
        return False
    code = request.headers.get("X-Access-Code") or request.args.get("auth")
    if not code:
        auth_hdr = request.headers.get("Authorization", "")
        if auth_hdr.startswith("Bearer "):
            code = auth_hdr.split(" ", 1)[1].strip()
    return code == ACCESS_CODE

@app.before_request
def enforce_access_control():
    # Allow static assets and root page
    if request.path == "/" or request.path.startswith("/static") or request.path.endswith(".html") or request.path.endswith(".css") or request.path.endswith(".js"):
        return None
    # Allow upload portal routes and APIs (handled with upload_portal auth logic)
    if request.path.startswith("/upload"):
        return None
    # Allow auth verification endpoint
    if request.path == "/api/auth/verify":
        return None
    # Allow presentation comparison images without auth
    if request.path.startswith("/api/comparison_image/"):
        return None
    # For all other /api/ endpoints, require valid access code
    if request.path.startswith("/api/"):
        if not is_authorized():
            return jsonify({
                "error": "Unauthorized: Invalid or missing access code. Please provide valid code.",
                "auth_required": True
            }), 401
    return None

@app.route("/api/auth/verify", methods=["POST", "GET"])
def verify_auth():
    code = None
    if request.is_json and request.json:
        code = request.json.get("code")
    if not code:
        code = request.headers.get("X-Access-Code") or request.args.get("auth")
    if code == ACCESS_CODE:
        return jsonify({"status": "authorized", "valid": True})
    return jsonify({"error": "Invalid access code", "valid": False}), 401

# Model Catalog distinguishing User, Colleague, and Baseline models
MODEL_CATALOG = {
    "final_classroom_model.pt": {
        "id": "final_classroom_model.pt",
        "title": "👤 My Trained Model (Champion)",
        "short_title": "My Trained Model",
        "author": "Me (User)",
        "badge": "Self-Trained",
        "role": "user",
        "color": "#22c55e",
        "description": "User fine-tuned model on classroom dataset with corrected labels (AP50: 88.1%, Recall: 87.0%)",
        "metrics": {"ap50": 0.8813, "recall": 0.8696, "precision": 0.7800, "ap50_95": 0.3772, "latency_ms": 47.33}
    },
    "optimized_classroom_model.pt": {
        "id": "optimized_classroom_model.pt",
        "title": "🤝 Colleague's Optimized Model",
        "short_title": "Colleague's Optimized",
        "author": "Colleague",
        "badge": "Colleague",
        "role": "colleague",
        "color": "#a855f7",
        "description": "Colleague's optimized model architecture & hyperparameters (AP50: 89.0%, Recall: 87.6%, 34.8ms)",
        "metrics": {"ap50": 0.8900, "recall": 0.8760, "precision": 0.7929, "ap50_95": 0.3847, "latency_ms": 34.84}
    },
    "head_baseline.pt": {
        "id": "head_baseline.pt",
        "title": "📦 Baseline Detector (General)",
        "short_title": "Baseline Detector",
        "author": "Baseline",
        "badge": "Baseline",
        "role": "baseline",
        "color": "#f59e0b",
        "description": "Initial general head detector before fine-tuning (AP50: 45.2%, Recall: 24.5%)",
        "metrics": {"ap50": 0.4517, "recall": 0.2447, "precision": 0.7891, "ap50_95": 0.1366, "latency_ms": 160.05}
    }
}

# Cached YOLO model instances to avoid reloading weights repeatedly
loaded_models = {}

def get_yolo_model(model_name="final_classroom_model.pt"):
    from ultralytics import YOLO
    import torch

    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda:0"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"

    # Search in models/ directory, BASE_DIR, or direct path
    base_fn = os.path.basename(model_name)
    candidates = [
        os.path.join(MODELS_DIR, base_fn),
        os.path.join(BASE_DIR, base_fn),
        model_name
    ]
    model_path = None
    for cand in candidates:
        if os.path.exists(cand):
            model_path = cand
            break

    if not model_path:
        # Fallback to any .pt in models/
        pts = glob.glob(os.path.join(MODELS_DIR, "*.pt"))
        if pts:
            model_path = pts[0]
            base_fn = os.path.basename(model_path)
        else:
            return None, None, f"Model weights {model_name} not found"

    if base_fn not in loaded_models:
        print(f"Loading YOLO model {base_fn} onto {device}...")
        m = YOLO(model_path)
        loaded_models[base_fn] = (m, device)

    m, dev = loaded_models[base_fn]
    return m, dev, None

def get_image_info(img_rel_path):
    abs_path = os.path.join(DATASET_DIR, img_rel_path)
    if not os.path.exists(abs_path):
        return None
    with Image.open(abs_path) as im:
        width, height = im.size
    return width, height

def parse_yolo_file(file_path, img_w, img_h):
    boxes = []
    if not os.path.exists(file_path):
        return boxes
    with open(file_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            parts = line.strip().split()
            if len(parts) == 5:
                try:
                    cls_id = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:])
                    xmin = max(0.0, (xc - w / 2.0) * img_w)
                    ymin = max(0.0, (yc - h / 2.0) * img_h)
                    xmax = min(float(img_w), (xc + w / 2.0) * img_w)
                    ymax = min(float(img_h), (yc + h / 2.0) * img_h)
                    boxes.append({
                        "id": idx + 1,
                        "class_id": cls_id,
                        "class_name": "head",
                        "x_center": xc,
                        "y_center": yc,
                        "width": w,
                        "height": h,
                        "xmin": xmin,
                        "ymin": ymin,
                        "xmax": xmax,
                        "ymax": ymax
                    })
                except ValueError:
                    continue
    return boxes

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

# --- System & Model Information ---

@app.route("/api/models", methods=["GET"])
def list_models():
    models_available = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(MODELS_DIR, "*.pt")))]
    # Also check BASE_DIR if optimized_classroom_model.pt is there
    for pt in glob.glob(os.path.join(BASE_DIR, "*.pt")):
        base_fn = os.path.basename(pt)
        if base_fn not in models_available and base_fn in MODEL_CATALOG:
            models_available.append(base_fn)

    models_list = []
    for m in models_available:
        meta = MODEL_CATALOG.get(m, {
            "id": m,
            "title": m,
            "short_title": m,
            "author": "Custom",
            "badge": "Custom",
            "role": "custom",
            "color": "#38bdf8",
            "description": "Custom YOLO model",
            "metrics": {}
        })
        models_list.append(meta)

    return jsonify({"models": models_list})

@app.route("/api/system", methods=["GET"])
def system_info():
    import torch
    import platform

    has_cuda = torch.cuda.is_available()
    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

    device_name = "CPU"
    vram_gb = 0.0
    if has_cuda:
        device_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    elif has_mps:
        device_name = "Apple Silicon (MPS GPU)"

    models_available = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(MODELS_DIR, "*.pt")))]
    models_list = []
    for m in models_available:
        meta = MODEL_CATALOG.get(m, {
            "id": m,
            "title": m,
            "short_title": m,
            "author": "Custom",
            "badge": "Custom",
            "role": "custom",
            "color": "#38bdf8",
            "description": "Custom YOLO model",
            "metrics": {}
        })
        models_list.append(meta)

    return jsonify({
        "os": platform.system(),
        "platform_desc": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "has_cuda": has_cuda,
        "has_mps": has_mps,
        "device_name": device_name,
        "vram_gb": vram_gb,
        "available_models": models_available,
        "models_catalog": models_list
    })

# --- Dataset Browsing & Annotations ---

@app.route("/api/images", methods=["GET"])
def list_images():
    split_query = request.args.get("split", "all")
    image_list = []

    pattern = os.path.join(IMAGES_DIR, "**", "*.jpg")
    for abs_img in sorted(glob.glob(pattern, recursive=True)):
        rel = os.path.relpath(abs_img, DATASET_DIR)
        parts = rel.split(os.sep)
        if len(parts) >= 4:
            group, split, filename = parts[1], parts[2], parts[3]
            stem = os.path.splitext(filename)[0]
            group_split = f"{group}/{split}"
            if split_query != "all" and split_query != group_split and split_query != group:
                continue

            corrected_path = os.path.join(CORRECTED_LABELS_DIR, group, split, f"{stem}.txt")
            image_list.append({
                "rel_path": rel,
                "group": group,
                "split": split,
                "group_split": group_split,
                "filename": filename,
                "stem": stem,
                "has_corrected": os.path.exists(corrected_path)
            })

    return jsonify({"total": len(image_list), "images": image_list})

@app.route("/api/image", methods=["GET"])
def get_image():
    rel_path = request.args.get("path")
    if not rel_path:
        return "Missing path", 400
    abs_path = os.path.join(DATASET_DIR, rel_path)
    if not os.path.exists(abs_path):
        return "Image not found", 404
    return send_file(abs_path, mimetype="image/jpeg")

@app.route("/api/annotations", methods=["GET"])
def get_annotations():
    rel_img_path = request.args.get("image")
    fmt = request.args.get("format", "yolo")
    version = request.args.get("version", "preferred")

    if not rel_img_path:
        return jsonify({"error": "Missing image path"}), 400

    parts = rel_img_path.split(os.sep)
    if len(parts) < 4:
        return jsonify({"error": "Invalid image path"}), 400
    group, split, filename = parts[1], parts[2], parts[3]
    stem = os.path.splitext(filename)[0]

    img_info = get_image_info(rel_img_path)
    if not img_info:
        return jsonify({"error": "Cannot open image"}), 404
    img_w, img_h = img_info

    orig_yolo_path = os.path.join(ORIGINAL_LABELS_DIR, group, split, f"{stem}.txt")
    corr_yolo_path = os.path.join(CORRECTED_LABELS_DIR, group, split, f"{stem}.txt")

    if version == "original" or not os.path.exists(corr_yolo_path):
        boxes = parse_yolo_file(orig_yolo_path, img_w, img_h)
        active_version = "original"
    else:
        boxes = parse_yolo_file(corr_yolo_path, img_w, img_h)
        active_version = "corrected"

    return jsonify({
        "image": rel_img_path,
        "width": img_w,
        "height": img_h,
        "boxes": boxes,
        "box_count": len(boxes),
        "version": active_version,
        "has_corrected": os.path.exists(corr_yolo_path)
    })

@app.route("/api/annotations", methods=["POST"])
def save_annotations():
    data = request.json
    rel_img_path = data.get("image")
    boxes = data.get("boxes", [])

    if not rel_img_path:
        return jsonify({"error": "Missing image path"}), 400

    parts = rel_img_path.split(os.sep)
    group, split, filename = parts[1], parts[2], parts[3]
    stem = os.path.splitext(filename)[0]

    target_dir = os.path.join(CORRECTED_LABELS_DIR, group, split)
    os.makedirs(target_dir, exist_ok=True)
    target_file = os.path.join(target_dir, f"{stem}.txt")

    lines = []
    for b in boxes:
        xc = max(0.0, min(1.0, float(b["x_center"])))
        yc = max(0.0, min(1.0, float(b["y_center"])))
        w = max(0.0, min(1.0, float(b["width"])))
        h = max(0.0, min(1.0, float(b["height"])))
        cls_id = int(b.get("class_id", 0))
        lines.append(f"{cls_id} {xc:.8f} {yc:.8f} {w:.8f} {h:.8f}\n")

    with open(target_file, "w", encoding="utf-8") as f:
        f.writelines(lines)

    return jsonify({
        "status": "success",
        "saved_path": os.path.relpath(target_file, BASE_DIR),
        "box_count": len(lines)
    })

# --- Interactive Prediction & Playground API ---

def load_request_image(img_rel_path=None, b64_img=None):
    pil_img = None
    gt_boxes = []
    w, h = 0, 0

    if img_rel_path:
        abs_p = os.path.join(DATASET_DIR, img_rel_path)
        if not os.path.exists(abs_p):
            return None, None, 0, 0, "Image file not found"
        try:
            pil_img = Image.open(abs_p).convert("RGB")
            w, h = pil_img.size
        except Exception as e:
            return None, None, 0, 0, f"Failed to open image: {str(e)}"

        parts = img_rel_path.split(os.sep)
        if len(parts) >= 4:
            stem = os.path.splitext(parts[3])[0]
            lbl_p = os.path.join(ORIGINAL_LABELS_DIR, parts[1], parts[2], f"{stem}.txt")
            gt_boxes = parse_yolo_file(lbl_p, w, h)
    elif b64_img:
        try:
            if "," in b64_img:
                b64_img = b64_img.split(",")[1]
            img_bytes = base64.b64decode(b64_img)
            pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            w, h = pil_img.size
        except Exception as e:
            return None, None, 0, 0, f"Failed to decode base64 image: {str(e)}"
    else:
        return None, None, 0, 0, "No image provided (image_path or image_base64 required)"

    return pil_img, gt_boxes, w, h, None

def run_model_inference(model_name, pil_img, conf_thresh=0.25, iou_thresh=0.45):
    model, device, err = get_yolo_model(model_name)
    if err:
        return None, err

    w, h = pil_img.size
    t0 = time.perf_counter()
    results = model.predict(pil_img, conf=conf_thresh, iou=iou_thresh, device=device, verbose=False)[0]
    t1 = time.perf_counter()
    latency_ms = round((t1 - t0) * 1000.0, 2)
    fps = round(1000.0 / max(0.1, latency_ms), 1)

    boxes_xyxy = results.boxes.xyxy.cpu().numpy()
    scores = results.boxes.conf.cpu().numpy()

    detections = []
    for idx, (b, sc) in enumerate(zip(boxes_xyxy, scores)):
        xmin, ymin, xmax, ymax = map(float, b)
        bw = xmax - xmin
        bh = ymax - ymin
        xc = (xmin + xmax) / 2.0 / w
        yc = (ymin + ymax) / 2.0 / h
        detections.append({
            "id": idx + 1,
            "class_name": "head",
            "confidence": round(float(sc), 3),
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax,
            "x_center": xc,
            "y_center": yc,
            "width": bw / w,
            "height": bh / h
        })

    base_name = os.path.basename(model_name)
    meta = MODEL_CATALOG.get(base_name, {
        "id": base_name,
        "title": base_name,
        "short_title": base_name,
        "author": "Custom",
        "badge": "Custom",
        "role": "custom",
        "color": "#38bdf8",
        "description": "Custom YOLO model",
        "metrics": {}
    })

    return {
        "model_used": base_name,
        "model_meta": meta,
        "device": device,
        "head_count": len(detections),
        "latency_ms": latency_ms,
        "fps": fps,
        "detections": detections
    }, None

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.json or {}
    model_name = data.get("model", "final_classroom_model.pt")
    conf_thresh = float(data.get("conf", 0.25))
    iou_thresh = float(data.get("iou", 0.45))
    img_rel_path = data.get("image_path")
    b64_img = data.get("image_base64")

    pil_img, gt_boxes, w, h, err = load_request_image(img_rel_path, b64_img)
    if err:
        return jsonify({"error": err}), 400

    infer_res, infer_err = run_model_inference(model_name, pil_img, conf_thresh, iou_thresh)
    if infer_err:
        return jsonify({"error": infer_err}), 500

    infer_res["image_width"] = w
    infer_res["image_height"] = h
    infer_res["ground_truth"] = gt_boxes
    return jsonify(infer_res)

@app.route("/api/compare", methods=["POST"])
def compare_models():
    data = request.json or {}
    model_a = data.get("model_a", "final_classroom_model.pt")
    model_b = data.get("model_b", "optimized_classroom_model.pt")
    conf_thresh = float(data.get("conf", 0.25))
    iou_thresh = float(data.get("iou", 0.45))
    img_rel_path = data.get("image_path")
    b64_img = data.get("image_base64")

    pil_img, gt_boxes, w, h, err = load_request_image(img_rel_path, b64_img)
    if err:
        return jsonify({"error": err}), 400

    res_a, err_a = run_model_inference(model_a, pil_img, conf_thresh, iou_thresh)
    if err_a:
        return jsonify({"error": f"Model A error: {err_a}"}), 500

    res_b, err_b = run_model_inference(model_b, pil_img, conf_thresh, iou_thresh)
    if err_b:
        return jsonify({"error": f"Model B error: {err_b}"}), 500

    count_a = res_a["head_count"]
    count_b = res_b["head_count"]
    lat_a = res_a["latency_ms"]
    lat_b = res_b["latency_ms"]
    speedup_pct = round(((lat_a - lat_b) / max(0.001, lat_a)) * 100.0, 1) if lat_a > 0 else 0.0

    # Compute agreement
    boxes_a = [[d["xmin"], d["ymin"], d["xmax"], d["ymax"]] for d in res_a["detections"]]
    boxes_b = [[d["xmin"], d["ymin"], d["xmax"], d["ymax"]] for d in res_b["detections"]]

    agreed_count = 0
    for ba in boxes_a:
        for bb in boxes_b:
            ixmin = max(ba[0], bb[0])
            iymin = max(ba[1], bb[1])
            ixmax = min(ba[2], bb[2])
            iymax = min(ba[3], bb[3])
            iw = max(0.0, ixmax - ixmin)
            ih = max(0.0, iymax - iymin)
            inter = iw * ih
            area_a = (ba[2] - ba[0]) * (ba[3] - ba[1])
            area_b = (bb[2] - bb[0]) * (bb[3] - bb[1])
            union = area_a + area_b - inter
            iou = inter / max(1e-6, union)
            if iou >= 0.5:
                agreed_count += 1
                break

    denom = max(1, max(count_a, count_b))
    agreement_pct = round((agreed_count / denom) * 100.0, 1)

    return jsonify({
        "image_width": w,
        "image_height": h,
        "ground_truth": gt_boxes,
        "model_a": res_a,
        "model_b": res_b,
        "delta": {
            "head_count_diff": count_b - count_a,
            "latency_diff_ms": round(lat_b - lat_a, 2),
            "speedup_pct": speedup_pct,
            "agreement_pct": agreement_pct,
            "agreement_count": agreed_count
        }
    })

# --- Benchmark Results & Reports ---

@app.route("/api/benchmark", methods=["GET"])
def get_benchmark():
    json_path = os.path.join(REPORTS_DIR, "model_comparison_results.json")
    if os.path.exists(json_path):
        with open(json_path) as f:
            data = json.load(f)
        return jsonify(data)
    return jsonify({"error": "Benchmark data not yet generated"}), 404

@app.route("/api/comparison_samples", methods=["GET"])
def get_comparison_samples():
    sample_files = sorted(glob.glob(os.path.join(COMPARISONS_DIR, "*.jpg")))
    samples = []
    for sf in sample_files:
        fn = os.path.basename(sf)
        samples.append({
            "filename": fn,
            "stem": fn.replace("_comparison.jpg", ""),
            "url": f"/api/comparison_image/{fn}"
        })
    return jsonify({"samples": samples})

@app.route("/api/comparison_image/<path:filename>")
def get_comparison_img(filename):
    return send_from_directory(COMPARISONS_DIR, filename)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5055))
    host = os.environ.get("HOST", "0.0.0.0")
    print(f"🚀 Classroom Head Detection Platform running on http://{host}:{port}")
    app.run(host=host, port=port, debug=False)
