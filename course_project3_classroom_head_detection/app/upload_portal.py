#!/usr/bin/env python3
"""
Isolated File Upload Portal
Handles streaming uploads into a sandboxed directory outside the served tree,
with access-passcode authentication and rolling 24-hour transfer quota tracking.
"""

import os
import sys
import time
import json
import uuid
import shutil
import hashlib
import threading
from datetime import datetime, timezone
from flask import Blueprint, request, jsonify, send_from_directory, send_file, Response
from werkzeug.utils import secure_filename

upload_bp = Blueprint("upload_portal", __name__, url_prefix="/upload")

# Base upload folder: override with WSL_ISOLATED_UPLOAD_DIR / UPLOAD_DIR if needed
DEFAULT_UPLOAD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "isolated_uploads"))
BASE_UPLOAD_DIR = os.environ.get("WSL_ISOLATED_UPLOAD_DIR", DEFAULT_UPLOAD_DIR)
FILES_DIR = os.path.join(BASE_UPLOAD_DIR, "files")
META_DIR = os.path.join(BASE_UPLOAD_DIR, "meta")

os.makedirs(FILES_DIR, exist_ok=True)
os.makedirs(META_DIR, exist_ok=True)

# Access passcode for the portal. No default is shipped; export UPLOAD_ACCESS_CODE
# before exposing the portal. Leaving it empty runs the portal in open local-demo mode.
UPLOAD_ACCESS_CODE = os.environ.get("UPLOAD_ACCESS_CODE", "").strip()

# Rolling 24-hour quota: 50 GB
QUOTA_24H_BYTES = int(os.environ.get("QUOTA_24H_BYTES", 50 * 1024 * 1024 * 1024)) # 50 GB
WINDOW_24H_SECONDS = 24 * 60 * 60

LEDGER_PATH = os.path.join(META_DIR, "bandwidth_ledger.json")
_ledger_lock = threading.Lock()

def format_size(bytes_size):
    if bytes_size is None or bytes_size < 0:
        bytes_size = 0
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} PB"

class BandwidthLedger:
    @staticmethod
    def _read_records():
        if not os.path.exists(LEDGER_PATH):
            return []
        try:
            with open(LEDGER_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception:
            return []

    @staticmethod
    def _write_records(records):
        tmp_path = LEDGER_PATH + f".tmp.{uuid.uuid4().hex[:6]}"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2)
            os.replace(tmp_path, LEDGER_PATH)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    @classmethod
    def get_usage(cls):
        now = time.time()
        cutoff = now - WINDOW_24H_SECONDS
        with _ledger_lock:
            all_records = cls._read_records()
            active_records = [r for r in all_records if r.get("timestamp", 0) >= cutoff]
            if len(active_records) != len(all_records):
                cls._write_records(active_records)

        upload_bytes = sum(r.get("bytes", 0) for r in active_records if r.get("type") == "upload")
        download_bytes = sum(r.get("bytes", 0) for r in active_records if r.get("type") == "download")
        total_used = upload_bytes + download_bytes
        remaining = max(0, QUOTA_24H_BYTES - total_used)

        oldest_ts = min([r.get("timestamp", now) for r in active_records]) if active_records else now
        reset_in_seconds = max(0, int((oldest_ts + WINDOW_24H_SECONDS) - now)) if total_used >= QUOTA_24H_BYTES else 0

        return {
            "limit_bytes": QUOTA_24H_BYTES,
            "limit_human": format_size(QUOTA_24H_BYTES),
            "total_used_bytes": total_used,
            "total_used_human": format_size(total_used),
            "upload_bytes": upload_bytes,
            "upload_human": format_size(upload_bytes),
            "download_bytes": download_bytes,
            "download_human": format_size(download_bytes),
            "remaining_bytes": remaining,
            "remaining_human": format_size(remaining),
            "percent_used": round((total_used / QUOTA_24H_BYTES) * 100, 2),
            "quota_exceeded": total_used >= QUOTA_24H_BYTES,
            "reset_in_seconds": reset_in_seconds
        }

    @classmethod
    def record_transfer(cls, transfer_type, byte_count, filename="", ip=""):
        if byte_count <= 0:
            return
        entry = {
            "id": uuid.uuid4().hex[:8],
            "timestamp": time.time(),
            "iso_time": datetime.now(timezone.utc).isoformat(),
            "type": transfer_type,
            "bytes": int(byte_count),
            "human_size": format_size(byte_count),
            "filename": filename,
            "ip": ip
        }
        with _ledger_lock:
            now = time.time()
            cutoff = now - WINDOW_24H_SECONDS
            records = [r for r in cls._read_records() if r.get("timestamp", 0) >= cutoff]
            records.append(entry)
            cls._write_records(records)

def check_upload_auth():
    if not UPLOAD_ACCESS_CODE:
        return True
    code = (
        request.headers.get("X-Access-Code") or
        request.cookies.get("upload_auth") or
        request.form.get("code") or
        request.args.get("code") or
        request.args.get("auth")
    )
    if not code:
        auth_hdr = request.headers.get("Authorization", "")
        if auth_hdr.startswith("Bearer "):
            code = auth_hdr.split(" ", 1)[1].strip()
    return code == UPLOAD_ACCESS_CODE

@upload_bp.route("/", methods=["GET"])
@upload_bp.route("", methods=["GET"])
def upload_index():
    static_folder = os.path.join(os.path.dirname(__file__), "static")
    upload_html_path = os.path.join(static_folder, "upload.html")
    if os.path.exists(upload_html_path):
        return send_file(upload_html_path)
    return "Upload Portal UI missing. Please check upload.html.", 404

@upload_bp.route("/api/auth/verify", methods=["POST", "GET"])
def verify_auth_endpoint():
    code = None
    if request.is_json and request.json:
        code = request.json.get("code")
    if not code:
        code = (
            request.headers.get("X-Access-Code") or
            request.cookies.get("upload_auth") or
            request.form.get("code") or
            request.args.get("code")
        )
    if not code:
        auth_hdr = request.headers.get("Authorization", "")
        if auth_hdr.startswith("Bearer "):
            code = auth_hdr.split(" ", 1)[1].strip()

    if code == UPLOAD_ACCESS_CODE:
        resp = jsonify({"valid": True, "status": "authorized"})
        resp.set_cookie("upload_auth", code, max_age=86400 * 30, httponly=False, samesite="Lax")
        return resp
    return jsonify({"valid": False, "error": "Invalid access passcode."}), 401

@upload_bp.route("/api/stats", methods=["GET"])
def upload_stats():
    # Allow stats check if authorized, or return basic auth status
    is_authed = check_upload_auth()
    try:
        stat_vfs = os.statvfs(FILES_DIR)
        free_bytes = stat_vfs.f_bavail * stat_vfs.f_frsize
        total_bytes = stat_vfs.f_blocks * stat_vfs.f_frsize
        used_bytes = total_bytes - free_bytes
    except Exception:
        free_bytes = 0
        total_bytes = 0
        used_bytes = 0

    meta_files = [f for f in os.listdir(META_DIR) if f.endswith(".json") and f != "bandwidth_ledger.json"]
    quota_info = BandwidthLedger.get_usage()

    return jsonify({
        "status": "online",
        "authorized": is_authed,
        "auth_required": bool(UPLOAD_ACCESS_CODE),
        "target_directory": FILES_DIR,
        "total_uploads": len(meta_files),
        "disk": {
            "free_bytes": free_bytes,
            "free_human": format_size(free_bytes),
            "total_bytes": total_bytes,
            "total_human": format_size(total_bytes),
            "used_bytes": used_bytes,
            "used_human": format_size(used_bytes)
        },
        "quota_24h": quota_info
    })

@upload_bp.route("/api/file", methods=["POST"])
@upload_bp.route("/api/upload", methods=["POST"])
def upload_file():
    if not check_upload_auth():
        return jsonify({
            "error": "Unauthorized: Invalid or missing access passcode. Required to upload.",
            "auth_required": True
        }), 401

    # Check 24-hour bandwidth quota
    quota = BandwidthLedger.get_usage()
    if quota["quota_exceeded"] or quota["remaining_bytes"] <= 0:
        return jsonify({
            "error": f"24-Hour transfer quota exceeded (50 GB limit). Used {quota['total_used_human']}. Next quota recovery in {quota['reset_in_seconds']}s.",
            "quota_exceeded": True,
            "quota": quota
        }), 429

    # Check Content-Length if provided
    cl = request.content_length
    if cl and cl > quota["remaining_bytes"]:
        return jsonify({
            "error": f"Upload size ({format_size(cl)}) exceeds remaining 24-hour quota ({quota['remaining_human']}).",
            "quota_exceeded": True,
            "quota": quota
        }), 429

    if 'file' not in request.files:
        return jsonify({"error": "No file part in request. Provide 'file' form field."}), 400

    uploaded_files = request.files.getlist('file')
    if not uploaded_files or (len(uploaded_files) == 1 and uploaded_files[0].filename == ''):
        return jsonify({"error": "No file selected."}), 400

    results = []
    timestamp_prefix = datetime.now().strftime("%Y%m%d_%H%M%S")
    client_ip = request.headers.get("X-Real-IP") or request.remote_addr

    for file_obj in uploaded_files:
        if not file_obj or not file_obj.filename:
            continue

        raw_filename = file_obj.filename
        safe_name = secure_filename(os.path.basename(raw_filename))
        if not safe_name:
            safe_name = "upload.bin"

        file_id = f"{timestamp_prefix}_{uuid.uuid4().hex[:8]}"
        saved_filename = f"{file_id}_{safe_name}"
        saved_path = os.path.join(FILES_DIR, saved_filename)

        # Stream file to disk in 1MB chunks and compute sha256 simultaneously
        hasher = hashlib.sha256()
        total_size = 0
        quota_tripped = False

        with open(saved_path, "wb") as f_out:
            while True:
                chunk = file_obj.stream.read(1024 * 1024)
                if not chunk:
                    break
                # Verify chunk does not trip 24-hour quota
                if (total_size + len(chunk)) > quota["remaining_bytes"]:
                    quota_tripped = True
                    break
                hasher.update(chunk)
                f_out.write(chunk)
                total_size += len(chunk)

        if quota_tripped:
            if os.path.exists(saved_path):
                os.remove(saved_path)
            return jsonify({
                "error": f"Upload aborted: Exceeded remaining 24-hour quota ({quota['remaining_human']}).",
                "quota_exceeded": True
            }), 429

        # Ensure safe non-executable file permissions
        os.chmod(saved_path, 0o644)
        sha256_hash = hasher.hexdigest()

        # Record transfer in bandwidth ledger
        BandwidthLedger.record_transfer("upload", total_size, raw_filename, client_ip)

        # Update remaining quota locally for next file in batch
        quota["remaining_bytes"] -= total_size

        meta_data = {
            "id": file_id,
            "original_filename": raw_filename,
            "saved_filename": saved_filename,
            "saved_path": saved_path,
            "size_bytes": total_size,
            "size_human": format_size(total_size),
            "sha256": sha256_hash,
            "client_ip": client_ip,
            "user_agent": request.headers.get("User-Agent", "Unknown"),
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "note": request.form.get("note", "").strip()
        }

        meta_file_path = os.path.join(META_DIR, f"{file_id}.json")
        with open(meta_file_path, "w", encoding="utf-8") as f_meta:
            json.dump(meta_data, f_meta, indent=2, ensure_ascii=False)

        results.append(meta_data)

    if not results:
        return jsonify({"error": "No valid files were processed."}), 400

    updated_quota = BandwidthLedger.get_usage()
    return jsonify({
        "status": "success",
        "count": len(results),
        "files": results,
        "target_location": FILES_DIR,
        "quota_24h": updated_quota
    })

@upload_bp.route("/api/files", methods=["GET"])
def list_uploaded_files():
    if not check_upload_auth():
        return jsonify({"error": "Unauthorized", "auth_required": True}), 401

    limit = min(int(request.args.get("limit", 50)), 200)
    meta_files = sorted(
        [os.path.join(META_DIR, f) for f in os.listdir(META_DIR) if f.endswith(".json") and f != "bandwidth_ledger.json"],
        key=os.path.getmtime,
        reverse=True
    )

    items = []
    for mf in meta_files[:limit]:
        try:
            with open(mf, "r", encoding="utf-8") as f:
                data = json.load(f)
                data["exists"] = os.path.exists(data.get("saved_path", ""))
                items.append(data)
        except Exception:
            continue

    return jsonify({
        "status": "success",
        "total": len(meta_files),
        "limit": limit,
        "items": items,
        "quota_24h": BandwidthLedger.get_usage()
    })

@upload_bp.route("/api/file/<file_id>/download", methods=["GET"])
def download_file(file_id):
    if not check_upload_auth():
        return jsonify({"error": "Unauthorized: Passcode required to download.", "auth_required": True}), 401

    meta_file = os.path.join(META_DIR, f"{file_id}.json")
    if not os.path.exists(meta_file):
        return jsonify({"error": "File record not found"}), 404

    with open(meta_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    file_size = data.get("size_bytes", 0)
    saved_filename = data.get("saved_filename")
    saved_path = os.path.join(FILES_DIR, saved_filename)

    if not os.path.exists(saved_path):
        return jsonify({"error": "File not found on storage disk"}), 404

    # Verify 24-hour quota before downloading
    quota = BandwidthLedger.get_usage()
    if quota["quota_exceeded"] or (file_size > quota["remaining_bytes"]):
        return jsonify({
            "error": f"Download blocked: Would exceed 24-hour quota ({format_size(file_size)} requested, {quota['remaining_human']} remaining).",
            "quota_exceeded": True,
            "quota": quota
        }), 429

    # Record download usage
    client_ip = request.headers.get("X-Real-IP") or request.remote_addr
    BandwidthLedger.record_transfer("download", file_size, data.get("original_filename", saved_filename), client_ip)

    return send_from_directory(
        FILES_DIR,
        saved_filename,
        as_attachment=True,
        download_name=data.get("original_filename", saved_filename)
    )

@upload_bp.route("/api/file/<file_id>", methods=["DELETE"])
def delete_file(file_id):
    if not check_upload_auth():
        return jsonify({"error": "Unauthorized"}), 401

    meta_file = os.path.join(META_DIR, f"{file_id}.json")
    if not os.path.exists(meta_file):
        return jsonify({"error": "File not found"}), 404

    try:
        with open(meta_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        saved_path = data.get("saved_path")
        if saved_path and os.path.exists(saved_path) and saved_path.startswith(FILES_DIR):
            os.remove(saved_path)
        os.remove(meta_file)
        return jsonify({"status": "deleted", "id": file_id})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
