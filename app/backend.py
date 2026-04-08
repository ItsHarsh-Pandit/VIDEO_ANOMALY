"""
Flask backend API for Video Anomaly Detection.
Handles video upload, feature extraction, and prediction.
"""

import os
import sys
import json
import time
import tempfile
import numpy as np
import pandas as pd
import cv2
import joblib
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

# ── Configuration ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
UPLOAD_DIR = PROJECT_ROOT / "app" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wmv', 'flv', 'webm'}
MAX_CONTENT_LENGTH = 200 * 1024 * 1024  # 200MB

app = Flask(__name__, static_folder='static')
CORS(app)
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# ── Load Model ─────────────────────────────────────────────────
model_path = MODELS_DIR / "rf_model.pkl"
if model_path.exists():
    model = joblib.load(model_path)
    print("✅ Model loaded successfully")
else:
    model = None
    print("⚠️  Model not found at", model_path)


# ── Feature Extraction ─────────────────────────────────────────
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_motion_features(video_path):
    """Extract basic motion features from video using frame differencing."""
    cap = cv2.VideoCapture(str(video_path))
    prev_frame = None
    motion_scores = []
    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps > 0 else 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_frame is not None:
            motion = cv2.absdiff(gray, prev_frame)
            motion_scores.append(float(np.mean(motion)))
        prev_frame = gray
        frame_count += 1

    cap.release()

    if not motion_scores:
        motion_scores = [0]

    return {
        "mean_motion": float(np.mean(motion_scores)),
        "max_motion": float(np.max(motion_scores)),
        "std_motion": float(np.std(motion_scores)),
    }, {
        "total_frames": frame_count,
        "fps": round(fps, 2),
        "width": width,
        "height": height,
        "duration": round(duration, 2),
        "resolution": f"{width}x{height}",
    }


def calc_optical_flow(video_path):
    """Calculate optical flow features from video."""
    cap = cv2.VideoCapture(str(video_path))
    prev_frame = None
    flow_magnitudes = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_frame is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_frame, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            magnitude = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
            flow_magnitudes.append(float(np.mean(magnitude)))
        prev_frame = gray

    cap.release()

    return {
        "mean_flow": float(np.mean(flow_magnitudes)) if flow_magnitudes else 0,
        "max_flow": float(np.max(flow_magnitudes)) if flow_magnitudes else 0,
    }


def generate_motion_timeline(video_path, num_segments=50):
    """Generate a motion intensity timeline for visualization."""
    cap = cv2.VideoCapture(str(video_path))
    prev_frame = None
    motion_scores = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_frame is not None:
            motion = cv2.absdiff(gray, prev_frame)
            motion_scores.append(float(np.mean(motion)))
        prev_frame = gray

    cap.release()

    if not motion_scores:
        return []

    # Downsample to num_segments for the chart
    segment_size = max(1, len(motion_scores) // num_segments)
    timeline = []
    for i in range(0, len(motion_scores), segment_size):
        segment = motion_scores[i:i + segment_size]
        timeline.append(round(float(np.mean(segment)), 2))

    return timeline[:num_segments]


# ── API Routes ─────────────────────────────────────────────────
@app.route('/')
def serve_index():
    return send_from_directory(app.static_folder, 'index.html')


@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory(app.static_folder, path)


@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "allowed_formats": list(ALLOWED_EXTENSIONS),
        "max_file_size_mb": MAX_CONTENT_LENGTH // (1024 * 1024),
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Please train the model first."}), 503

    if 'video' not in request.files:
        return jsonify({"error": "No video file provided."}), 400

    file = request.files['video']
    if file.filename == '':
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "error": f"File type not supported. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        }), 400

    # Save uploaded file
    filename = secure_filename(file.filename)
    timestamp = int(time.time())
    save_name = f"{timestamp}_{filename}"
    save_path = UPLOAD_DIR / save_name
    file.save(str(save_path))

    try:
        start_time = time.time()

        # Step 1: Extract motion features
        motion_features, video_meta = extract_motion_features(str(save_path))

        # Step 2: Calculate optical flow
        flow_features = calc_optical_flow(str(save_path))

        # Step 3: Generate motion timeline
        timeline = generate_motion_timeline(str(save_path))

        # Step 4: Combine features and predict
        features = {**motion_features, **flow_features}
        feature_columns = ['mean_motion', 'max_motion', 'std_motion', 'mean_flow', 'max_flow']
        X_new = pd.DataFrame([features], columns=feature_columns)

        prediction = int(model.predict(X_new)[0])
        probabilities = model.predict_proba(X_new)[0]

        processing_time = round(time.time() - start_time, 2)

        # Build response
        result = {
            "prediction": "Anomaly" if prediction == 1 else "Normal",
            "is_anomaly": prediction == 1,
            "confidence": {
                "normal": round(float(probabilities[0]) * 100, 1),
                "anomaly": round(float(probabilities[1]) * 100, 1),
            },
            "features": {
                "mean_motion": round(features["mean_motion"], 4),
                "max_motion": round(features["max_motion"], 4),
                "std_motion": round(features["std_motion"], 4),
                "mean_flow": round(features["mean_flow"], 4),
                "max_flow": round(features["max_flow"], 4),
            },
            "video_info": video_meta,
            "motion_timeline": timeline,
            "processing_time_seconds": processing_time,
            "filename": filename,
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": f"Processing failed: {str(e)}"}), 500

    finally:
        # Clean up uploaded file
        if save_path.exists():
            os.remove(str(save_path))


if __name__ == '__main__':
    print(f"\n🚀 Video Anomaly Detection API")
    print(f"   Model: {'Loaded ✅' if model else 'Not found ❌'}")
    print(f"   Uploads: {UPLOAD_DIR}")
    print(f"   Open: http://localhost:5000\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
