"""
Image Forgery Detection System - Main Flask Application
"""

import sys
import os

# Path fix
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import cv2
import traceback
from werkzeug.utils import secure_filename

from detection.traditional import TraditionalDetector
from detection.ai_detector import AIDetector
from utils.image_utils import load_image, image_to_base64

app = Flask(__name__, static_folder="../frontend", static_url_path="/")
CORS(app)

UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "bmp", "tiff", "webp"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB

traditional_detector = TraditionalDetector()
ai_detector = AIDetector()


# ─────────────────────────────────────────────
# Yardımcı fonksiyon
# ─────────────────────────────────────────────
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ─────────────────────────────────────────────
# Ana sayfa
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory("../frontend", "index.html")


# ─────────────────────────────────────────────
# Health check
# ─────────────────────────────────────────────
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


# ─────────────────────────────────────────────
# 🔥 ANA ENDPOINT
# ─────────────────────────────────────────────
@app.route("/api/detect", methods=["POST"])
def detect_forgery():
    try:
        # File kontrol
        if "image" not in request.files:
            return jsonify({"error": "No image file provided"}), 400

        file = request.files["image"]

        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        if not allowed_file(file.filename):
            return jsonify({"error": "Unsupported file type"}), 400

        # Image load
        file.stream.seek(0)
        image = load_image(file)

        if image is None:
            return jsonify({"error": "Could not load image"}), 400

        # ─── Büyük görüntüleri küçült (performans) ───
        max_dim = 1500
        h, w = image.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            print(f"📐 Görüntü küçültüldü: {w}x{h} → {new_w}x{new_h}")

        # Algoritmalar
        algorithms = request.form.getlist("algorithms")

        if not algorithms:
            algorithms = ["sift", "surf", "akaze", "orb", "ela", "cnn", "lstm"]

        results = {}

        # Geleneksel
        trad_algos = [a for a in algorithms if a in ["sift", "surf", "akaze", "orb", "ela"]]
        if trad_algos:
            print(f"⏳ Geleneksel algoritmalar: {trad_algos}")
            results.update(traditional_detector.detect(image, trad_algos))
            print(f"✅ Geleneksel tamamlandı")

        # AI
        ai_algos = [a for a in algorithms if a in ["cnn", "lstm"]]
        if ai_algos:
            print(f"⏳ AI algoritmalar: {ai_algos}")
            results.update(ai_detector.detect(image, ai_algos))
            print(f"✅ AI tamamlandı")

        # ─────────────────────────────────────────────
        # 🔥 FINAL SCORE (ADAPTIVE WEIGHTED)
        # ─────────────────────────────────────────────

        # Geleneksel algolar yüksek skor verdiyse (copy-move tespit)
        # onların ağırlığını artır
        trad_keys = ["sift", "surf", "akaze", "orb"]
        trad_scores = [
            results[k]["forgery_probability"]
            for k in trad_keys
            if k in results and isinstance(results[k], dict) and "forgery_probability" in results[k]
        ]
        trad_max = max(trad_scores) if trad_scores else 0

        # Copy-move tespit edildiyse geleneksel algolara daha fazla güven
        if trad_max > 0.7:
            weights = {
                "sift": 0.20, "akaze": 0.15, "orb": 0.15, "surf": 0.15,
                "ela": 0.10, "cnn": 0.10, "lstm": 0.15
            }
        else:
            weights = {
                "cnn": 0.25, "lstm": 0.20, "ela": 0.15,
                "sift": 0.10, "akaze": 0.10, "orb": 0.10, "surf": 0.10
            }

        weighted_scores = []
        total_weight = 0

        for key, value in results.items():
            if isinstance(value, dict) and "forgery_probability" in value:
                weight = weights.get(key, 0.1)
                weighted_scores.append(value["forgery_probability"] * weight)
                total_weight += weight

        if total_weight > 0:
            final_score = float(sum(weighted_scores) / total_weight)
        else:
            final_score = 0.5

        final_label = "FORGED" if final_score > 0.5 else "AUTHENTIC"

        # ─────────────────────────────────────────────
        # Görselleştirme
        # ─────────────────────────────────────────────
        visualization = traditional_detector.create_visualization(image, results)
        vis_b64 = image_to_base64(visualization)

        return jsonify({
            "success": True,

            # 🔥 FINAL RESULT
            "final_decision": {
                "label": final_label,
                "forgery_probability": final_score,
                "authentic_probability": 1 - final_score
            },

            "is_forged": final_score > 0.5,
            "overall_forgery_probability": final_score,

            "algorithm_results": results,
            "visualization": vis_b64
        })

    except Exception as e:
        traceback.print_exc()
        error_msg = str(e)
        # Detaylı hata mesajı
        print(f"\n❌ HATA: {error_msg}")
        print(f"   Tip: {type(e).__name__}")
        return jsonify({
            "error": error_msg,
            "error_type": type(e).__name__
        }), 500


# ─────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("🚀 Server starting...")
    print("📡 http://localhost:5001")
    app.run(debug=True, host="0.0.0.0", port=5001)