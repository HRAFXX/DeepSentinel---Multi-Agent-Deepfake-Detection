"""
app.py — Multi-Agent Deepfake Detection System
"""

import os
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from orchestrator.claude_agent import run as orchestrate
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB

MEDIA_EXTENSIONS = {
    "image": {"jpg", "jpeg", "png", "webp", "bmp"},
    "audio": {"mp3", "wav", "ogg", "flac", "m4a"},
    "video": {"mp4", "avi", "mov", "mkv", "webm"},
}

def detect_media_type(filename: str) -> str | None:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    for media_type, exts in MEDIA_EXTENSIONS.items():
        if ext in exts:
            return media_type
    return None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyse", methods=["POST"])
def analyse():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if not file or file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    filename   = secure_filename(file.filename)
    media_type = detect_media_type(filename)
    if not media_type:
        return jsonify({"error": "Unsupported file type"}), 400

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    try:
        result = orchestrate(filepath, media_type)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        # Windows holds a file lock while librosa/cv2 still have it open.
        # Retry deletion a few times with a short delay before giving up.
        if os.path.exists(filepath):
            import time
            for _ in range(5):
                try:
                    os.remove(filepath)
                    break
                except PermissionError:
                    time.sleep(0.3)


if __name__ == "__main__":
    app.run(debug=True, port=5000)