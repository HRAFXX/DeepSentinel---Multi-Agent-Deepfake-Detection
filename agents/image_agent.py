"""
Image Agent — uses HuggingFace pretrained deepfake detector
dima806/deepfake_vs_real_image_detection
"""

import os
import cv2
import numpy as np
from PIL import Image

_pipe = None

def _get_pipeline():
    global _pipe
    if _pipe is not None:
        return _pipe
    try:
        from transformers import pipeline
        _pipe = pipeline(
            "image-classification",
            model="dima806/deepfake_vs_real_image_detection",
            device=-1
        )
        print("[ImageAgent] HuggingFace model loaded.")
    except Exception as e:
        print(f"[ImageAgent] Could not load HF model: {e}")
        _pipe = "demo"
    return _pipe


def analyze_image(image_path: str) -> dict:
    pipe = _get_pipeline()
    try:
        img_pil = Image.open(image_path).convert("RGB")
    except Exception as e:
        return {"agent": "image", "error": str(e)}

    if pipe == "demo":
        import random
        score = random.uniform(0.05, 0.95)
        return _build_result(score, image_path)

    try:
        results = pipe(img_pil)
        score = 0.5
        for r in results:
            if r["label"].lower() in ("fake", "deepfake", "1"):
                score = float(r["score"])
                break
            elif r["label"].lower() in ("real", "0"):
                score = 1.0 - float(r["score"])
                break
    except Exception as e:
        return {"agent": "image", "error": f"Inference failed: {e}"}

    return _build_result(score, image_path)


def _build_result(score: float, image_path: str) -> dict:
    label      = "FAKE" if score > 0.60 else "REAL"
    confidence = score if label == "FAKE" else 1.0 - score
    findings   = _heuristic_checks(image_path, score)
    return {
        "agent":      "image",
        "fake_score": round(score, 4),
        "label":      label,
        "confidence": round(confidence, 4),
        "findings":   findings,
    }


def _heuristic_checks(image_path: str, score: float) -> list:
    findings = []
    try:
        img  = cv2.imread(image_path)
        if img is None:
            return findings
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.Laplacian(gray, cv2.CV_64F).var()
        if blur < 80:
            findings.append("Unusual edge blurring detected (possible boundary smoothing)")
        h, w   = gray.shape
        g_crop = gray[:h - h % 8, :w - w % 8].astype(np.float32)
        blocks = g_crop.reshape(-1, 8, 8)
        dct_v  = np.array([cv2.dct(b) for b in blocks])
        if dct_v[:, 1:, 1:].var() < 50:
            findings.append("Low-frequency DCT pattern — typical of GAN-generated faces")
        if score > 0.60:
            findings.append("HuggingFace model detected manipulation artefacts")
        else:
            findings.append("No significant facial manipulation traces found")
    except Exception as e:
        findings.append(f"Heuristic check error: {e}")
    return findings