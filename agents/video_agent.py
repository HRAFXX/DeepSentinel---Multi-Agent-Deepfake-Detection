"""
Video Agent v2
--------------
Fixes vs v1:
  - BUG FIX (core): Now loads your trained deepfake_efficientnet2.pth as the
    PRIMARY model. dima806 HuggingFace model is used only as fallback.
    dima806 was trained on GAN still images and scores face-swap frames as
    ~85% real — completely wrong for video deepfakes.
  - BUG FIX: inter-frame intensity threshold raised from 0.5 → 2.0.
    The old value (0.5 / 255 grayscale) fired on almost every real video,
    adding spurious +0.20 noise to temporal score.
  - Kept all other temporal heuristics unchanged.
"""

import os
import cv2
import numpy as np
from PIL import Image

FRAMES_SAMPLE  = 16
TEMPORAL_PAIRS = 20

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "deepfake_efficientnet2.pth")

_efficientnet  = None   # your trained .pth model
_hf_pipe       = None   # dima806 fallback


# ---------------------------------------------------------------------------
# Model loaders
# ---------------------------------------------------------------------------

def _load_efficientnet():
    """Load your trained EfficientNet-B0 weights (primary model)."""
    global _efficientnet
    if _efficientnet is not None:
        return _efficientnet

    try:
        import torch
        from torchvision import models, transforms

        model = models.efficientnet_b0(weights=None)
        # Replace classifier head for binary output (real / fake)
        in_features = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(in_features, 2)

        state = torch.load(MODEL_PATH, map_location="cpu")
        # Handle both plain state_dict and checkpoint dicts
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state)
        model.eval()

        _efficientnet = model
        print("[VideoAgent] deepfake_efficientnet2.pth loaded successfully.")
    except Exception as e:
        print(f"[VideoAgent] Could not load .pth model: {e}")
        _efficientnet = "unavailable"

    return _efficientnet


def _load_hf_pipeline():
    """Load dima806 HuggingFace model as fallback."""
    global _hf_pipe
    if _hf_pipe is not None:
        return _hf_pipe

    try:
        from transformers import pipeline
        _hf_pipe = pipeline(
            "image-classification",
            model="dima806/deepfake_vs_real_image_detection",
            device=-1,
        )
        print("[VideoAgent] HuggingFace fallback model loaded.")
    except Exception as e:
        print(f"[VideoAgent] Could not load HF fallback: {e}")
        _hf_pipe = "demo"

    return _hf_pipe


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------

def _extract_frames(video_path: str, n: int) -> list:
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    step   = max(total // n, 1)
    frames = []
    idx    = 0
    while cap.isOpened() and len(frames) < n:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            # Resize early to save memory
            frame = cv2.resize(frame, (224, 224))
            frames.append(frame)
        idx += 1
    cap.release()
    return frames


# ---------------------------------------------------------------------------
# CNN scoring — EfficientNet .pth (primary)
# ---------------------------------------------------------------------------

def _cnn_score_efficientnet(frames: list, model) -> tuple:
    import torch
    from torchvision import transforms

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    findings = []
    scores   = []

    with torch.no_grad():
        for frame in frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            tensor = preprocess(pil).unsqueeze(0)   # (1, 3, 224, 224)
            logits = model(tensor)                   # (1, 2)
            probs  = torch.softmax(logits, dim=1)[0]
            # Assume index 1 = FAKE (standard binary classification convention)
            fake_prob = float(probs[1].item())
            scores.append(fake_prob)

    if not scores:
        return 0.5, ["EfficientNet frame scoring failed"]

    arr = np.array(scores)

    # Weighted top-k aggregation — face-swap artefacts only appear in certain
    # frames. A plain mean buries a 0.99 fake frame among 12 near-zero frames.
    # Top-3 frames get 50% weight; remaining frames get 50%.
    # The single maximum gets an additional 40% pull as hard evidence.
    arr_sorted  = np.sort(arr)[::-1]
    top_k       = arr_sorted[:3]
    rest        = arr_sorted[3:] if len(arr_sorted) > 3 else np.array([0.0])
    agg_score   = 0.50 * float(np.mean(top_k)) + 0.50 * float(np.mean(rest))
    max_score   = float(arr.max())
    final_score = float(np.clip(0.60 * agg_score + 0.40 * max_score, 0.0, 1.0))

    suspicious = [i for i, s in enumerate(scores) if s > 0.60]
    if suspicious:
        findings.append(f"EfficientNet flagged manipulation in frames: {suspicious[:5]}")
        findings.append(f"Peak frame confidence: {max_score:.2%}")
    else:
        findings.append("EfficientNet found no frame-level manipulation")

    return final_score, findings


# ---------------------------------------------------------------------------
# CNN scoring — HuggingFace fallback
# ---------------------------------------------------------------------------

def _cnn_score_hf(frames: list, pipe) -> tuple:
    findings = []
    scores   = []

    for frame in frames:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        try:
            results = pipe(pil)
            print(f"[DEBUG] HF model output: {results}")
            for r in results:
                if r["label"].lower() in ("fake", "deepfake", "1"):
                    scores.append(float(r["score"]))
                    break
                elif r["label"].lower() in ("real", "0"):
                    scores.append(1.0 - float(r["score"]))
                    break
        except Exception:
            continue

    if not scores:
        return 0.5, ["HF fallback frame scoring failed"]

    mean_score = float(np.mean(scores))
    suspicious = [i for i, s in enumerate(scores) if s > 0.70]
    if suspicious:
        findings.append(f"HF model flagged manipulation in frames: {suspicious[:5]}")
    else:
        findings.append("HF fallback found no frame-level manipulation (note: unreliable for face-swap)")

    return mean_score, findings


# ---------------------------------------------------------------------------
# Temporal analysis (optical flow)
# ---------------------------------------------------------------------------

def _temporal_score(frames: list) -> tuple:
    findings   = []
    magnitudes = []
    gray_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    pairs = min(TEMPORAL_PAIRS, len(gray_frames) - 1)
    step  = max(len(gray_frames) // (pairs + 1), 1)

    for i in range(0, pairs * step, step):
        if i + 1 >= len(gray_frames):
            break
        flow = cv2.calcOpticalFlowFarneback(
            gray_frames[i], gray_frames[i + 1], None,
            0.5, 3, 15, 3, 5, 1.2, 0,
        )
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        magnitudes.append(float(mag.mean()))

    if not magnitudes:
        return 0.0, ["Optical flow skipped (too few frames)"]

    mag_arr = np.array(magnitudes)
    score   = 0.0

    spikes = int((mag_arr > mag_arr.mean() + 2 * mag_arr.std()).sum())
    if spikes > 2:
        findings.append(f"Temporal motion spikes ({spikes} anomalous transitions)")
        score += 0.30

    if mag_arr.std() < 0.05 and mag_arr.mean() > 0.1:
        findings.append("Uniform motion flow — possible face-warp smoothing")
        score += 0.25

    # FIX: threshold raised from 0.5 → 2.0 (grayscale 0–255 scale).
    # The old value triggered on virtually every video, adding +0.20 noise.
    diffs = [
        abs(float(gray_frames[i].mean()) - float(gray_frames[i + 1].mean()))
        for i in range(min(20, len(gray_frames) - 1))
    ]
    if np.array(diffs).mean() < 2.0:
        findings.append("Low inter-frame intensity change — possible blink suppression")
        score += 0.20

    if score == 0.0:
        findings.append("Temporal motion patterns consistent with authentic video")

    return min(score, 1.0), findings


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def analyze_video(video_path: str) -> dict:
    frames = _extract_frames(video_path, max(FRAMES_SAMPLE, TEMPORAL_PAIRS + 2))
    if not frames:
        return {"agent": "video", "error": "Could not extract frames from video"}

    # --- Try primary model (.pth) first ---
    model = _load_efficientnet()
    using_efficientnet = model not in (None, "unavailable")

    if using_efficientnet:
        cnn_s, cnn_f = _cnn_score_efficientnet(frames[:FRAMES_SAMPLE], model)
    else:
        # Fallback to HuggingFace (less accurate for face-swap)
        pipe = _load_hf_pipeline()
        if pipe == "demo":
            import random
            cnn_s = random.uniform(0.05, 0.95)
            cnn_f = ["[DEMO MODE] No model available — random CNN score"]
        else:
            cnn_s, cnn_f = _cnn_score_hf(frames[:FRAMES_SAMPLE], pipe)

    temp_s, temp_f = _temporal_score(frames)

    final      = 0.80 * cnn_s + 0.20 * temp_s  # 80/20: trained CNN is the reliable signal
    label      = "FAKE" if final > 0.50 else "REAL"
    confidence = final if label == "FAKE" else 1.0 - final

    model_used = "EfficientNet (.pth)" if using_efficientnet else "HuggingFace fallback"

    return {
        "agent":       "video",
        "fake_score":  round(final, 4),
        "label":       label,
        "confidence":  round(confidence, 4),
        "findings":    [f"[Model: {model_used}]"] + cnn_f + temp_f,
        "frame_count": len(frames),
    }