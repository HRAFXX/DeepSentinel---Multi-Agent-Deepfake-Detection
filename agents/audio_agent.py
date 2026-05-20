"""
Audio Agent v6
--------------
Recalibrated for high-quality expressive ElevenLabs voices (e.g. Roger).

Diagnostic values from real ElevenLabs clip:
  ZCR std:        0.112  (old threshold < 0.07 — missed)
  Flatness mean:  0.0287 (old threshold < 0.015 — missed)
  MFCC delta std: 6.39   (old threshold < 2.0 — missed)
  RMS std:        0.026  (old threshold < 0.01 — missed)

Changes vs v5:
  - All four thresholds recalibrated to catch expressive TTS
  - Added heuristic 9:  Spectral centroid drift
  - Added heuristic 10: F0 pitch stability via YIN
  - Scoring weights rebalanced
"""

import os
import numpy as np

SR       = 16000
DURATION = 20


def _load_audio(audio_path: str):
    try:
        import librosa
        y, sr = librosa.load(audio_path, sr=SR, duration=DURATION, mono=True)
        return y, sr
    except Exception as e:
        print(f"[AudioAgent] Load error: {e}")
        return None, None


def _analyze(y: np.ndarray, sr: int) -> tuple:
    import librosa
    findings = []
    score    = 0.0

    # 1. MFCC delta smoothness — recalibrated: was < 2.0, now < 7.5
    mfcc       = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_delta = librosa.feature.delta(mfcc)
    delta_std  = float(mfcc_delta.std())
    if delta_std < 5.0:
        findings.append(f"Unnaturally smooth MFCC transitions (delta std={delta_std:.3f}) — strong TTS indicator")
        score += 0.30
    elif delta_std < 7.5:
        findings.append(f"Moderately smooth MFCC transitions (delta std={delta_std:.3f}) — consistent with neural TTS")
        score += 0.15

    # 2. Harmonic-to-noise ratio
    harmonic = librosa.effects.harmonic(y)
    noise    = y - harmonic
    hnr      = float(np.var(harmonic) / (np.var(noise) + 1e-8))
    if hnr > 300:
        findings.append(f"Very high harmonic-to-noise ratio ({hnr:.0f}) — unnatural cleanliness")
        score += 0.25
    elif hnr > 100:
        findings.append(f"Elevated harmonic-to-noise ratio ({hnr:.0f})")
        score += 0.12

    # 3. Spectral rolloff variance
    rolloff     = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    rolloff_std = float(rolloff.std())
    if rolloff_std < 500:
        findings.append(f"Low spectral rolloff variance ({rolloff_std:.0f}) — consistent with synthesis")
        score += 0.15

    # 4. Chroma variance
    chroma     = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_std = float(chroma.std())
    if chroma_std < 0.12:
        findings.append(f"Low chroma variance ({chroma_std:.3f}) — unnaturally stable pitch content")
        score += 0.12

    # 5. Silence gap uniformity
    intervals = librosa.effects.split(y, top_db=35)
    if len(intervals) > 1:
        gap_lens = [intervals[i][0] - intervals[i - 1][1] for i in range(1, len(intervals))]
        gap_std  = float(np.std(gap_lens))
        if gap_std < 50:
            findings.append("Unnaturally uniform silence gaps — typical of TTS pacing")
            score += 0.15
    else:
        findings.append("No natural pause segmentation — unbroken synthesis flow")
        score += 0.10

    # 6. RMS energy variance — recalibrated: was < 0.01, now < 0.035
    rms     = librosa.feature.rms(y=y)[0]
    rms_std = float(rms.std())
    if rms_std < 0.02:
        findings.append(f"Very low RMS energy variance ({rms_std:.4f}) — over-controlled dynamics")
        score += 0.15
    elif rms_std < 0.035:
        findings.append(f"Low RMS energy variance ({rms_std:.4f}) — controlled dynamics typical of TTS")
        score += 0.08

    # 7. Zero-crossing rate variance — recalibrated: was < 0.07, now < 0.13
    zcr     = librosa.feature.zero_crossing_rate(y)[0]
    zcr_std = float(zcr.std())
    if zcr_std < 0.08:
        findings.append(f"Low ZCR variance ({zcr_std:.4f}) — regularity typical of neural TTS")
        score += 0.18
    elif zcr_std < 0.13:
        findings.append(f"Slightly low ZCR variance ({zcr_std:.4f}) — moderately consistent with TTS")
        score += 0.10

    # 8. Spectral flatness — recalibrated: was < 0.015, now < 0.04
    flatness      = librosa.feature.spectral_flatness(y=y)[0]
    flatness_mean = float(flatness.mean())
    if flatness_mean < 0.015:
        findings.append(f"Very low spectral flatness ({flatness_mean:.5f}) — unnaturally tonal")
        score += 0.18
    elif flatness_mean < 0.04:
        findings.append(f"Low spectral flatness ({flatness_mean:.5f}) — more tonal than natural speech")
        score += 0.10

    # 9. NEW: Spectral centroid drift
    centroid     = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    centroid_std = float(centroid.std())
    if centroid_std < 400:
        findings.append(f"Very low spectral centroid drift ({centroid_std:.0f} Hz) — smooth synthesis trajectory")
        score += 0.20
    elif centroid_std < 600:
        findings.append(f"Low spectral centroid drift ({centroid_std:.0f} Hz) — consistent with TTS smoothing")
        score += 0.10

    # 10. NEW: F0 pitch stability via YIN
    try:
        f0     = librosa.yin(y, fmin=60, fmax=400, sr=sr)
        voiced = f0[(f0 > 70) & (f0 < 380)]
        if len(voiced) > 20:
            f0_std = float(voiced.std())
            if f0_std < 15:
                findings.append(f"Very stable F0 contour (std={f0_std:.1f} Hz) — unnatural pitch regularity")
                score += 0.25
            elif f0_std < 25:
                findings.append(f"Slightly stable F0 contour (std={f0_std:.1f} Hz) — consistent with TTS")
                score += 0.12
    except Exception:
        pass

    if score == 0.0:
        findings.append("No significant synthetic speech patterns detected")

    return min(score, 1.0), findings


def analyze_audio(audio_path: str) -> dict:
    y, sr = _load_audio(audio_path)

    if y is None:
        return {
            "agent":      "audio",
            "fake_score": 0.5,
            "label":      "UNKNOWN",
            "confidence": 0.0,
            "findings":   ["Could not load audio file"],
        }

    score, findings = _analyze(y, sr)
    print(f"[AudioAgent] Heuristic score: {score:.4f} | findings: {len(findings)}")

    label      = "FAKE" if score > 0.40 else "REAL"
    confidence = score if label == "FAKE" else 1.0 - score

    return {
        "agent":      "audio",
        "fake_score": round(score, 4),
        "label":      label,
        "confidence": round(confidence, 4),
        "findings":   findings,
    }