"""
Fusion Layer v2
---------------
Fixes vs v1:
  - BUG FIX: FAKE_THRESHOLD lowered from 0.52 → 0.40.
    For audio-only detections the weight_total is 0.20, so the normalised
    final_score correctly reflects the audio agent score. But the audio agent
    labels FAKE at >0.40 — keeping the fusion threshold at 0.52 meant a
    moderately confident audio FAKE result (score ~0.45) would still show
    REAL in the UI. Both thresholds are now aligned at 0.40.
  - Added per-agent weight normalisation comment for clarity.

Weights reflect reliability:
  - Video agent  → highest (frame CNN + temporal)
  - Image agent  → medium  (CNN only)
  - Audio agent  → lowest  (heuristics only, no trained model)
"""

# Per-agent confidence weights
AGENT_WEIGHTS = {
    "video": 0.50,
    "image": 0.30,
    "audio": 0.20,
}

# FIX: was 0.52 — misaligned with audio agent's own FAKE threshold of 0.40,
# causing moderately confident audio FAKE detections to show as REAL in UI.
FAKE_THRESHOLD = 0.40


def fuse(agent_results: list[dict]) -> dict:
    """
    Parameters
    ----------
    agent_results : list of individual agent result dicts

    Returns
    -------
    {
        "final_score":  float,
        "label":        "REAL" | "FAKE",
        "confidence":   float,          # 0-100 %
        "agent_scores": dict,           # per-agent breakdown
        "all_findings": list[str]
    }
    """
    weighted_sum  = 0.0
    weight_total  = 0.0
    agent_scores  = {}
    all_findings  = []

    for result in agent_results:
        if "error" in result:
            continue
        agent  = result["agent"]
        score  = result["fake_score"]
        weight = AGENT_WEIGHTS.get(agent, 0.25)

        weighted_sum += score * weight
        weight_total += weight
        agent_scores[agent] = {
            "fake_score": score,
            "label":      result["label"],
            "confidence": result["confidence"],
        }
        all_findings.extend(result.get("findings", []))

    if weight_total == 0:
        return {
            "final_score":  0.0,
            "label":        "UNKNOWN",
            "confidence":   0.0,
            "agent_scores": {},
            "all_findings": ["No agents produced valid results"],
        }

    # Normalise by actual weights present (handles single-agent cases correctly)
    final_score = weighted_sum / weight_total
    label       = "FAKE" if final_score > FAKE_THRESHOLD else "REAL"
    confidence  = round((final_score if label == "FAKE" else 1.0 - final_score) * 100, 1)

    return {
        "final_score":  round(final_score, 4),
        "label":        label,
        "confidence":   confidence,
        "agent_scores": agent_scores,
        "all_findings": all_findings,
    }