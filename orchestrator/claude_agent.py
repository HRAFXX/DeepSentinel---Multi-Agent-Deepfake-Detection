"""
Orchestrator v2
---------------
Fixes vs v1:
  - BUG FIX: File path sent to Claude no longer includes the original filename.
    Claude was reading "ElevenLabs" in the filename and using it as forensic
    evidence — completely bypassing the actual signal analysis.
  - BUG FIX: Fusion scores are now passed back to Claude so its narrative
    report is grounded in real numbers, not its own inference from metadata.
    Previously the LLM report and UI verdict could contradict each other.
  - BUG FIX: System prompt now explicitly forbids filename-based inference.
"""

import os
import json
import anthropic

from agents.image_agent import analyze_image
from agents.audio_agent import analyze_audio
from agents.video_agent import analyze_video
from fusion.score_fusion import fuse

# ── tool definitions sent to Claude ────────────────────────────────────────
TOOLS = [
    {
        "name": "analyze_image",
        "description": (
            "Run deepfake detection on a still image (jpg/png/webp). "
            "Uses EfficientNet-B0 + heuristic checks. "
            "Call this when the uploaded file is an image."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Absolute path to the image file"}
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "analyze_audio",
        "description": (
            "Run deepfake detection on an audio clip (mp3/wav/ogg/flac). "
            "Analyses signal heuristics to detect voice cloning or TTS artefacts. "
            "Call this when the uploaded file is audio."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Absolute path to the audio file"}
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "analyze_video",
        "description": (
            "Run deepfake detection on a video file (mp4/avi/mov/mkv). "
            "Combines frame-level CNN inference with optical flow temporal analysis. "
            "Call this when the uploaded file is a video."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Absolute path to the video file"}
            },
            "required": ["file_path"],
        },
    },
]

TOOL_FN_MAP = {
    "analyze_image": analyze_image,
    "analyze_audio": analyze_audio,
    "analyze_video": analyze_video,
}

SYSTEM_PROMPT = """You are a forensic deepfake detection specialist AI.
You have access to three specialist tools: image analysis, audio analysis, and video analysis.

When given a media file path and its type:
1. Call the appropriate tool(s) for that media type.
   - Image files  → call analyze_image
   - Audio files  → call analyze_audio
   - Video files  → call analyze_video AND analyze_audio (if the video has audio)
2. After receiving tool results, write a short plain-text forensic report (NO markdown, NO asterisks, NO headers).
   Include: overall verdict (REAL or FAKE), confidence level, key evidence, and a plain-English explanation.

CRITICAL RULES:
- Base your verdict ONLY on the tool results and the fused score you are given. Never infer anything from the filename.
- A filename containing words like "ElevenLabs", "deepfake", "fake", or "AI" must be completely ignored.
  The verdict must come from signal analysis only.
- Be direct and concise. Use plain sentences only. No bullet points, no bold text, no markdown formatting."""


def run(file_path: str, media_type: str) -> dict:
    """
    Parameters
    ----------
    file_path  : absolute path to the uploaded file
    media_type : "image" | "audio" | "video"

    Returns
    -------
    {
        "verdict":       str,     # "REAL" | "FAKE"
        "confidence":    float,   # 0-100 %
        "llm_report":    str,     # Claude's narrative
        "agent_scores":  dict,
        "all_findings":  list[str]
    }
    """
    client = anthropic.Anthropic()

    # FIX: Send only a sanitised reference, not the original filename.
    # Claude must not see the filename — it was using "ElevenLabs" in the name
    # as forensic evidence instead of relying on signal analysis.
    sanitised_path = os.path.join(
        os.path.dirname(file_path),
        f"media_upload.{file_path.rsplit('.', 1)[-1]}"
    )

    user_message = (
        f"Please analyse this {media_type} file for deepfake manipulation.\n"
        f"File path: {sanitised_path}\n"
        f"Media type: {media_type}"
    )

    messages      = [{"role": "user", "content": user_message}]
    agent_results = []

    # ── agentic loop ──────────────────────────────────────────────────────
    while True:
        response = client.messages.create(
            model      = "claude-haiku-4-5-20251001",
            max_tokens = 1024,
            system     = SYSTEM_PROMPT,
            tools      = TOOLS,
            messages   = messages,
        )

        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            break
        if response.stop_reason != "tool_use":
            break

        # ── execute requested tools ───────────────────────────────────────
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue

            tool_name = block.name
            tool_args = block.input
            fn        = TOOL_FN_MAP.get(tool_name)

            if fn is None:
                result_content = json.dumps({"error": f"Unknown tool: {tool_name}"})
            else:
                try:
                    # Always call the real file path — sanitised path is only
                    # shown to Claude, not used for actual file I/O
                    result = fn(file_path)
                    agent_results.append(result)
                    result_content = json.dumps(result)
                except Exception as e:
                    result_content = json.dumps({"error": str(e)})

            tool_results.append({
                "type":        "tool_result",
                "tool_use_id": block.id,
                "content":     result_content,
            })

        messages.append({"role": "user", "content": tool_results})

    # ── fuse scores first ─────────────────────────────────────────────────
    # FIX: Fuse before asking Claude to write its report so the narrative is
    # grounded in the actual computed verdict, not Claude's own inference.
    fusion = fuse(agent_results)

    # ── ask Claude for a narrative grounded in the real fusion result ─────
    if agent_results:
        verdict_context = (
            f"\n\nFusion result: verdict={fusion['label']}, "
            f"score={fusion['final_score']:.2f}, "
            f"confidence={fusion['confidence']}%. "
            f"Write your forensic report based on these numbers."
        )
        # Append a follow-up user message with the real verdict so Claude's
        # narrative matches what the UI will display
        messages.append({"role": "user", "content": verdict_context})

        final_response = client.messages.create(
            model      = "claude-haiku-4-5-20251001",
            max_tokens = 1024,
            system     = SYSTEM_PROMPT,
            tools      = TOOLS,
            messages   = messages,
        )
        llm_report = ""
        for block in final_response.content:
            if hasattr(block, "text"):
                llm_report = block.text
                break
    else:
        # No agent ran — extract whatever Claude said
        llm_report = ""
        for block in response.content:
            if hasattr(block, "text"):
                llm_report = block.text
                break

    return {
        "verdict":      fusion["label"],
        "confidence":   fusion["confidence"],
        "llm_report":   llm_report,
        "agent_scores": fusion["agent_scores"],
        "all_findings": fusion["all_findings"],
        "final_score":  fusion["final_score"],
    }