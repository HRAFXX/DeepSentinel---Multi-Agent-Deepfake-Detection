# DeepSentinel — Multi-Agent Deepfake Detection

A multi-agent system for deepfake detection across image, audio, and video.
Claude acts as the orchestrator — it calls the right specialist agents, reads their results, and writes a forensic verdict.

## Architecture

```
Media upload
     │
     ▼
LLM Orchestrator (Claude Haiku)
     │  calls tools based on media type
     ├─▶ Image Agent  (EfficientNet-B0 + heuristics)
     ├─▶ Audio Agent  (mel spectrogram CNN + signal heuristics)
     └─▶ Video Agent  (EfficientNet frames + optical flow)
                │
                ▼
         Fusion Layer  (weighted score aggregation)
                │
                ▼
        Final verdict + LLM narrative report
```

## Setup

### 1. Clone and install

```bash
git clone <https://github.com/HRAFXX/DeepSentinel---Multi-Agent-Deepfake-Detection>
cd deepfake-mas
pip install -r requirements.txt
```

### 2. Add your model

Copy your trained model file into the `models/` folder:

```bash
cp /path/to/deepfake_efficientnet2.pth models/
```

If the model file is absent, all agents run in **demo mode** (random scores with heuristics) so you can test the full pipeline.

### 3. Set your API key

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

### 4. Run

```bash
python app.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

## Supported file types

| Type  | Extensions                    |
|-------|-------------------------------|
| Image | jpg, jpeg, png, webp, bmp     |
| Audio | mp3, wav, ogg, flac, m4a      |
| Video | mp4, avi, mov, mkv, webm      |

## Project structure

```
deepfake-mas/
├── app.py                          # Flask entry point
├── requirements.txt
├── models/
│   └── deepfake_efficientnet2.pth  # your trained weights
├── orchestrator/
│   └── claude_agent.py             # Claude tool-use loop
├── agents/
│   ├── image_agent.py              # EfficientNet + heuristics
│   ├── audio_agent.py              # Mel CNN + signal heuristics
│   └── video_agent.py              # Frame CNN + optical flow
├── fusion/
│   └── score_fusion.py             # Weighted score aggregation
├── templates/
│   └── index.html                  # Frontend UI
└── uploads/                        # Temp storage (auto-cleaned)
```

## How the orchestrator works

The Claude API is called in **tool-use mode**. Three tools are registered:
- `analyze_image` — calls the image agent
- `analyze_audio` — calls the audio agent
- `analyze_video` — calls the video agent

Claude decides which tools to invoke based on the uploaded file type, reads the structured JSON results, and writes a natural-language forensic report. For video files, Claude calls both the video agent and the audio agent automatically.

## Training your own audio model

The audio agent (`agents/audio_agent.py`) includes a `MelCNN` class ready to load weights from `models/audio_deepfake.pth`. To train it, use the [ASVspoof 2019 LA dataset](https://datashare.ed.ac.uk/handle/10283/3336) or [FakeAVCeleb](https://github.com/DASH-Lab/FakeAVCeleb) and save the state dict to that path.
