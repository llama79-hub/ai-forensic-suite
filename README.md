# 🛡️ AI Forensic Suite

> **AI Forensic Suite** — A Streamlit app for detecting AI-generated and deepfake media. Supports image, audio, and video analysis using Hugging Face ViT models, Error Level Analysis, EXIF metadata forensics, 6-signal audio detection, frame-level video inference, and frequency-domain (DCT/DWT) watermark injection and detection.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Features

### 🖼️ Image Analysis
- AI vs real detection using Hugging Face ViT models (fast CNN + deep ViT scan modes)
- Error Level Analysis (ELA) to detect manipulation and compositing seams
- EXIF & C2PA metadata forensics — extracts camera data, GPS, software signatures, and content authenticity markers

### 🎙️ Audio Analysis
- 6-signal deepfake detection: spectral flatness, MFCC variance, pitch jitter, zero-crossing rate, silence ratio, high-frequency energy cutoff
- Identifies TTS (text-to-speech) and voice cloning artefacts

### 🎬 Video Analysis
- Frame-level ViT inference on sampled face crops using [`prithivMLmods/Deep-Fake-Detector-v2-Model`](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model) (92% F1)
- Corroborating heuristics: temporal identity variance and chroma noise distribution
- Video quality pre-check to flag unreliable results on low-quality footage

### ✍️ Watermark Injection & Detection
- Invisible digital watermarking using DCT and DWT frequency-domain techniques
- Watermarks survive JPEG compression and mild resizing
- No original image required for decode

---

## Project Structure

```
ai_forensic_suite/
├── main.py               # Streamlit UI (5 tabs, no business logic)
├── config.py             # All constants and tunables
├── utils.py              # File validation and helpers
├── requirements.txt      # Python dependencies
├── packages.txt          # System dependencies (ffmpeg for Streamlit Cloud)
└── services/
    ├── __init__.py
    ├── ai_detector.py    # HuggingFace image inference + LRU/SHA-256 caching
    ├── ela.py            # Error Level Analysis
    ├── metadata.py       # EXIF / C2PA scanner
    ├── watermark.py      # DCT + DWT watermark encode/decode
    ├── audio_detector.py # 6-signal audio deepfake detection
    └── video_detector.py # Frame-level ViT video deepfake detection
```

---

## Setup

### Local

```bash
git clone https://github.com/your-username/ai-forensic-suite.git
cd ai-forensic-suite
pip install -r requirements.txt
streamlit run main.py
```

> **FFmpeg** is required for video analysis. Install it and add to PATH, or install `imageio-ffmpeg` which bundles it:
> ```bash
> pip install imageio-ffmpeg
> ```

### Streamlit Cloud

1. Push the repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect your repo
3. Set entry point to `main.py`
4. `packages.txt` (containing `ffmpeg`) handles the system dependency automatically

---

## Tech Stack

| Layer | Library |
|---|---|
| UI | Streamlit |
| ML Models | Hugging Face Transformers (ViT) |
| Computer Vision | OpenCV, Pillow |
| Signal Processing | NumPy, SciPy, librosa |
| Deep Learning | PyTorch |

---

## Architecture

6 decoupled service modules, each with a single responsibility:

| Service | Responsibility |
|---|---|
| `ai_detector` | HuggingFace inference + LRU model cache + SHA-256 result cache |
| `ela` | Error Level Analysis + numeric anomaly score |
| `metadata` | EXIF extraction + C2PA content authenticity check |
| `watermark` | DCT/DWT frequency-domain watermark encode/decode |
| `audio_detector` | 6-signal audio deepfake scoring |
| `video_detector` | Frame sampling + face detection + ViT inference + heuristic ensemble |

---

## Upgrade Paths

- **Redis cache** — replace `_cache` dict in `ai_detector.py` with `redis.Redis()`
- **Model server** — replace `_load_model()` with HTTP call to Triton / TorchServe
- **REST API** — wrap `services/` with a FastAPI router exposing `/analyze`, `/watermark`
- **C2PA** — replace string check in `metadata.py` with the official `c2pa-python` SDK

---

## License

MIT
