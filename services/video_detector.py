"""
services/video_detector.py
--------------------------
Deepfake video detection using a pretrained Vision Transformer (ViT).

APPROACH
────────
Instead of hand-crafted heuristics (which proved brittle across video types),
we run a pretrained deepfake-detection model on sampled face crops and
aggregate the per-frame scores into a final verdict.

PRIMARY MODEL
─────────────
  prithivMLmods/Deep-Fake-Detector-v2-Model
  - Architecture: ViT (google/vit-base-patch16-224)
  - Trained on large real + deepfake image dataset
  - F1: 0.92  |  Accuracy: 92%  (validation set)
  - Labels: "Deepfake" / "Realism"
  - Updated: Jan 2025

PIPELINE
────────
1. Sample up to MAX_FRAMES frames evenly across the video
2. Detect the largest face in each frame (Haar cascade, relaxed params)
3. Crop + pad each face region, resize to 224x224
4. Run ViT inference on each crop -> fake probability
5. Aggregate: weighted mean (centre frames weighted higher),
   plus outlier-resistant median as a cross-check
6. Ensemble with 2 lightweight heuristics that stay valid across
   video types (temporal identity variance + chroma noise ratio)
   to reduce false positives on blurry/compressed real footage
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor
import torch

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_ID       = "prithivMLmods/Deep-Fake-Detector-v2-Model"
MAX_FRAMES     = 30
MIN_FACE_SIZE  = (60, 60)
FACE_PAD       = 0.25


# ── Data classes ──────────────────────────────────────────────────────────────
@dataclass
class FrameFinding:
    name: str
    value: float
    score: float      # 0 = real, 1 = AI/fake
    detail: str


@dataclass
class VideoReport:
    findings: list[FrameFinding] = field(default_factory=list)
    overall_score: float = 0.0
    verdict: str = "UNKNOWN"
    confidence: float = 0.0
    frames_analyzed: int = 0
    faces_detected: int = 0
    duration_s: float = 0.0
    fps: float = 0.0
    resolution: tuple = (0, 0)
    error: Optional[str] = None


# ── Model loading (cached) ────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def _load_vit():
    """Load ViT model and processor once, keep in memory."""
    logger.info("Loading deepfake ViT model: %s", MODEL_ID)
    t0 = time.time()
    processor = ViTImageProcessor.from_pretrained(MODEL_ID)
    model     = ViTForImageClassification.from_pretrained(MODEL_ID)
    model.eval()
    logger.info("Model loaded in %.1fs", time.time() - t0)
    return processor, model


def _vit_fake_prob(pil_img: Image.Image) -> float:
    """
    Run one face crop through the ViT and return P(fake) in [0, 1].
    Model labels: 'Deepfake' and 'Realism'.
    """
    processor, model = _load_vit()
    inputs = processor(images=pil_img.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    probs  = torch.softmax(logits, dim=1).squeeze().tolist()
    labels = [model.config.id2label[i].lower() for i in range(len(probs))]

    fake_keywords = {"deepfake", "fake", "artificial", "generated"}
    for i, lbl in enumerate(labels):
        if any(kw in lbl for kw in fake_keywords):
            return float(probs[i])

    logger.warning("Unexpected model labels: %s — using index 0 as fake", labels)
    return float(probs[0])


# ── Video helpers ─────────────────────────────────────────────────────────────
def _load_face_detector():
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(path)


def _sample_frames(cap: cv2.VideoCapture, n: int) -> list[np.ndarray]:
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 300
    indices = np.linspace(0, max(total - 1, 1), min(n, total), dtype=int)
    frames  = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret and frame is not None:
            frames.append(frame)
    return frames


def _detect_face(frame: np.ndarray, detector) -> Optional[tuple]:
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.1, 5, minSize=MIN_FACE_SIZE)
    if len(faces) > 0:
        return max(faces, key=lambda f: f[2] * f[3])
    faces = detector.detectMultiScale(gray, 1.05, 3, minSize=(40, 40))
    if len(faces) > 0:
        return max(faces, key=lambda f: f[2] * f[3])
    return None


def _crop_face_pil(frame: np.ndarray, bbox: tuple) -> Image.Image:
    x, y, w, h = bbox
    px = int(w * FACE_PAD);  py = int(h * FACE_PAD)
    x1 = max(0, x - px);    y1 = max(0, y - py)
    x2 = min(frame.shape[1], x + w + px)
    y2 = min(frame.shape[0], y + h + py)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        crop = frame[y:y+h, x:x+w]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb).resize((224, 224))


def _assess_quality(frames: list[np.ndarray]) -> dict:
    sharpness = []
    for f in frames[:15]:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        sharpness.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
    mean_s = float(np.mean(sharpness))
    qs     = min(1.0, mean_s / 300.0)
    return {
        "mean_sharpness": round(mean_s, 1),
        "quality_score":  round(qs, 3),
        "is_low_quality": qs < 0.3,
    }


# ── Lightweight heuristics (corroboration only) ───────────────────────────────
def _sigmoid(x, c, s):
    return float(1.0 / (1.0 + np.exp(-s * (x - c))))


def _temporal_identity_variance(face_crops_bgr: list[np.ndarray]) -> float:
    """
    Std of inter-frame face histogram correlation.
    Face swap: near-zero std (same face every frame).
    Real: high std (expressions/lighting shift naturally).
    Returns AI score 0-1.
    """
    resized = [cv2.resize(c, (64, 64)) for c in face_crops_bgr]
    corrs   = []
    for i in range(1, len(resized)):
        h1 = cv2.calcHist([resized[i-1]], [0,1,2], None, [8,8,8], [0,256]*3)
        h2 = cv2.calcHist([resized[i]],   [0,1,2], None, [8,8,8], [0,256]*3)
        corrs.append(float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)))
    if not corrs:
        return 0.0
    return round(1.0 - _sigmoid(float(np.std(corrs)), 0.12, 50.0), 3)


def _chroma_noise_ratio(
    frames: list[np.ndarray], bboxes: list[tuple]
) -> float:
    """
    Face chroma noise vs background chroma noise.
    Swap generators smooth the Cb channel -> face/bg ratio < 1.
    Returns AI score 0-1.
    """
    def _noise(patch):
        b = cv2.GaussianBlur(patch, (5, 5), 0)
        return float(np.std(patch.astype(np.float32) - b.astype(np.float32)))

    ratios = []
    for frame, (x, y, w, h) in zip(frames, bboxes):
        ycrcb   = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        face_cb = ycrcb[y:y+h, x:x+w, 2]
        bg_y2   = min(y + h + 10, frame.shape[0] - h - 1)
        if bg_y2 <= 0 or bg_y2 + h >= frame.shape[0]:
            continue
        bg_cb = ycrcb[bg_y2:bg_y2+h, max(0, x):max(0, x)+w, 2]
        if bg_cb.size < 100:
            continue
        bg_n = _noise(bg_cb)
        if bg_n > 0.05:
            ratios.append(_noise(face_cb) / (bg_n + 1e-9))
    if not ratios:
        return 0.0
    return round(1.0 - _sigmoid(float(np.mean(ratios)), 0.95, 15.0), 3)


# ── Public API ────────────────────────────────────────────────────────────────
def analyze(video_bytes: bytes, filename: str = "") -> VideoReport:
    """
    Full deepfake analysis. Returns a VideoReport with per-frame ViT scores
    plus two corroborating heuristics.
    """
    report = VideoReport()

    suffix = os.path.splitext(filename)[-1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            report.error = "Could not open video. Ensure ffmpeg is installed."
            return report

        fps   = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        report.fps        = round(fps, 2)
        report.duration_s = round(total / fps, 2) if fps > 0 else 0.0
        report.resolution = (w, h)

        if total < 5:
            report.error = "Video too short (< 5 frames)."
            cap.release()
            return report

        frames = _sample_frames(cap, MAX_FRAMES)
        cap.release()
        report.frames_analyzed = len(frames)

        # ── Quality note ──────────────────────────────────────────────────────
        quality = _assess_quality(frames)
        quality_label = "LOW" if quality["is_low_quality"] else (
            "MEDIUM" if quality["quality_score"] < 0.65 else "HIGH"
        )
        report.findings.append(FrameFinding(
            name="Video Quality",
            value=quality["quality_score"],
            score=0.0,
            detail=(
                f"Sharpness={quality['mean_sharpness']:.0f} — Quality: {quality_label}. "
                + ("⚠️ Low quality may reduce ViT accuracy."
                   if quality["is_low_quality"] else
                   "Quality sufficient for reliable analysis.")
            ),
        ))

        # ── Face detection ─────────────────────────────────────────────────────
        detector       = _load_face_detector()
        face_crops_bgr : list[np.ndarray] = []
        face_crops_pil : list[Image.Image] = []
        face_bboxes    : list[tuple]       = []
        frame_indices  : list[int]         = []

        for i, frame in enumerate(frames):
            bbox = _detect_face(frame, detector)
            if bbox is not None:
                pil = _crop_face_pil(frame, bbox)
                x, y, bw, bh = bbox
                bgr_crop = frame[max(0, y):y+bh, max(0, x):x+bw]
                if bgr_crop.size > 0:
                    face_crops_bgr.append(bgr_crop)
                    face_crops_pil.append(pil)
                    face_bboxes.append(bbox)
                    frame_indices.append(i)

        report.faces_detected = len(face_crops_pil)

        if len(face_crops_pil) < 3:
            report.findings.append(FrameFinding(
                name="Face Detection",
                value=float(len(face_crops_pil)),
                score=0.0,
                detail=(
                    f"Only {len(face_crops_pil)} face(s) detected across "
                    f"{len(frames)} sampled frames. "
                    "Running ViT on full frames instead — less accurate."
                ),
            ))
            for i, frame in enumerate(frames[:15]):
                rgb = cv2.cvtColor(cv2.resize(frame, (224, 224)), cv2.COLOR_BGR2RGB)
                face_crops_pil.append(Image.fromarray(rgb))
                frame_indices.append(i)

        # ── ViT inference ──────────────────────────────────────────────────────
        fake_probs: list[float] = []
        t0 = time.time()
        for pil in face_crops_pil:
            try:
                fake_probs.append(_vit_fake_prob(pil))
            except Exception as e:
                logger.warning("ViT inference failed on crop: %s", e)

        elapsed = time.time() - t0

        if not fake_probs:
            report.error   = "ViT inference failed on all crops."
            report.verdict = "UNKNOWN"
            return report

        mean_prob   = float(np.mean(fake_probs))
        median_prob = float(np.median(fake_probs))
        max_prob    = float(np.max(fake_probs))
        min_prob    = float(np.min(fake_probs))

        # Centre-weighted mean
        n       = len(fake_probs)
        weights = np.ones(n)
        mid     = n // 2
        for i in range(n):
            if abs(i - mid) <= n // 4:
                weights[i] = 1.5
        weighted_mean = float(np.average(fake_probs, weights=weights))

        report.findings.append(FrameFinding(
            name="ViT Deepfake Model",
            value=round(mean_prob, 4),
            score=round(weighted_mean, 3),
            detail=(
                f"Analysed {len(fake_probs)} face crops in {elapsed:.1f}s — "
                f"mean P(fake)={mean_prob:.3f}, median={median_prob:.3f}, "
                f"range=[{min_prob:.3f}–{max_prob:.3f}]"
            ),
        ))

        # ── Corroborating heuristics ───────────────────────────────────────────
        scores_weights: list[tuple[float, float]] = [
            (weighted_mean, 8.0),
        ]

        if len(face_crops_bgr) >= 4:
            id_score = _temporal_identity_variance(face_crops_bgr)
            report.findings.append(FrameFinding(
                name="Temporal Identity Variance",
                value=0.0,
                score=id_score,
                detail=(
                    "Face identity variance across frames — "
                    f"{'unnaturally stable (face-swap signature)' if id_score > 0.5 else 'natural variation'}"
                ),
            ))
            scores_weights.append((id_score, 1.5))

            if len(face_bboxes) >= 4:
                chroma_score = _chroma_noise_ratio(
                    [frames[i] for i in frame_indices[:len(face_bboxes)]],
                    face_bboxes,
                )
                report.findings.append(FrameFinding(
                    name="Chroma Noise Distribution",
                    value=0.0,
                    score=chroma_score,
                    detail=(
                        "Face vs background chroma noise — "
                        f"{'face chroma too smooth (swap artifact)' if chroma_score > 0.5 else 'natural chroma noise'}"
                    ),
                ))
                scores_weights.append((chroma_score, 1.0))

        # ── Ensemble ──────────────────────────────────────────────────────────
        total_w = sum(wt for _, wt in scores_weights)
        w_avg   = sum(s * wt for s, wt in scores_weights) / total_w
        overall = round(w_avg * 100, 1)

        # Majority vote guard
        ai_votes    = sum(1 for s, _ in scores_weights if s > 0.5)
        majority_ai = ai_votes > len(scores_weights) - ai_votes
        if (w_avg > 0.5) != majority_ai:
            w_avg   = 0.5 + (w_avg - 0.5) * 0.5
            overall = round(w_avg * 100, 1)

        if overall >= 52:
            report.verdict    = "AI / DEEPFAKE"
            report.confidence = overall
        elif overall <= 40:
            report.verdict    = "REAL"
            report.confidence = round(100 - overall, 1)
        else:
            report.verdict    = "UNCERTAIN"
            report.confidence = round(50 + abs(overall - 50), 1)

        report.overall_score = overall

    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    logger.info(
        "Video analysis: verdict=%s score=%.1f frames=%d faces=%d",
        report.verdict, report.overall_score,
        report.frames_analyzed, report.faces_detected,
    )
    return report
