"""
services/audio_detector.py
--------------------------
AI / deepfake audio detection using multiple signal-processing techniques.

DETECTION SIGNALS USED
───────────────────────
1. Spectral Flatness      — AI voices tend to be unnaturally uniform across
                            frequencies. Real speech has sharp peaks and valleys.

2. MFCC Variance          — Mel-Frequency Cepstral Coefficients capture vocal
                            tract shape. AI audio has lower MFCC variance because
                            it lacks the micro-variations of real speech.

3. Zero Crossing Rate     — Rate at which signal crosses zero amplitude.
                            AI-generated audio often shows abnormally consistent ZCR.

4. Silence Ratio          — Deepfakes often have unnaturally clean silence gaps
                            (no breath noise, no ambient hiss).

5. Pitch Consistency      — Real voices have natural micro-jitter (vibrato).
                            TTS / voice-cloned audio is often too pitch-stable.

6. High-Frequency Energy  — AI codecs tend to attenuate or artificially boost
                            frequencies above 8kHz in characteristic ways.

Each signal produces a suspicion score (0–1). A weighted ensemble gives the
final verdict.
"""

from __future__ import annotations

import logging
import io
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── Optional heavy deps — gracefully degrade if missing ──────────────────────
try:
    import librosa
    LIBROSA_OK = True
except ImportError:
    LIBROSA_OK = False
    logger.warning("librosa not installed — audio analysis will be limited.")

try:
    from scipy.signal import welch
    from scipy.stats import kurtosis, skew
    SCIPY_OK = True
except ImportError:
    SCIPY_OK = False


# ── Thresholds (tuned empirically) ───────────────────────────────────────────
_FLATNESS_AI_THRESHOLD   = 0.15   # above this → suspiciously flat spectrum
_MFCC_VAR_AI_THRESHOLD   = 30.0   # below this → suspiciously low variance
_SILENCE_AI_THRESHOLD    = 0.40   # above this → too much perfect silence
_PITCH_JITTER_THRESHOLD  = 0.005  # below this → unnaturally stable pitch
_HF_RATIO_THRESHOLD      = 0.02   # below this → HF energy suspiciously low


@dataclass
class SignalFinding:
    name: str
    value: float
    score: float        # 0 = definitely real, 1 = definitely AI
    detail: str


@dataclass
class AudioReport:
    findings: list[SignalFinding] = field(default_factory=list)
    overall_score: float = 0.0      # 0–100, higher = more likely AI
    verdict: str = "UNKNOWN"        # "AI" | "REAL" | "UNKNOWN"
    confidence: float = 0.0         # 0–100
    duration_s: float = 0.0
    sample_rate: int = 0
    channels: int = 1
    error: Optional[str] = None


def analyze(audio_bytes: bytes, filename: str = "") -> AudioReport:
    """
    Run full deepfake audio analysis on raw file bytes.
    Supports WAV, MP3, FLAC, OGG, M4A (whatever librosa can decode).
    """
    report = AudioReport()

    if not LIBROSA_OK:
        report.error = "librosa is not installed. Run: pip install librosa"
        report.verdict = "UNKNOWN"
        return report

    # ── Load audio ────────────────────────────────────────────────────────────
    try:
        y, sr = librosa.load(io.BytesIO(audio_bytes), sr=None, mono=True)
    except Exception as exc:
        report.error = f"Could not decode audio: {exc}"
        return report

    report.duration_s  = float(len(y) / sr)
    report.sample_rate = int(sr)

    if len(y) < sr * 0.5:
        report.error = "Audio too short (< 0.5s) for reliable analysis."
        return report

    scores: list[tuple[float, float]] = []   # (score, weight)

    # ── 1. Spectral Flatness ──────────────────────────────────────────────────
    try:
        flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
        # Low flatness = tonal (real speech has peaks). High = noise-like or AI-smoothed.
        ai_score = min(1.0, flatness / _FLATNESS_AI_THRESHOLD) if flatness > _FLATNESS_AI_THRESHOLD else 0.0
        # Invert: very LOW flatness in speech context can also be TTS-smooth
        tts_score = max(0.0, 1.0 - flatness / 0.05) if flatness < 0.05 else 0.0
        combined = max(ai_score, tts_score * 0.6)
        report.findings.append(SignalFinding(
            name="Spectral Flatness",
            value=round(flatness, 4),
            score=round(combined, 3),
            detail=f"Flatness={flatness:.4f} — {'suspiciously uniform spectrum' if combined > 0.5 else 'normal tonal variation'}",
        ))
        scores.append((combined, 1.5))
    except Exception as exc:
        logger.warning("Spectral flatness failed: %s", exc)

    # ── 2. MFCC Variance ──────────────────────────────────────────────────────
    try:
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_var = float(np.mean(np.var(mfccs, axis=1)))
        ai_score = max(0.0, 1.0 - mfcc_var / _MFCC_VAR_AI_THRESHOLD)
        report.findings.append(SignalFinding(
            name="MFCC Variance",
            value=round(mfcc_var, 2),
            score=round(ai_score, 3),
            detail=f"Variance={mfcc_var:.1f} — {'low vocal tract variation (TTS-like)' if ai_score > 0.5 else 'natural vocal variation'}",
        ))
        scores.append((ai_score, 2.0))
    except Exception as exc:
        logger.warning("MFCC variance failed: %s", exc)

    # ── 3. Zero Crossing Rate consistency ─────────────────────────────────────
    try:
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        zcr_std = float(np.std(zcr))
        # Real speech has highly variable ZCR. AI speech is too consistent.
        ai_score = max(0.0, 1.0 - zcr_std / 0.05)
        report.findings.append(SignalFinding(
            name="ZCR Consistency",
            value=round(zcr_std, 4),
            score=round(ai_score, 3),
            detail=f"ZCR std={zcr_std:.4f} — {'unnaturally consistent zero-crossings' if ai_score > 0.5 else 'natural ZCR variation'}",
        ))
        scores.append((ai_score, 1.0))
    except Exception as exc:
        logger.warning("ZCR analysis failed: %s", exc)

    # ── 4. Silence / Clean-gap ratio ──────────────────────────────────────────
    try:
        # Frames with energy below 1% of max RMS are "silence"
        rms = librosa.feature.rms(y=y)[0]
        silence_threshold = 0.01 * float(np.max(rms))
        silence_ratio = float(np.mean(rms < silence_threshold))
        ai_score = min(1.0, silence_ratio / _SILENCE_AI_THRESHOLD) if silence_ratio > _SILENCE_AI_THRESHOLD else 0.0
        report.findings.append(SignalFinding(
            name="Clean Silence Ratio",
            value=round(silence_ratio, 3),
            score=round(ai_score, 3),
            detail=f"{silence_ratio*100:.1f}% silence — {'suspiciously clean gaps (no breath/ambient noise)' if ai_score > 0.5 else 'normal silence distribution'}",
        ))
        scores.append((ai_score, 1.5))
    except Exception as exc:
        logger.warning("Silence analysis failed: %s", exc)

    # ── 5. Pitch Jitter (micro-variation) ─────────────────────────────────────
    try:
        f0, voiced_flag, _ = librosa.pyin(
            y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"),
            sr=sr, fill_na=None,
        )
        voiced_f0 = f0[voiced_flag & ~np.isnan(f0)] if f0 is not None else np.array([])
        if len(voiced_f0) > 10:
            jitter = float(np.std(np.diff(voiced_f0)) / (np.mean(voiced_f0) + 1e-9))
            ai_score = max(0.0, 1.0 - jitter / _PITCH_JITTER_THRESHOLD) if jitter < _PITCH_JITTER_THRESHOLD else 0.0
            report.findings.append(SignalFinding(
                name="Pitch Jitter",
                value=round(jitter, 5),
                score=round(ai_score, 3),
                detail=f"Jitter={jitter:.5f} — {'unnaturally stable pitch (TTS signature)' if ai_score > 0.5 else 'natural pitch micro-variation'}",
            ))
            scores.append((ai_score, 2.5))
        else:
            report.findings.append(SignalFinding(
                name="Pitch Jitter",
                value=0.0,
                score=0.0,
                detail="Insufficient voiced frames for pitch analysis.",
            ))
    except Exception as exc:
        logger.warning("Pitch jitter failed: %s", exc)

    # ── 6. High-Frequency Energy ratio ───────────────────────────────────────
    try:
        stft = np.abs(librosa.stft(y))
        freqs = librosa.fft_frequencies(sr=sr)
        hf_mask = freqs > 8000
        total_energy = float(np.sum(stft))
        hf_energy    = float(np.sum(stft[hf_mask, :]))
        hf_ratio     = hf_energy / (total_energy + 1e-9)
        # AI voices often have suspiciously low HF energy (codec cutoffs)
        ai_score = max(0.0, 1.0 - hf_ratio / _HF_RATIO_THRESHOLD) if hf_ratio < _HF_RATIO_THRESHOLD else 0.0
        report.findings.append(SignalFinding(
            name="High-Freq Energy",
            value=round(hf_ratio, 4),
            score=round(ai_score, 3),
            detail=f"HF ratio={hf_ratio:.4f} — {'low HF energy (codec cutoff signature)' if ai_score > 0.5 else 'normal HF energy distribution'}",
        ))
        scores.append((ai_score, 1.0))
    except Exception as exc:
        logger.warning("HF energy analysis failed: %s", exc)

    # ── Weighted ensemble ─────────────────────────────────────────────────────
    if scores:
        total_weight = sum(w for _, w in scores)
        weighted_score = sum(s * w for s, w in scores) / total_weight
        report.overall_score = round(weighted_score * 100, 1)

        if report.overall_score >= 65:
            report.verdict     = "AI"
            report.confidence  = report.overall_score
        elif report.overall_score <= 35:
            report.verdict     = "REAL"
            report.confidence  = round(100 - report.overall_score, 1)
        else:
            report.verdict     = "UNCERTAIN"
            report.confidence  = round(50 + abs(report.overall_score - 50), 1)
    else:
        report.verdict = "UNKNOWN"
        report.error   = "No signals could be computed."

    logger.info(
        "Audio analysis done: verdict=%s score=%.1f duration=%.1fs sr=%d",
        report.verdict, report.overall_score, report.duration_s, report.sample_rate,
    )
    return report
