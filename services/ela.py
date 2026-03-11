"""
services/ela.py
---------------
Error Level Analysis (ELA) forensic scanner.
Returns both the original and the amplified difference image.
"""
import io
import logging

import numpy as np
from PIL import Image, ImageChops, ImageEnhance

from config import ELA_QUALITY

logger = logging.getLogger(__name__)


def perform_ela(image_pil: Image.Image, quality: int = ELA_QUALITY) -> tuple[Image.Image, Image.Image, float]:
    """
    Perform Error Level Analysis.

    Returns:
        (original_rgb, ela_heatmap, mean_error_score)

    The mean_error_score (0-255) can be used as a rough anomaly signal:
        > 15  → potentially edited / AI-generated
        > 30  → highly suspicious
    """
    original = image_pil.convert("RGB")

    buffer = io.BytesIO()
    original.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    recompressed = Image.open(buffer).convert("RGB")

    diff = ImageChops.difference(original, recompressed)

    # Compute mean error as a scalar signal
    diff_array = np.array(diff, dtype=np.float32)
    mean_error = float(np.mean(diff_array))

    # Amplify for visualisation
    extrema = diff.getextrema()
    max_diff = max(ex[1] for ex in extrema) or 1
    scale = 255.0 / max_diff
    heatmap = ImageEnhance.Brightness(diff).enhance(scale)

    logger.debug("ELA mean_error=%.2f", mean_error)
    return original, heatmap, mean_error


def ela_verdict(mean_error: float) -> dict:
    """Convert mean ELA error into a human-readable verdict."""
    if mean_error > 30:
        return {"level": "HIGH", "color": "error",
                "message": f"High anomaly score ({mean_error:.1f}) — strong signs of editing or AI generation."}
    if mean_error > 15:
        return {"level": "MEDIUM", "color": "warning",
                "message": f"Moderate anomaly score ({mean_error:.1f}) — possible minor edits."}
    return {"level": "LOW", "color": "success",
            "message": f"Low anomaly score ({mean_error:.1f}) — image appears unmodified."}
