"""
services/ai_detector.py
-----------------------
Deep-learning inference with in-process caching.
Swap `_cache` for a Redis client to scale horizontally.
"""
import hashlib
import logging
import time
from functools import lru_cache

from PIL import Image
from transformers import pipeline

from config import MODELS

logger = logging.getLogger(__name__)

# ── Simple in-memory cache: {hash_key: (result, timestamp)} ─────────────────
_cache: dict = {}


@lru_cache(maxsize=4)
def _load_model(model_id: str):
    """Load and cache a HuggingFace pipeline. LRU keeps up to 4 models live."""
    logger.info("Loading model: %s", model_id)
    return pipeline("image-classification", model=model_id)


def _image_hash(image_pil: Image.Image, scan_type: str) -> str:
    """Deterministic cache key from pixel data + scan mode."""
    raw = image_pil.convert("RGB").tobytes()
    return hashlib.sha256(raw + scan_type.encode()).hexdigest()


def predict(image_pil: Image.Image, scan_type: str, cache_ttl: int = 3600) -> dict:
    """
    Run AI-vs-real classification.

    Returns:
        {
            "label": str,          # e.g. "AI" or "REAL"
            "confidence": float,   # 0-100
            "is_ai": bool,
            "raw": list            # full model output
        }
    """
    key = _image_hash(image_pil, scan_type)

    # Cache hit
    if key in _cache:
        result, ts = _cache[key]
        if time.time() - ts < cache_ttl:
            logger.debug("Cache hit for key %s", key[:8])
            return result

    model_id = MODELS.get(scan_type, list(MODELS.values())[0])
    detector = _load_model(model_id)

    if image_pil.mode != "RGB":
        image_pil = image_pil.convert("RGB")

    t0 = time.time()
    raw = detector(image_pil)
    elapsed = time.time() - t0
    logger.info("Inference done in %.2fs | model=%s", elapsed, model_id)

    top = raw[0]
    label = str(top["label"]).upper()
    confidence = round(top["score"] * 100, 2)
    ai_keywords = {"AI", "FAKE", "ARTIFICIAL", "GENERATED"}
    is_ai = any(kw in label for kw in ai_keywords)

    result = {
        "label": label,
        "confidence": confidence,
        "is_ai": is_ai,
        "raw": raw,
        "inference_time_s": round(elapsed, 3),
    }

    _cache[key] = (result, time.time())
    return result
