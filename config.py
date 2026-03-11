import os

# ── Model settings ──────────────────────────────────────────────────────────
MODELS = {
    "Fast Scan (Basic CNN)": "umm-maybe/AI-image-detector",
    "Deep Scan (Advanced ViT)": "dima806/ai_vs_real_image_detection",
}

# ── Inference cache (in-memory; swap redis.Redis() for production) ───────────
CACHE_TTL_SECONDS = 3600

# ── File limits ──────────────────────────────────────────────────────────────
MAX_FILE_SIZE_MB = 15
ALLOWED_EXTENSIONS        = {"jpg", "jpeg", "png", "webp"}
ALLOWED_AUDIO_EXTENSIONS  = {"wav", "mp3", "flac", "ogg", "m4a"}
ALLOWED_VIDEO_EXTENSIONS  = {"mp4", "mov", "avi", "mkv", "webm"}
MAX_AUDIO_SIZE_MB = 50
MAX_VIDEO_SIZE_MB = 200

# ── ELA defaults ─────────────────────────────────────────────────────────────
ELA_QUALITY = 90

# ── Watermark ────────────────────────────────────────────────────────────────
WATERMARK_DELIMITER = "#####"

# ── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
