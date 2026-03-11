"""
utils.py
--------
Shared helpers: file validation, logging setup, image loading.
"""
import hashlib
import logging
import logging.config

from PIL import Image
import io
import streamlit as st

from config import ALLOWED_EXTENSIONS, LOG_LEVEL, MAX_FILE_SIZE_MB


def setup_logging():
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )


def validate_upload(uploaded_file) -> tuple[bool, str]:
    """
    Returns (is_valid, error_message).
    """
    if uploaded_file is None:
        return False, "No file provided."

    ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported file type '.{ext}'. Allowed: {ALLOWED_EXTENSIONS}"

    size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        return False, f"File too large ({size_mb:.1f} MB). Max allowed: {MAX_FILE_SIZE_MB} MB."

    return True, ""


def load_image(uploaded_file) -> Image.Image:
    return Image.open(io.BytesIO(uploaded_file.getvalue()))


def file_hash(uploaded_file) -> str:
    return hashlib.sha256(uploaded_file.getvalue()).hexdigest()[:12]
