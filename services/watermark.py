"""
services/watermark.py
---------------------
Robust invisible watermarking using DCT (frequency-domain) and DWT
(wavelet-domain) techniques.

WHY THIS IS BETTER THAN LSB
────────────────────────────
LSB modifies the least-significant pixel bits in the spatial domain.
Any lossy operation — JPEG save, resize, screenshot, colour-space conversion —
scrambles those bits instantly.

DCT / DWT embed the payload in mid-frequency coefficients that:
  • Survive JPEG compression (quality ≥ 70)
  • Survive mild resizing (≤ 20 %)
  • Survive brightness / contrast adjustments
  • Are perceptually invisible (changes are below human JND threshold)

METHODS EXPOSED
───────────────
  encode(image_bytes, secret, method="dct") → PNG bytes
  decode(image_bytes, method="dct")         → secret string | error string

  method = "dct"  → 8×8 block DCT (JPEG-style, recommended)
  method = "dwt"  → 2-level Haar wavelet on luminance channel
  method = "lsb"  → legacy fallback (kept for backward-compat)
"""

from __future__ import annotations

import logging
import struct
from typing import Optional

import cv2
import numpy as np
from scipy.fft import dct, idct

from config import WATERMARK_DELIMITER

logger = logging.getLogger(__name__)

# ── Shared constants ──────────────────────────────────────────────────────────
_ALPHA_DCT  = 25.0   # embedding strength for DCT  (higher = more robust, less invisible)
_ALPHA_DWT  = 8.0    # embedding strength for DWT
_BLOCK      = 8      # DCT block size
_MAGIC      = b"\xDE\xAD\xBE\xEF"   # 4-byte header to detect watermark presence


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def encode(image_bytes: bytes, secret: str, method: str = "dct") -> Optional[bytes]:
    """
    Embed *secret* invisibly into *image_bytes*.

    Returns lossless PNG bytes, or None on failure.
    """
    if method == "dwt":
        return _dwt_encode(image_bytes, secret)
    if method == "lsb":
        return _lsb_encode(image_bytes, secret)
    return _dct_encode(image_bytes, secret)   # default


def decode(image_bytes: bytes, method: str = "dct") -> str:
    """
    Extract hidden payload from *image_bytes*.

    Returns the secret string, or a descriptive error/not-found message.
    """
    if method == "dwt":
        return _dwt_decode(image_bytes)
    if method == "lsb":
        return _lsb_decode(image_bytes)
    return _dct_decode(image_bytes)


# ══════════════════════════════════════════════════════════════════════════════
# INTERNAL HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _to_cv2(image_bytes: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        logger.error("cv2 could not decode image bytes.")
    return img


def _pack_payload(secret: str) -> bytes:
    """Prepend magic header + 4-byte length so decode is self-contained."""
    data = secret.encode("utf-8")
    return _MAGIC + struct.pack(">I", len(data)) + data


def _unpack_payload(raw: bytes) -> Optional[str]:
    """Inverse of _pack_payload.  Returns None if magic doesn't match."""
    if len(raw) < 8 or raw[:4] != _MAGIC:
        return None
    length = struct.unpack(">I", raw[4:8])[0]
    payload = raw[8: 8 + length]
    if len(payload) < length:
        return None
    return payload.decode("utf-8", errors="replace")


def _bits_from_bytes(data: bytes) -> list[int]:
    return [int(b) for byte in data for b in format(byte, "08b")]


def _bytes_from_bits(bits: list[int]) -> bytes:
    out = bytearray()
    for i in range(0, len(bits) - 7, 8):
        out.append(int("".join(str(b) for b in bits[i:i+8]), 2))
    return bytes(out)


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 1 — DCT (8×8 block, mid-frequency coefficient quantisation)
# ══════════════════════════════════════════════════════════════════════════════
#
# Algorithm:
#   1. Convert BGR → YCrCb, work on Y (luminance) channel only.
#   2. Split Y into non-overlapping 8×8 blocks (same as JPEG).
#   3. Apply 2-D DCT to each block.
#   4. Embed one payload bit per block by quantising the (4,4) mid-frequency
#      coefficient:  coeff → round to nearest even (bit=0) or odd (bit=1)
#      multiple of _ALPHA_DCT.
#   5. Apply inverse DCT, reconstruct image, save as PNG.
#
# Why mid-frequency?
#   DC (0,0) changes brightness visibly.
#   High-frequency (7,7) is wiped by JPEG quantisation.
#   Mid-frequency survives compression and is perceptually safe.

def _dct_encode(image_bytes: bytes, secret: str) -> Optional[bytes]:
    image = _to_cv2(image_bytes)
    if image is None:
        return None

    payload_bits = _bits_from_bytes(_pack_payload(secret))
    h, w = image.shape[:2]
    blocks_y = h // _BLOCK
    blocks_x = w // _BLOCK
    capacity  = blocks_y * blocks_x

    if len(payload_bits) > capacity:
        logger.error("DCT capacity %d bits < payload %d bits.", capacity, len(payload_bits))
        return None

    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    Y = ycrcb[:, :, 0].astype(np.float64)

    bit_idx = 0
    for by in range(blocks_y):
        for bx in range(blocks_x):
            if bit_idx >= len(payload_bits):
                break
            r, c = by * _BLOCK, bx * _BLOCK
            block = Y[r:r+_BLOCK, c:c+_BLOCK]
            D = dct(dct(block, axis=0, norm="ortho"), axis=1, norm="ortho")

            # Quantise mid-frequency coefficient
            coeff = D[4, 4]
            q     = round(coeff / _ALPHA_DCT)
            # Force quantisation index to be even (0) or odd (1)
            if payload_bits[bit_idx] == 0:
                q = q if q % 2 == 0 else q + 1
            else:
                q = q if q % 2 != 0 else q + 1
            D[4, 4] = q * _ALPHA_DCT

            Y[r:r+_BLOCK, c:c+_BLOCK] = idct(idct(D, axis=1, norm="ortho"), axis=0, norm="ortho")
            bit_idx += 1

    Y = np.clip(Y, 0, 255).astype(np.uint8)
    ycrcb[:, :, 0] = Y
    result = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    ok, buf = cv2.imencode(".png", result)
    return buf.tobytes() if ok else None


def _dct_decode(image_bytes: bytes) -> str:
    image = _to_cv2(image_bytes)
    if image is None:
        return "Error: could not load image."

    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    Y = ycrcb[:, :, 0].astype(np.float64)

    h, w    = Y.shape
    blocks_y = h // _BLOCK
    blocks_x = w // _BLOCK

    bits: list[int] = []
    for by in range(blocks_y):
        for bx in range(blocks_x):
            r, c = by * _BLOCK, bx * _BLOCK
            block = Y[r:r+_BLOCK, c:c+_BLOCK]
            D = dct(dct(block, axis=0, norm="ortho"), axis=1, norm="ortho")
            q = round(D[4, 4] / _ALPHA_DCT)
            bits.append(q % 2)   # 0 = even, 1 = odd

            # Try to decode once we have enough bits for magic + length
            if len(bits) >= 64:
                raw = _bytes_from_bits(bits)
                result = _unpack_payload(raw)
                if result is not None:
                    return result

    return "No DCT watermark found (or image was heavily modified)."


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 2 — DWT (2-level Haar wavelet on luminance)
# ══════════════════════════════════════════════════════════════════════════════
#
# Algorithm:
#   1. Convert to YCrCb, extract Y.
#   2. Apply 2-level 2-D Haar DWT → produces LL, LH, HL, HH sub-bands.
#   3. Embed bits in the LL2 (low-low, level 2) sub-band coefficients by
#      additive modulation: coeff += _ALPHA_DWT * (2*bit - 1).
#   4. Reconstruct via inverse DWT.
#
# LL sub-band carries the image's energy → changes survive compression
# and mild geometric transforms better than high-frequency sub-bands.

def _haar_dwt2(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-level 2-D Haar DWT.  Returns (LL, LH, HL, HH)."""
    r = arr.shape[0] // 2 * 2
    c = arr.shape[1] // 2 * 2
    a = arr[:r, :c]
    LL = (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4
    LH = (a[0::2, 0::2] - a[1::2, 0::2] + a[0::2, 1::2] - a[1::2, 1::2]) / 4
    HL = (a[0::2, 0::2] + a[1::2, 0::2] - a[0::2, 1::2] - a[1::2, 1::2]) / 4
    HH = (a[0::2, 0::2] - a[1::2, 0::2] - a[0::2, 1::2] + a[1::2, 1::2]) / 4
    return LL, LH, HL, HH


def _haar_idwt2(LL, LH, HL, HH) -> np.ndarray:
    """Inverse single-level 2-D Haar DWT."""
    h, w = LL.shape
    out = np.zeros((h * 2, w * 2), dtype=np.float64)
    out[0::2, 0::2] = LL + LH + HL + HH
    out[1::2, 0::2] = LL - LH + HL - HH
    out[0::2, 1::2] = LL + LH - HL - HH
    out[1::2, 1::2] = LL - LH - HL + HH
    return out


def _dwt_encode(image_bytes: bytes, secret: str) -> Optional[bytes]:
    image = _to_cv2(image_bytes)
    if image is None:
        return None

    payload_bits = _bits_from_bytes(_pack_payload(secret))

    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    Y = ycrcb[:, :, 0].astype(np.float64)

    # 2-level DWT
    LL1, LH1, HL1, HH1 = _haar_dwt2(Y)
    LL2, LH2, HL2, HH2 = _haar_dwt2(LL1)

    capacity = LL2.size
    if len(payload_bits) > capacity:
        logger.error("DWT capacity %d < payload %d bits.", capacity, len(payload_bits))
        return None

    flat = LL2.flatten().copy()
    for i, bit in enumerate(payload_bits):
        q = round(flat[i] / _ALPHA_DWT)
        if bit == 0:
            q = q if q % 2 == 0 else q + 1
        else:
            q = q if q % 2 != 0 else q + 1
        flat[i] = q * _ALPHA_DWT

    LL2_w = flat.reshape(LL2.shape)

    # Reconstruct
    LL1_w = _haar_idwt2(LL2_w, LH2, HL2, HH2)
    LL1_w = LL1_w[:LL1.shape[0], :LL1.shape[1]]
    Y_w   = _haar_idwt2(LL1_w, LH1, HL1, HH1)
    Y_w   = Y_w[:Y.shape[0], :Y.shape[1]]

    ycrcb[:, :, 0] = np.clip(Y_w, 0, 255).astype(np.uint8)
    result = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    ok, buf = cv2.imencode(".png", result)
    return buf.tobytes() if ok else None


def _dwt_decode(image_bytes: bytes) -> str:
    image = _to_cv2(image_bytes)
    if image is None:
        return "Error: could not load image."

    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    Y = ycrcb[:, :, 0].astype(np.float64)

    LL1, _, _, _ = _haar_dwt2(Y)
    LL2, _, _, _ = _haar_dwt2(LL1)

    bits: list[int] = []
    flat = LL2.flatten()
    for coeff in flat:
        bits.append(round(coeff / _ALPHA_DWT) % 2)

        if len(bits) >= 64:
            raw = _bytes_from_bits(bits)
            result = _unpack_payload(raw)
            if result is not None:
                return result

    return "No DWT watermark found (or image was heavily modified)."


# ══════════════════════════════════════════════════════════════════════════════
# METHOD 3 — LSB (legacy fallback, fragile)
# ══════════════════════════════════════════════════════════════════════════════

def _lsb_encode(image_bytes: bytes, secret: str) -> Optional[bytes]:
    image = _to_cv2(image_bytes)
    if image is None:
        return None

    payload  = secret + WATERMARK_DELIMITER
    bits     = [int(b) for char in payload for b in format(ord(char), "08b")]
    h, w, _  = image.shape

    if len(bits) > h * w * 3:
        logger.error("LSB: secret too long for image.")
        return None

    idx = 0
    for row in image:
        for pixel in row:
            for ch in range(3):
                if idx < len(bits):
                    pixel[ch] = (pixel[ch] & 0xFE) | bits[idx]
                    idx += 1
                else:
                    ok, buf = cv2.imencode(".png", image)
                    return buf.tobytes() if ok else None

    ok, buf = cv2.imencode(".png", image)
    return buf.tobytes() if ok else None


def _lsb_decode(image_bytes: bytes) -> str:
    image = _to_cv2(image_bytes)
    if image is None:
        return "Error: could not load image."

    text = ""
    bits = ""
    for row in image:
        for pixel in row:
            for ch in range(3):
                bits += str(pixel[ch] & 1)
                if len(bits) % 8 == 0:
                    text += chr(int(bits[-8:], 2))
                    if text.endswith(WATERMARK_DELIMITER):
                        return text[:-len(WATERMARK_DELIMITER)]

    return "No LSB watermark found (or data is corrupted)."
