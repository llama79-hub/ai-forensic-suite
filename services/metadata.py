"""
services/metadata.py
--------------------
EXIF, C2PA, and software-tag scanner.
"""
import logging
from dataclasses import dataclass, field
from typing import List

from PIL import Image
from PIL.ExifTags import TAGS

logger = logging.getLogger(__name__)

AI_KEYWORDS = {"ai", "generative", "dall-e", "midjourney", "google", "synthid",
               "stable diffusion", "firefly", "imagen", "sora"}


@dataclass
class MetadataFinding:
    severity: str          # "flag" | "secure" | "info" | "clean"
    tag: str
    value: str


@dataclass
class MetadataReport:
    findings: List[MetadataFinding] = field(default_factory=list)
    has_c2pa: bool = False
    software: str = ""
    ai_flags: int = 0

    @property
    def risk_level(self) -> str:
        if self.ai_flags > 0:
            return "HIGH"
        if self.has_c2pa:
            return "VERIFIED"
        return "UNKNOWN"


def scan(image_pil: Image.Image) -> MetadataReport:
    """
    Scan image for AI provenance markers, C2PA credentials, and EXIF tags.
    """
    report = MetadataReport()

    # ── EXIF ──────────────────────────────────────────────────────────────────
    try:
        exif = image_pil.getexif()
        if exif:
            for tag_id, value in exif.items():
                tag_name = TAGS.get(tag_id, str(tag_id))
                value_str = str(value).lower()
                if any(kw in value_str for kw in AI_KEYWORDS):
                    report.findings.append(MetadataFinding(
                        severity="flag",
                        tag=f"EXIF:{tag_name}",
                        value=str(value),
                    ))
                    report.ai_flags += 1
    except Exception as exc:
        logger.warning("EXIF parse error: %s", exc)

    # ── Info dict (C2PA, software) ────────────────────────────────────────────
    info = image_pil.info or {}

    if "c2pa" in info or "application/x-c2pa-manifest-store" in str(info):
        report.has_c2pa = True
        report.findings.append(MetadataFinding(
            severity="secure",
            tag="C2PA",
            value="Content Credentials manifest present (cryptographically signed).",
        ))

    if "software" in info:
        sw = str(info["software"])
        report.software = sw
        sw_lower = sw.lower()
        severity = "flag" if any(kw in sw_lower for kw in AI_KEYWORDS) else "info"
        if severity == "flag":
            report.ai_flags += 1
        report.findings.append(MetadataFinding(severity=severity, tag="Software", value=sw))

    if not report.findings:
        report.findings.append(MetadataFinding(
            severity="clean",
            tag="Metadata",
            value="No AI markers found (metadata may have been stripped).",
        ))

    return report
