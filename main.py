"""
main.py
-------
AI Transparency & Detection Suite
Tabs: Image · Audio · Video · Watermark Inject · Watermark Read
Run: streamlit run main.py
"""
import logging

import streamlit as st

import utils
from config import (
    MODELS,
    ALLOWED_AUDIO_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    MAX_AUDIO_SIZE_MB,
    MAX_VIDEO_SIZE_MB,
)
from services import ai_detector, ela, metadata, watermark, audio_detector, video_detector

utils.setup_logging()
logger = logging.getLogger(__name__)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Forensic Suite",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.verdict-ai    { color:#ff6b6b; font-size:1.3rem; font-weight:700; }
.verdict-real  { color:#6bcb77; font-size:1.3rem; font-weight:700; }
.verdict-unk   { color:#ffd166; font-size:1.3rem; font-weight:700; }
.section-title { font-size:1.05rem; font-weight:600; margin-top:1rem; }
.signal-row    { background:#1e1e2e; border-radius:8px; padding:10px 14px; margin-bottom:6px; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🛡️ AI Forensic Suite")
st.caption("Image · Audio · Video deepfake detection  ·  DCT/DWT Watermarking  ·  Metadata / C2PA")
st.divider()


# ── Shared UI helpers ─────────────────────────────────────────────────────────
def _conf_bar(score: float, is_ai: bool):
    color = "#ff6b6b" if is_ai else "#6bcb77"
    st.markdown(
        f"""<div style="background:#2a2a3e;border-radius:6px;height:10px;margin:6px 0 12px 0;">
              <div style="width:{score}%;background:{color};height:10px;border-radius:6px;"></div>
            </div>""",
        unsafe_allow_html=True,
    )


def _render_findings(findings):
    for f in findings:
        bar_pct = int(f.score * 100)
        color   = "#ff6b6b" if f.score > 0.5 else ("#ffd166" if f.score > 0.25 else "#6bcb77")
        st.markdown(
            f"""<div class="signal-row">
                  <b>{f.name}</b> &nbsp;·&nbsp; <code>{f.value}</code>
                  <div style="background:#2a2a3e;border-radius:4px;height:6px;margin:4px 0;">
                    <div style="width:{bar_pct}%;background:{color};height:6px;border-radius:4px;"></div>
                  </div>
                  <small style="color:#aaa;">{f.detail}</small>
                </div>""",
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab_img, tab_audio, tab_video, tab_inject, tab_read = st.tabs([
    "🖼️ Image",
    "🎙️ Audio",
    "🎬 Video",
    "✍️ Watermark Inject",
    "🕵️ Watermark Read",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — IMAGE
# ══════════════════════════════════════════════════════════════════════════════
with tab_img:
    st.subheader("Image Deepfake Detection")

    with st.expander("⚙️ Model Settings", expanded=True):
        scan_mode = st.radio(
            "Detection Model", list(MODELS.keys()), horizontal=True,
            help="Fast = lighter CNN. Deep = heavier ViT, better for DALL-E / Midjourney.",
        )

    upload = st.file_uploader("Upload image", type=list(utils.ALLOWED_EXTENSIONS), key="img_upload")

    if upload:
        valid, err = utils.validate_upload(upload)
        if not valid:
            st.error(err)
        else:
            image_pil = utils.load_image(upload)
            col_img, col_ela_col = st.columns(2, gap="large")

            with col_img:
                st.markdown("**Original**")
                st.image(image_pil, use_container_width=True)

            with col_ela_col:
                st.markdown("**🔬 ELA Heatmap**")
                with st.spinner("Running ELA…"):
                    _, heatmap, mean_err = ela.perform_ela(image_pil)
                    ela_v = ela.ela_verdict(mean_err)
                st.image(heatmap, use_container_width=True)
                getattr(st, ela_v["color"])(f"ELA · {ela_v['level']} — {ela_v['message']}")

            st.divider()
            st.markdown('<p class="section-title">🧠 AI Classification</p>', unsafe_allow_html=True)

            with st.spinner(f"Running {scan_mode}…"):
                try:
                    pred    = ai_detector.predict(image_pil, scan_mode)
                    conf    = pred["confidence"]
                    is_ai   = pred["is_ai"]
                    css_cls = "verdict-ai" if is_ai else "verdict-real"
                    verdict = f"🚨 {conf}% — AI GENERATED" if is_ai else f"✅ {conf}% — REAL / HUMAN"
                    st.markdown(
                        f'<p class="{css_cls}">{verdict} <small>(label: {pred["label"]})</small></p>',
                        unsafe_allow_html=True,
                    )
                    _conf_bar(conf, is_ai)
                    st.caption(f"Inference: {pred['inference_time_s']}s · model: {MODELS[scan_mode]}")
                    with st.expander("Raw model output"):
                        st.json(pred["raw"])
                except Exception as exc:
                    st.warning(f"⚠️ Model unavailable: {exc}")

            st.divider()
            st.markdown('<p class="section-title">📋 Metadata & C2PA</p>', unsafe_allow_html=True)
            meta = metadata.scan(image_pil)
            risk_map = {
                "HIGH":     ("error",   "🚨 HIGH — AI markers in metadata"),
                "VERIFIED": ("success", "✅ VERIFIED — C2PA credentials present"),
                "UNKNOWN":  ("info",    "ℹ️ UNKNOWN — no markers found (may be stripped)"),
            }
            fn_name, msg = risk_map.get(meta.risk_level, ("info", ""))
            getattr(st, fn_name)(msg)
            for finding in meta.findings:
                icon = {"flag": "🚩", "secure": "✅", "info": "ℹ️", "clean": "🟢"}.get(finding.severity, "•")
                fn   = st.warning if finding.severity == "flag" else (
                    st.success if finding.severity == "secure" else st.info
                )
                fn(f"{icon} **{finding.tag}**: {finding.value}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — AUDIO
# ══════════════════════════════════════════════════════════════════════════════
with tab_audio:
    st.subheader("Audio Deepfake / TTS Detection")
    st.info(
        "Analyses spectral flatness, pitch jitter, MFCC variance, silence patterns, "
        "and high-frequency energy — signals that distinguish real human speech from "
        "AI-generated or voice-cloned audio.\n\n"
        "**Requires:** `pip install librosa`"
    )

    audio_upload = st.file_uploader(
        "Upload audio",
        type=list(ALLOWED_AUDIO_EXTENSIONS),
        key="audio_upload",
    )

    if audio_upload:
        size_mb = len(audio_upload.getvalue()) / 1024 / 1024
        if size_mb > MAX_AUDIO_SIZE_MB:
            st.error(f"File too large ({size_mb:.1f} MB). Max: {MAX_AUDIO_SIZE_MB} MB.")
        else:
            st.audio(audio_upload.getvalue())
            st.caption(f"{audio_upload.name}  ·  {size_mb:.2f} MB")

            if st.button("🔍 Analyse Audio", type="primary", key="audio_btn"):
                with st.spinner("Running signal analysis… (10–30s for large files)"):
                    report = audio_detector.analyze(audio_upload.getvalue(), audio_upload.name)

                if report.error:
                    st.error(f"⚠️ {report.error}")
                else:
                    is_ai  = report.verdict == "AI"
                    is_unk = report.verdict == "UNCERTAIN"
                    css    = "verdict-ai" if is_ai else ("verdict-unk" if is_unk else "verdict-real")
                    icon   = "🚨" if is_ai else ("⚠️" if is_unk else "✅")
                    st.markdown(
                        f'<p class="{css}">{icon} {report.verdict} &nbsp;·&nbsp; Score: {report.overall_score:.1f}/100</p>',
                        unsafe_allow_html=True,
                    )
                    _conf_bar(report.overall_score, is_ai)

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Duration",    f"{report.duration_s:.1f}s")
                    c2.metric("Sample Rate", f"{report.sample_rate:,} Hz")
                    c3.metric("AI Score",    f"{report.overall_score:.1f} / 100")

                    st.divider()
                    st.markdown('<p class="section-title">📊 Signal Breakdown</p>', unsafe_allow_html=True)
                    _render_findings(report.findings)

                    with st.expander("Signal reference guide"):
                        st.markdown("""
| Signal | What it catches |
|---|---|
| Spectral Flatness | AI voices have unnaturally uniform frequency spread |
| MFCC Variance | TTS lacks micro-variation in vocal tract shape |
| ZCR Consistency | Real speech has highly irregular zero-crossing rates |
| Clean Silence | AI audio has perfect silence — no breath or ambient noise |
| Pitch Jitter | Real voices have natural micro-tremor; TTS pitch is too stable |
| High-Freq Energy | AI codecs cut or artificially reshape audio above 8 kHz |
""")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — VIDEO
# ══════════════════════════════════════════════════════════════════════════════
with tab_video:
    st.subheader("Video Deepfake Detection")
    st.info(
        "Samples frames evenly across the video, detects faces, then analyses "
        "temporal flicker, colour drift, ELA compositing seams, and sharpness consistency.\n\n"
        "**Works best on:** videos with a clear, frontal face. "
        "**Requires:** OpenCV with ffmpeg support."
    )

    video_upload = st.file_uploader(
        "Upload video",
        type=list(ALLOWED_VIDEO_EXTENSIONS),
        key="video_upload",
    )

    if video_upload:
        size_mb = len(video_upload.getvalue()) / 1024 / 1024
        if size_mb > MAX_VIDEO_SIZE_MB:
            st.error(f"File too large ({size_mb:.1f} MB). Max: {MAX_VIDEO_SIZE_MB} MB.")
        else:
            st.video(video_upload.getvalue())
            st.caption(f"{video_upload.name}  ·  {size_mb:.1f} MB")

            if st.button("🔍 Analyse Video", type="primary", key="video_btn"):
                with st.spinner("Sampling frames & running forensic analysis… (30–90s)"):
                    report = video_detector.analyze(video_upload.getvalue(), video_upload.name)

                if report.error:
                    st.error(f"⚠️ {report.error}")
                else:
                    is_ai  = "AI" in report.verdict
                    is_unk = "UNCERTAIN" in report.verdict
                    css    = "verdict-ai" if is_ai else ("verdict-unk" if is_unk else "verdict-real")
                    icon   = "🚨" if is_ai else ("⚠️" if is_unk else "✅")
                    st.markdown(
                        f'<p class="{css}">{icon} {report.verdict} &nbsp;·&nbsp; Score: {report.overall_score:.1f}/100</p>',
                        unsafe_allow_html=True,
                    )
                    _conf_bar(report.overall_score, is_ai)

                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Duration",         f"{report.duration_s:.1f}s")
                    c2.metric("FPS",              f"{report.fps}")
                    c3.metric("Frames Analysed",  report.frames_analyzed)
                    c4.metric("Faces Detected",   report.faces_detected)

                    res_w, res_h = report.resolution
                    st.caption(f"Resolution: {res_w}×{res_h}")

                    if report.faces_detected < 3:
                        st.warning(
                            "⚠️ Few faces detected — results may be less accurate. "
                            "Deepfake detection is most reliable on clear frontal-face footage."
                        )

                    st.divider()
                    st.markdown('<p class="section-title">📊 Signal Breakdown</p>', unsafe_allow_html=True)
                    _render_findings(report.findings)

                    with st.expander("Signal reference guide"):
                        st.markdown("""
| Signal | What it catches |
|---|---|
| Temporal Flicker | Deepfake face regions flicker unnaturally between frames |
| Face Position Jitter | AI face-swaps are often too spatially stable or erratic |
| Face ELA Score | Compositing seams appear as high recompression error at face boundaries |
| Colour Drift | Face-swapped regions show subtle hue mismatch vs surrounding skin/background |
| Sharpness Consistency | AI frames have unnaturally uniform sharpness across the video |
""")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — WATERMARK INJECT
# ══════════════════════════════════════════════════════════════════════════════
with tab_inject:
    st.subheader("Inject Invisible Watermark")
    st.info(
        "Embeds a provenance tag using frequency-domain encoding (DCT or DWT). "
        "Output is lossless PNG. DCT survives JPEG re-saves; DWT survives mild resizing."
    )

    wm_method = st.radio(
        "Method", ["dct", "dwt", "lsb"], horizontal=True,
        help="DCT = survives JPEG. DWT = survives mild resize. LSB = fragile/fast.",
    )
    wm_upload   = st.file_uploader("Upload image", type=list(utils.ALLOWED_EXTENSIONS), key="wm_upload")
    secret_text = st.text_input(
        "Provenance tag",
        placeholder="e.g.  GENERATED_BY=MyModel | AUTHOR=Alice | DATE=2025-07-01",
    )

    if wm_upload and secret_text:
        valid, err = utils.validate_upload(wm_upload)
        if not valid:
            st.error(err)
        else:
            col_p, col_i = st.columns(2)
            with col_p:
                st.image(utils.load_image(wm_upload), caption="Original", use_container_width=True)
            with col_i:
                st.markdown(f"**Tag:** `{secret_text}`")
                st.markdown(f"**Length:** {len(secret_text)} chars / {len(secret_text)*8} bits")
                st.markdown(f"**Method:** `{wm_method.upper()}`")

            if st.button("🔏 Inject Watermark", type="primary"):
                with st.spinner("Embedding…"):
                    result = watermark.encode(wm_upload.getvalue(), secret_text, method=wm_method)
                if result:
                    st.success("Watermark embedded!")
                    st.download_button(
                        "⬇️ Download Watermarked PNG",
                        data=result,
                        file_name="watermarked_secure.png",
                        mime="image/png",
                    )
                else:
                    st.error("Embedding failed — image may be too small for the payload length.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — WATERMARK READ
# ══════════════════════════════════════════════════════════════════════════════
with tab_read:
    st.subheader("Extract Watermark / Provenance Tag")
    st.info("Upload a PNG watermarked with this tool. Select the same method used during injection.")

    read_method = st.radio(
        "Method", ["dct", "dwt", "lsb"], horizontal=True,
        help="Must match the method used during injection.",
    )
    read_upload = st.file_uploader("Upload PNG", type=["png"], key="read_upload")

    if read_upload:
        valid, err = utils.validate_upload(read_upload)
        if not valid:
            st.error(err)
        else:
            st.image(utils.load_image(read_upload), width=380)
            if st.button("🔎 Extract Tag", type="primary"):
                with st.spinner("Scanning…"):
                    extracted = watermark.decode(read_upload.getvalue(), method=read_method)
                if "No" in extracted or "Error" in extracted:
                    st.warning(f"⚠️ {extracted}")
                else:
                    st.success("Hidden tag found!")
                    st.code(extracted, language="text")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("AI Forensic Suite · image · audio · video · watermark · metadata")
