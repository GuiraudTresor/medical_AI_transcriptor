"""
Streamlit UI for the medical dictation pipeline.

Run with:
    streamlit run frontend/app.py
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Ensure the project root is on the path 
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from dotenv import load_dotenv

from backend.constants import DEFAULT_GEMINI_MODEL
from backend.extractor import ClinicalExtractor
from backend.models import ClinicalSummary, PipelineResult, TranscriptionResult
from backend.transcriber import Transcriber

load_dotenv()

WHISPER_OPTIONS = ["tiny", "base", "small", "medium", "large-v2", "large-v3"]
BACKEND_OPTIONS = ["gemini"]

SECTION_COLOURS = {
    "Anamnese":    "#3B82F6",
    "Befunde":     "#0D9488",
    "Diagnose":    "#EF4444",
    "Procedere":   "#22C55E",
    "Medikamente": "#A855F7",
    "Notizen":     "#F59E0B",
}


def _option_index(options: list[str], value: str, fallback: str) -> int:
    chosen = value if value in options else fallback
    return options.index(chosen)


@st.cache_resource(show_spinner="Loading Whisper model...")
def _get_transcriber(model_size: str) -> Transcriber:
    """Load and cache the Whisper model — runs once per model size per session."""
    return Transcriber(model_size=model_size)  


def _inject_css() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; }

        .hero {
            background: linear-gradient(135deg, #1e3a5f 0%, #0f4c81 50%, #1a6b3c 100%);
            border-radius: 16px;
            padding: 2.5rem 2rem;
            margin-bottom: 1.75rem;
            text-align: center;
        }
        .hero h1 { color: #fff; font-size: 2.2rem; font-weight: 700; margin: 0 0 0.5rem 0; letter-spacing: -0.5px; }
        .hero p  { color: #94a3b8; font-size: 1rem; margin: 0; }

        .clinical-card {
            background: #1e293b;
            border-radius: 12px;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1rem;
            border-left: 4px solid var(--accent);
        }
        .clinical-card h4 {
            color: var(--accent);
            margin: 0 0 0.65rem 0;
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 1.2px;
        }
        .clinical-card ul { margin: 0; padding-left: 1.2rem; }
        .clinical-card li { color: #e2e8f0; font-size: 0.93rem; margin-bottom: 0.3rem; line-height: 1.5; }
        .clinical-card p  { color: #e2e8f0; font-size: 0.93rem; margin: 0; }

        .step-badge {
            display: inline-block;
            background: #334155;
            color: #94a3b8;
            border-radius: 20px;
            padding: 0.2rem 0.8rem;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.8px;
            margin-bottom: 0.6rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_clinical_card(title: str, items: list[str] | str | None) -> None:
    if not items:
        return
    colour = SECTION_COLOURS.get(title, "#64748b")
    if isinstance(items, str):
        content = f"<p>{items}</p>"
    else:
        lis = "".join(f"<li>{item}</li>" for item in items)
        content = f"<ul>{lis}</ul>"
    st.markdown(
        f'<div class="clinical-card" style="--accent:{colour}"><h4>{title}</h4>{content}</div>',
        unsafe_allow_html=True,
    )


def _render_summary(summary: ClinicalSummary) -> None:
    left, right = st.columns(2, gap="large")
    with left:
        _render_clinical_card("Anamnese", summary.anamnese)
        _render_clinical_card("Befunde", summary.befunde)
        _render_clinical_card("Medikamente", summary.medikamente)
    with right:
        _render_clinical_card("Diagnose", summary.diagnose)
        _render_clinical_card("Procedere", summary.procedere)
        _render_clinical_card("Notizen", summary.notizen)


def _build_json(
    transcription: TranscriptionResult,
    summary: ClinicalSummary,
    raw_json: str,
) -> str:
    result = PipelineResult(
        transcription=transcription,
        clinical_summary=summary,
        raw_llm_response=raw_json,
    )
    return json.dumps(result.model_dump(exclude={"raw_llm_response"}), ensure_ascii=False, indent=2)


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Medical Dictation AI", page_icon="🩺", layout="wide")
_inject_css()

# ── Session state ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state["history"] = []

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.divider()

    default_whisper = os.getenv("WHISPER_MODEL", "small")
    whisper_model = st.selectbox(
        "Whisper Model",
        options=WHISPER_OPTIONS,
        index=_option_index(WHISPER_OPTIONS, default_whisper, "small"),
        help="Larger = more accurate, slower. Recommended: start with small for medical dictations.",
    )
    os.environ["WHISPER_MODEL"] = whisper_model

    gemini_model = st.text_input(
        "Gemini Model",
        value=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
    )
    os.environ["GEMINI_MODEL"] = gemini_model
    if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
        st.warning("GEMINI_API_KEY not set. Add it to your .env file.", icon="⚠️")

    st.divider()
    st.caption("🔒 Audio transcription runs locally. Only transcript text is sent to the LLM.")

    if st.session_state.history:
        st.divider()
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.history = []
            st.rerun()

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
        <h1>🩺 Medical Dictation AI</h1>
        <p>Upload a German medical dictation · Transcribe locally with Whisper · Extract a structured clinical summary</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_new, tab_history = st.tabs(["New Analysis", f"History ({len(st.session_state.history)})"])

# ── New Analysis tab ──────────────────────────────────────────────────────────
with tab_new:
    uploaded_file = st.file_uploader(
        "Drop an audio file here",
        type=["wav", "mp3", "m4a", "ogg", "flac"],
        label_visibility="collapsed",
    )

    col_info, col_btn = st.columns([4, 1])
    with col_info:
        if uploaded_file:
            st.caption(f"📎 **{uploaded_file.name}** · {uploaded_file.size / 1024:.1f} KB")
        else:
            st.caption("Supported formats: WAV · MP3 · M4A · OGG · FLAC")
    with col_btn:
        run_btn = st.button(
            "Analyse",
            type="primary",
            disabled=uploaded_file is None,
            use_container_width=True,
        )

    if run_btn and uploaded_file is not None:
        suffix = Path(uploaded_file.name).suffix.lower()
        audio_bytes = uploaded_file.read()
        filename = uploaded_file.name

        col_t, col_e = st.columns(2, gap="large")

        with col_t:
            st.markdown('<span class="step-badge">STEP 1 · TRANSCRIPTION</span>', unsafe_allow_html=True)
            with st.spinner(f"Transcribing with Whisper-{whisper_model}..."):
                try:
                    transcriber = _get_transcriber(whisper_model)
                    transcription = transcriber.transcribe_bytes(audio_bytes, suffix=suffix)
                    st.success(f"Complete · Language detected: **{transcription.language}**")
                    st.text_area("Transcript", value=transcription.text, height=260, disabled=True)
                except Exception as exc:
                    st.error(f"Transcription error: {exc}")
                    st.stop()

        with col_e:
            st.markdown('<span class="step-badge">STEP 2 · CLINICAL EXTRACTION</span>', unsafe_allow_html=True)
            with st.spinner("Structuring via Gemini..."):
                try:
                    extractor = ClinicalExtractor()
                    summary, raw_json = extractor.extract(transcription.text)
                    st.success("Extraction complete.")
                except Exception as exc:
                    st.error(f"LLM extraction error: {exc}")
                    st.stop()

        st.divider()
        st.markdown("### Clinical Summary")
        _render_summary(summary)

        formatted = _build_json(transcription, summary, raw_json)
        st.divider()
        with st.expander("Full JSON", expanded=False):
            st.code(formatted, language="json")
        st.download_button(
            label="⬇️ Download JSON",
            data=formatted,
            file_name=f"{Path(filename).stem}_summary.json",
            mime="application/json",
            use_container_width=True,
        )

        # Prepend to history
        st.session_state.history.insert(0, {
            "filename": filename,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "transcription": transcription,
            "summary": summary,
            "formatted": formatted,
        })

# ── History tab ───────────────────────────────────────────────────────────────
with tab_history:
    if not st.session_state.history:
        st.info("No analyses yet. Process an audio file to see results here.")
    else:
        for i, entry in enumerate(st.session_state.history):
            with st.expander(
                f"📄 {entry['filename']}  ·  {entry['timestamp']}",
                expanded=(i == 0),
            ):
                _render_summary(entry["summary"])
                st.divider()
                col_t, col_d = st.columns([3, 1])
                with col_t:
                    st.text_area(
                        "Transcript",
                        value=entry["transcription"].text,
                        height=140,
                        disabled=True,
                        key=f"hist_t_{i}",
                    )
                with col_d:
                    st.download_button(
                        label="⬇️ Download JSON",
                        data=entry["formatted"],
                        file_name=f"{Path(entry['filename']).stem}_summary.json",
                        mime="application/json",
                        key=f"hist_dl_{i}",
                        use_container_width=True,
                    )
