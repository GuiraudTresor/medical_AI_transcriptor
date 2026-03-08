"""
Streamlit UI for the medical dictation pipeline.

Run with:
    streamlit run frontend/app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Ensure the project root is on the path so `backend` is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from dotenv import load_dotenv

from backend.extractor import (
    ClinicalExtractor,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LLM_BACKEND,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
)
from backend.models import PipelineResult
from backend.transcriber import Transcriber

load_dotenv()

WHISPER_OPTIONS = ["tiny", "base", "small", "medium", "large-v2", "large-v3"]
BACKEND_OPTIONS = ["gemini", "ollama"]


def _option_index(options: list[str], value: str, fallback: str) -> int:
    chosen = value if value in options else fallback
    return options.index(chosen)


st.set_page_config(
    page_title="Medical Dictation - Transcription and Analysis",
    layout="wide",
)

with st.sidebar:
    st.title("Settings")

    default_whisper_model = os.getenv("WHISPER_MODEL", "medium")
    whisper_model = st.selectbox(
        "Whisper Model",
        options=WHISPER_OPTIONS,
        index=_option_index(WHISPER_OPTIONS, default_whisper_model, "medium"),
        help=(
            "Larger models are usually more accurate but slower.\n\n"
            "Recommended: medium for medical dictations."
        ),
    )
    os.environ["WHISPER_MODEL"] = whisper_model

    default_backend = os.getenv("LLM_BACKEND", DEFAULT_LLM_BACKEND).lower()
    llm_backend = st.selectbox(
        "LLM Backend",
        options=BACKEND_OPTIONS,
        index=_option_index(BACKEND_OPTIONS, default_backend, DEFAULT_LLM_BACKEND),
        help=(
            "gemini: cloud Gemini API (requires GEMINI_API_KEY)\n\n"
            "ollama: local Ollama model"
        ),
    )
    os.environ["LLM_BACKEND"] = llm_backend

    if llm_backend == "gemini":
        api_key = st.text_input(
            "Gemini API Key",
            value=os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", "")),
            type="password",
            help="Stored only for this session.",
        )
        if api_key:
            os.environ["GEMINI_API_KEY"] = api_key
            os.environ["GOOGLE_API_KEY"] = api_key

        gemini_model = st.text_input(
            "Gemini Model",
            value=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        )
        os.environ["GEMINI_MODEL"] = gemini_model
    else:
        ollama_url = st.text_input(
            "Ollama URL",
            value=os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
        )
        os.environ["OLLAMA_BASE_URL"] = ollama_url

        ollama_model = st.text_input(
            "Ollama Model",
            value=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        )
        os.environ["OLLAMA_MODEL"] = ollama_model

    st.divider()
    st.caption(
        "Audio transcription is processed locally with Whisper. "
        "Only structured extraction is sent to the selected LLM backend."
    )

st.title("Medical Dictation - Transcription and Structured Summary")
st.markdown(
    "Upload a **WAV, MP3, M4A, OGG, or FLAC** file. "
    "The app transcribes German speech with Whisper, then extracts "
    "a structured clinical summary."
)

uploaded_file = st.file_uploader(
    "Upload Audio File",
    type=["wav", "mp3", "m4a", "ogg", "flac"],
    help="Supported formats: WAV, MP3, M4A, OGG, FLAC",
)

run_btn = st.button(
    "Start Analysis",
    type="primary",
    disabled=uploaded_file is None,
)

if run_btn and uploaded_file is not None:
    suffix = Path(uploaded_file.name).suffix.lower()
    audio_bytes = uploaded_file.read()

    col_transcribe, col_extract = st.columns(2, gap="large")

    with col_transcribe:
        st.subheader("Step 1: Transcription")
        with st.spinner(f"Transcribing with Whisper-{whisper_model}..."):
            try:
                transcriber = Transcriber(model_size=whisper_model)  # type: ignore[arg-type]
                transcription = transcriber.transcribe_bytes(audio_bytes, suffix=suffix)
                st.success(
                    "Transcription completed "
                    f"(Detected language: **{transcription.language}**)"
                )
                st.text_area(
                    "Transcript",
                    value=transcription.text,
                    height=300,
                    disabled=True,
                )
            except Exception as exc:
                st.error(f"Transcription error: {exc}")
                st.stop()

    with col_extract:
        st.subheader("Step 2: Clinical Extraction")
        with st.spinner(f"Structuring via {llm_backend.capitalize()}..."):
            try:
                extractor = ClinicalExtractor(backend=llm_backend)
                summary, raw_json = extractor.extract(transcription.text)
                st.success("Structured extraction completed.")
            except Exception as exc:
                st.error(f"LLM extraction error: {exc}")
                st.stop()

    st.divider()
    st.subheader("Clinical Summary")

    left_col, right_col = st.columns(2, gap="large")

    with left_col:
        st.markdown("#### Anamnese")
        for item in summary.anamnese:
            st.markdown(f"- {item}")

        st.markdown("#### Befunde")
        for item in summary.befunde:
            st.markdown(f"- {item}")

        if summary.medikamente:
            st.markdown("#### Medikamente")
            for item in summary.medikamente:
                st.markdown(f"- {item}")

    with right_col:
        st.markdown("#### Diagnose")
        for item in summary.diagnose:
            st.markdown(f"- {item}")

        st.markdown("#### Procedere")
        for item in summary.procedere:
            st.markdown(f"- {item}")

        if summary.notizen:
            st.markdown("#### Notizen")
            st.info(summary.notizen)

    st.divider()
    with st.expander("Full JSON Result", expanded=True):
        result = PipelineResult(
            transcription=transcription,
            clinical_summary=summary,
            raw_llm_response=raw_json,
        )
        formatted = json.dumps(
            result.model_dump(exclude={"raw_llm_response"}),
            ensure_ascii=False,
            indent=2,
        )
        st.code(formatted, language="json")
        st.download_button(
            label="Download JSON",
            data=formatted,
            file_name="clinical_summary.json",
            mime="application/json",
        )
