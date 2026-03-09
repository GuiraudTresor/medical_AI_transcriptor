import os

from backend.constants import DEFAULT_GEMINI_MODEL, DEFAULT_LLM_BACKEND


def _get_llm_backend() -> str:
    return os.getenv("LLM_BACKEND", DEFAULT_LLM_BACKEND).lower()


def _get_gemini_api_key() -> str:
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")


def _get_gemini_model() -> str:
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
