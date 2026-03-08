"""
LLM-based structured clinical information extractor.

Supports two backends (configured via the LLM_BACKEND env variable):
  - "gemini" (default) -> uses the Gemini API
  - "ollama"           -> uses a locally running Ollama instance
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from backend.models import ClinicalSummary

DEFAULT_LLM_BACKEND = "gemini"
DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3"


def _get_llm_backend() -> str:
    return os.getenv("LLM_BACKEND", DEFAULT_LLM_BACKEND).lower()


def _get_gemini_api_key() -> str:
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")


def _get_gemini_model() -> str:
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)


def _get_ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)


def _get_ollama_model() -> str:
    return os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)


LLM_BACKEND: str = _get_llm_backend()

SYSTEM_PROMPT = """Du bist ein erfahrener medizinischer Dokumentationsassistent.
Deine Aufgabe ist es, aus einem deutschen aerztlichen Diktat eine strukturierte
klinische Zusammenfassung zu extrahieren.

Antworte AUSSCHLIESSLICH mit einem validen JSON-Objekt, kein Text davor oder danach,
keine Markdown-Codebloecke. Das JSON muss exakt dieses Schema verwenden:

{
  "anamnese": ["<Beschwerde 1>", ...],
  "befunde": ["<Befund 1>", ...],
  "diagnose": ["<Diagnose 1>", ...],
  "procedere": ["<Schritt 1>", ...],
  "medikamente": ["<Medikament 1>", ...],
  "notizen": "<sonstige Anmerkungen>"
}

Hinweise:
- Extrahiere nur Informationen, die explizit im Diktat genannt werden.
- Verwende medizinische Fachbegriffe so, wie sie im Diktat vorkommen.
- Leere Arrays [] sind zulaessig, wenn eine Kategorie nicht vorkommt.
- Wenn nichts genannt wird, nutze [] oder null passend zum Feld.
- Schreibe vollstaendige, grammatikalisch korrekte Saetze oder praegnante Stichpunkte.
"""

USER_TEMPLATE = """Bitte extrahiere die strukturierten klinischen Informationen aus
folgendem Transkript eines aerztlichen Diktats:

<transkript>
{transcription}
</transkript>
"""

GEMINI_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "anamnese": {
            "type": "array",
            "items": {"type": "string"},
        },
        "befunde": {
            "type": "array",
            "items": {"type": "string"},
        },
        "diagnose": {
            "type": "array",
            "items": {"type": "string"},
        },
        "procedere": {
            "type": "array",
            "items": {"type": "string"},
        },
        "medikamente": {
            "anyOf": [
                {
                    "type": "array",
                    "items": {"type": "string"},
                },
                {"type": "null"},
            ]
        },
        "notizen": {
            "anyOf": [
                {"type": "string"},
                {"type": "null"},
            ]
        },
    },
    "required": [
        "anamnese",
        "befunde",
        "diagnose",
        "procedere",
        "medikamente",
        "notizen",
    ],
    "propertyOrdering": [
        "anamnese",
        "befunde",
        "diagnose",
        "procedere",
        "medikamente",
        "notizen",
    ],
}


def _clean_json(raw: str) -> str:
    """Strip optional markdown fences and leading/trailing whitespace."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)
    return raw.strip()


def _parse_clinical_summary(raw: str) -> tuple[ClinicalSummary, str]:
    """
    Parse the LLM output into a ClinicalSummary.

    Returns the parsed model and the cleaned raw JSON string.
    """
    cleaned = _clean_json(raw)
    data: dict[str, Any] = json.loads(cleaned)
    return ClinicalSummary(**data), cleaned


def _call_gemini(
    *,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    max_output_tokens: int,
) -> tuple[str, str]:
    """Call Gemini and return (text, finish_reason)."""
    payload = {
        "systemInstruction": {
            "parts": [{"text": system_prompt}],
        },
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": user_prompt},
                ],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": GEMINI_RESPONSE_SCHEMA,
            "temperature": 0,
            "maxOutputTokens": max_output_tokens,
        },
    }

    with httpx.Client(timeout=120) as client:
        response = client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{_get_gemini_model()}:generateContent",
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            },
            json=payload,
        )
        response.raise_for_status()

    data = response.json()
    try:
        candidate = data["candidates"][0]
        parts = candidate["content"]["parts"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(
            f"Gemini returned no candidate text: {data.get('promptFeedback', data)}"
        ) from exc

    raw = "\n".join(
        part["text"]
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    ).strip()
    if not raw:
        raise ValueError("Gemini returned an empty response.")
    finish_reason = str(candidate.get("finishReason", ""))
    return raw, finish_reason


def _extract_via_gemini(transcription: str) -> tuple[ClinicalSummary, str]:
    """Call the Gemini generateContent API and parse the response."""
    api_key = _get_gemini_api_key()
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY or GOOGLE_API_KEY is not set. "
            "Export it or switch to LLM_BACKEND=ollama."
        )

    user_prompt = USER_TEMPLATE.format(transcription=transcription)
    raw, finish_reason = _call_gemini(
        api_key=api_key,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_output_tokens=4096,
    )

    # Retry once with a larger token budget when Gemini truncates.
    if finish_reason == "MAX_TOKENS":
        raw, _ = _call_gemini(
            api_key=api_key,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_output_tokens=8192,
        )

    try:
        return _parse_clinical_summary(raw)
    except json.JSONDecodeError:
        repair_prompt = (
            "Der folgende JSON-Text ist ungueltig. "
            "Korrigiere ihn und gib nur ein valides JSON-Objekt im geforderten Schema aus.\n\n"
            "<ungueltiges_json>\n"
            f"{raw}\n"
            "</ungueltiges_json>"
        )
        repaired_raw, _ = _call_gemini(
            api_key=api_key,
            system_prompt="Du korrigierst JSON. Antworte nur mit validem JSON.",
            user_prompt=repair_prompt,
            max_output_tokens=4096,
        )
        try:
            return _parse_clinical_summary(repaired_raw)
        except json.JSONDecodeError as exc:
            preview = _clean_json(repaired_raw)[:240]
            raise ValueError(
                "Gemini returned invalid JSON after retry and repair. "
                f"Preview: {preview}"
            ) from exc


def _extract_via_ollama(transcription: str) -> tuple[ClinicalSummary, str]:
    """Call a local Ollama instance and parse the response."""
    payload = {
        "model": _get_ollama_model(),
        "system": SYSTEM_PROMPT,
        "prompt": USER_TEMPLATE.format(transcription=transcription),
        "stream": False,
        "format": "json",
    }

    with httpx.Client(timeout=120) as client:
        response = client.post(f"{_get_ollama_base_url()}/api/generate", json=payload)
        response.raise_for_status()

    raw: str = response.json()["response"]
    return _parse_clinical_summary(raw)


class ClinicalExtractor:
    """
    Extract a structured ClinicalSummary from a transcribed dictation.

    Backend is selected via the LLM_BACKEND environment variable:
    - "gemini" (default) - requires GEMINI_API_KEY or GOOGLE_API_KEY
    - "ollama" - requires a running Ollama server
    """

    def __init__(self, backend: str = LLM_BACKEND) -> None:
        self.backend = backend.lower()
        if self.backend not in {"gemini", "ollama"}:
            raise ValueError(
                f"Unknown LLM_BACKEND '{self.backend}'. "
                "Choose 'gemini' or 'ollama'."
            )

    def extract(self, transcription: str) -> tuple[ClinicalSummary, str]:
        """
        Extract structured clinical data from transcription.

        Returns the parsed Pydantic model and the raw JSON string from the LLM.
        """
        if not transcription.strip():
            raise ValueError("Transcription text is empty.")

        if self.backend == "gemini":
            return _extract_via_gemini(transcription)
        return _extract_via_ollama(transcription)
