"""
LLM-based structured clinical information extractor.

Uses the Google Gemini API with generateContent and responseSchema
for reliable structured JSON output.
"""

from __future__ import annotations

import json
import random
import re
import time
from typing import Any

import httpx
from pydantic import ValidationError

from backend.constants import RESPONSE_SCHEMA, SYSTEM_PROMPT, USER_TEMPLATE
from backend.models import ClinicalSummary
from backend.utils import _get_gemini_api_key, _get_gemini_model, _get_llm_backend

LLM_BACKEND: str = _get_llm_backend()

_GEMINI_TIMEOUT = httpx.Timeout(connect=15.0, read=180.0, write=30.0, pool=10.0)
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_MAX_RETRIES = 5
_BASE_BACKOFF_SECONDS = 2.0
_MAX_BACKOFF_SECONDS = 90.0
_PRIMARY_LIST_FIELDS = ("anamnese", "befunde", "diagnose", "procedere")


# ── JSON helpers ──────────────────────────────────────────────────────────────

def _clean_json(raw: str) -> str:
    """Strip optional markdown fences and surrounding whitespace."""
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _parse_clinical_summary(raw: str) -> tuple[ClinicalSummary, str]:
    """Parse LLM output into a validated ClinicalSummary."""
    cleaned = _clean_json(raw)
    if not cleaned:
        raise ValueError("LLM returned an empty response.")
    data: dict[str, Any] = json.loads(cleaned)
    return ClinicalSummary.model_validate(data), cleaned


# ── Retry helpers ─────────────────────────────────────────────────────────────

def _retry_wait_seconds(response: httpx.Response | None, attempt: int) -> float:
    """Compute retry delay, honoring Retry-After when available."""
    if response is not None:
        retry_after = response.headers.get("Retry-After", "").strip()
        if retry_after:
            try:
                return max(1.0, float(retry_after))
            except ValueError:
                pass
    backoff = min(_MAX_BACKOFF_SECONDS, _BASE_BACKOFF_SECONDS * (2 ** attempt))
    jitter = random.uniform(0.0, min(2.0, backoff * 0.25))
    return backoff + jitter


def _request_with_retries(
    client: httpx.Client,
    *,
    method: str,
    url: str,
    model_name: str,
    **kwargs: Any,
) -> httpx.Response:
    """Perform an HTTP request with bounded retries for transient errors."""
    for attempt in range(_MAX_RETRIES):
        try:
            response = client.request(method, url, **kwargs)
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status in _RETRYABLE_STATUS_CODES and attempt < _MAX_RETRIES - 1:
                time.sleep(_retry_wait_seconds(exc.response, attempt))
                continue
            if status == 429:
                raise RuntimeError(
                    f"Gemini model '{model_name}' hit rate limits after {_MAX_RETRIES} retries. "
                    "Wait for quota reset or check https://aistudio.google.com for quota status."
                ) from exc
            preview = exc.response.text[:300].strip()
            raise RuntimeError(
                f"Gemini request failed with HTTP {status}. Response: {preview}"
            ) from exc
        except httpx.TransportError as exc:
            if attempt < _MAX_RETRIES - 1:
                time.sleep(_retry_wait_seconds(None, attempt))
                continue
            raise RuntimeError(
                "Gemini request failed due to network errors. Check connectivity."
            ) from exc
    raise RuntimeError("Gemini request retries exhausted.")


# ── Gemini API ────────────────────────────────────────────────────────────────

def _build_gemini_payload(
    *,
    system_prompt: str,
    user_prompt: str,
    max_output_tokens: int,
) -> dict[str, Any]:
    return {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": RESPONSE_SCHEMA,
            "temperature": 0,
            "maxOutputTokens": max_output_tokens,
        },
    }


def _parse_gemini_response(data: dict[str, Any]) -> tuple[str, str]:
    """Extract text and finish reason from a Gemini response dict."""
    try:
        candidate = data["candidates"][0]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Gemini returned no candidates.") from exc

    parts = candidate.get("content", {}).get("parts", [])
    raw = "".join(
        part["text"]
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    ).strip()
    if not raw:
        raise ValueError("Gemini returned an empty response.")
    return raw, str(candidate.get("finishReason", ""))


def _call_gemini(
    *,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    max_output_tokens: int,
) -> tuple[str, str]:
    """Call Gemini generateContent and return (raw JSON text, finish_reason)."""
    model_name = _get_gemini_model()
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models"
        f"/{model_name}:generateContent"
    )
    payload = _build_gemini_payload(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_output_tokens=max_output_tokens,
    )
    with httpx.Client(timeout=_GEMINI_TIMEOUT) as client:
        response = _request_with_retries(
            client,
            method="POST",
            url=url,
            model_name=model_name,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=payload,
        )
    return _parse_gemini_response(response.json())


# ── Extraction logic ──────────────────────────────────────────────────────────

def _extraction_score(summary: ClinicalSummary) -> int:
    """Count extracted data points across all fields."""
    score = sum(len(getattr(summary, f)) for f in _PRIMARY_LIST_FIELDS)
    score += len(summary.medikamente or [])
    if summary.notizen:
        score += 1
    return score


def _looks_under_extracted(summary: ClinicalSummary, transcription: str) -> bool:
    """Return True if the extraction looks suspiciously empty for a non-trivial transcript."""
    return len(transcription.split()) >= 8 and _extraction_score(summary) <= 1


def _parse_or_repair(*, api_key: str, raw: str) -> tuple[ClinicalSummary, str]:
    """Parse Gemini JSON, falling back to a repair call on decode/validation errors."""
    try:
        return _parse_clinical_summary(raw)
    except (json.JSONDecodeError, ValidationError):
        repair_prompt = (
            "Der folgende JSON-Text ist ungueltig. "
            "Korrigiere ihn und gib nur ein valides JSON-Objekt im geforderten Schema aus.\n\n"
            f"<ungueltiges_json>\n{raw}\n</ungueltiges_json>"
        )
        repaired_raw, _ = _call_gemini(
            api_key=api_key,
            system_prompt="Du korrigierst JSON. Antworte nur mit validem JSON.",
            user_prompt=repair_prompt,
            max_output_tokens=4096,
        )
        try:
            return _parse_clinical_summary(repaired_raw)
        except (json.JSONDecodeError, ValidationError) as exc:
            raise ValueError(
                "Gemini returned invalid JSON after repair. "
                f"Preview: {_clean_json(repaired_raw)[:240]}"
            ) from exc


def _extract_via_gemini(transcription: str) -> tuple[ClinicalSummary, str]:
    api_key = _get_gemini_api_key()
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY is not set. Add it to your .env file.")

    user_prompt = USER_TEMPLATE.format(transcription=transcription)
    raw, finish_reason = _call_gemini(
        api_key=api_key,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_output_tokens=4096,
    )

    # Retry with a larger token budget if the response was truncated.
    if finish_reason == "MAX_TOKENS":
        raw, _ = _call_gemini(
            api_key=api_key,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_output_tokens=8192,
        )

    summary, cleaned = _parse_or_repair(api_key=api_key, raw=raw)

    # If the result looks too sparse, retry with a stricter prompt.
    if _looks_under_extracted(summary, transcription):
        retry_prompt = (
            USER_TEMPLATE.format(transcription=transcription)
            + "\n\nWichtig: Das erste Ergebnis war zu leer. "
            "Ordne auch knappe Formulierungen konsequent den passenden Feldern zu."
        )
        retry_raw, _ = _call_gemini(
            api_key=api_key,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=retry_prompt,
            max_output_tokens=4096,
        )
        retry_summary, retry_cleaned = _parse_or_repair(api_key=api_key, raw=retry_raw)
        if _extraction_score(retry_summary) > _extraction_score(summary):
            return retry_summary, retry_cleaned

    return summary, cleaned


# ── Public interface ──────────────────────────────────────────────────────────

class ClinicalExtractor:
    """Extract a structured ClinicalSummary from a transcribed German medical dictation."""

    def extract(self, transcription: str) -> tuple[ClinicalSummary, str]:
        """Return the parsed ClinicalSummary and the raw JSON string from the LLM."""
        if not transcription.strip():
            raise ValueError("Transcription text is empty.")
        return _extract_via_gemini(transcription)
