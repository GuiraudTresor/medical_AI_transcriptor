"""
Pydantic data models for the structured clinical summary output.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ClinicalSummary(BaseModel):
    """Structured clinical summary extracted from a German medical dictation."""

    anamnese: list[str] = Field(
        description="Beschwerden und Symptome des Patienten (chief complaints & symptoms)",
        default_factory=list,
    )
    befunde: list[str] = Field(
        description="Klinische Befunde aus der Untersuchung (clinical findings / examination results)",
        default_factory=list,
    )
    diagnose: list[str] = Field(
        description="Diagnosen oder Verdachtsdiagnosen (diagnoses or working diagnoses)",
        default_factory=list,
    )
    procedere: list[str] = Field(
        description="Empfohlene nächste Schritte, Therapie oder Weitere Behandlung - Überweisungen (next steps / treatment plan)",
        default_factory=list,
    )
    medikamente: list[str] | None = Field(
        description="Verordnete oder angepasste Medikamente (prescribed or adjusted medications)",
        default=None,
    )
    notizen: str | None = Field(
        description="Sonstige relevante Anmerkungen (additional relevant notes)",
        default=None,
    )


class TranscriptionResult(BaseModel):
    """Result of the speech-to-text transcription step."""

    text: str = Field(description="Full transcribed text")
    language: str = Field(description="Detected language code (e.g. 'de')")
    model_used: str = Field(description="Whisper model variant that was used")


class PipelineResult(BaseModel):
    """Combined output of the full processing pipeline."""

    transcription: TranscriptionResult
    clinical_summary: ClinicalSummary
    raw_llm_response: str | None = Field(
        description="Raw JSON string returned by the LLM before parsing",
        default=None,
    )
