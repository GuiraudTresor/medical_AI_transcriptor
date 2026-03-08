"""
CLI entry point for the medical dictation pipeline.

Usage:
    python -m backend.cli audio/diktat.wav
    python -m backend.cli audio/diktat.mp3 --whisper-model large-v3 --output result.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from backend.extractor import ClinicalExtractor, LLM_BACKEND
from backend.models import PipelineResult
from backend.transcriber import DEFAULT_MODEL, Transcriber


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Transkribiert ein deutsches medizinisches Diktat und "
            "extrahiert eine strukturierte klinische Zusammenfassung."
        )
    )
    parser.add_argument(
        "audio",
        type=Path,
        help="Pfad zur Audiodatei (WAV oder MP3)",
    )
    parser.add_argument(
        "--whisper-model",
        default=DEFAULT_MODEL,
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        metavar="MODEL",
        help=f"Whisper-Modellgroesse (Standard: {_DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--llm-backend",
        default=LLM_BACKEND,
        choices=["gemini", "ollama"],
        help=f"LLM-Backend (Standard: {LLM_BACKEND})",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Optionaler Ausgabepfad fuer das JSON-Ergebnis",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(
        f"[1/2] Transkribiere '{args.audio}' mit Whisper-{args.whisper_model} ...",
        flush=True,
    )
    transcriber = Transcriber(model_size=args.whisper_model)
    transcription = transcriber.transcribe(args.audio)
    print(f"      Sprache erkannt: {transcription.language}")
    print(f"      Transkription ({len(transcription.text)} Zeichen):")
    preview = transcription.text[:200]
    ellipsis = "..." if len(transcription.text) > 200 else ""
    print(f"        {preview}{ellipsis}\n")

    print(
        f"[2/2] Extrahiere klinische Zusammenfassung via {args.llm_backend} ...",
        flush=True,
    )
    extractor = ClinicalExtractor(backend=args.llm_backend)
    summary, raw_json = extractor.extract(transcription.text)
    print("      Extraktion abgeschlossen.\n")

    result = PipelineResult(
        transcription=transcription,
        clinical_summary=summary,
        raw_llm_response=raw_json,
    )
    output_json = json.dumps(
        result.model_dump(exclude={"raw_llm_response"}),
        ensure_ascii=False,
        indent=2,
    )

    if args.output:
        args.output.write_text(output_json, encoding="utf-8")
        print(f"Ergebnis gespeichert: {args.output}")
    else:
        print("-" * 60)
        print(output_json)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
    except Exception as exc:
        print(f"\nFehler: {exc}", file=sys.stderr)
        sys.exit(1)
