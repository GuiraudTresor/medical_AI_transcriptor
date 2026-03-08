# Developer Guide

## Components

- `frontend/app.py`: Streamlit UI and upload flow
- `backend/transcriber.py`: Faster-Whisper transcription layer
- `backend/extractor.py`: LLM extraction via Gemini or Ollama
- `backend/models.py`: Pydantic schemas for outputs
- `backend/cli.py`: CLI orchestration entrypoint

## Typical Workflow

1. Audio file is transcribed to text.
2. Transcript is sent to LLM extractor.
3. Extracted JSON is validated into `ClinicalSummary`.
4. Final `PipelineResult` is rendered in UI or CLI.

## Run CLI Module

```bash
uv run python -m backend.cli path/to/audio.wav
```
