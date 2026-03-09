# Developer Guide

This guide covers the current internal structure of the repository and the
actual runtime flow used by the app.

## Scope

- `README.md` is the user-facing entry point.
- This file is for implementation details, code layout, and developer workflow.

## Current Architecture

The app currently exposes one primary interface:

- `frontend/app.py`: Streamlit UI for upload, transcription, extraction, result display, and in-session history.

The processing pipeline is:

1. User uploads an audio file in the Streamlit UI.
2. `frontend/app.py` loads or reuses a cached `Transcriber`.
3. `backend/transcriber.py` converts audio into German transcript text with `faster-whisper`.
4. `backend/extractor.py` sends the transcript to Gemini with `generateContent`.
5. Gemini returns structured JSON constrained by `RESPONSE_SCHEMA`.
6. `backend/models.py` validates the response into `ClinicalSummary`.
7. The UI renders the summary and allows JSON download.

## Backend Modules

- `backend/transcriber.py`
  Uses `faster-whisper` for local speech-to-text.
  Supports file-path and in-memory byte transcription.

- `backend/extractor.py`
  Handles Gemini extraction.
  Uses `responseSchema`, retry logic, JSON repair, and a second extraction pass when the first result looks too sparse.

- `backend/constants.py`
  Stores default config values, Gemini prompt text, and the JSON schema used for structured output.

- `backend/utils.py`
  Reads environment configuration such as `GEMINI_API_KEY`, `GEMINI_MODEL`, and backend selection flags.

- `backend/models.py`
  Defines the Pydantic models:
  `ClinicalSummary`, `TranscriptionResult`, and `PipelineResult`.

## Frontend Notes

- The UI is implemented entirely in `frontend/app.py`.
- Whisper models are cached with `st.cache_resource`.
- The app currently uses Gemini in the UI flow.
- Session history is stored in `st.session_state` and is not persisted to a database.
- The UI builds the downloadable JSON from `PipelineResult`, excluding `raw_llm_response`.

## Configuration

Important environment variables:

- `GEMINI_API_KEY`
- `GEMINI_MODEL`
- `WHISPER_MODEL`
- `WHISPER_DEVICE`
- `WHISPER_COMPUTE_TYPE`

Default Gemini model in the current codebase:

- `gemini-3-flash-preview`

## Repo Notes

- There is currently no active `backend/cli.py` module in the repository.
- The current extraction path is Gemini-focused.
- Ollama-related references from older revisions should not be treated as current runtime behavior unless that code is reintroduced.

## Local Development

Install dependencies:

```bash
uv sync --extra dev
```

Run the app:

```bash
uv run streamlit run frontend/app.py
```

Run checks:

```bash
uv run ruff check .
uv run mypy .
uv run pytest
```

## Safe Change Areas

Low-risk places to iterate:

- Prompt tuning in `backend/constants.py`
- UI wording and layout in `frontend/app.py`
- Retry and error handling in `backend/extractor.py`

Higher-risk areas:

- Changes to `ClinicalSummary` fields in `backend/models.py`
- Changes to transcription model defaults in `backend/transcriber.py`
- Changes to the Gemini response schema, because it must stay aligned with the Pydantic model
