# User Guide

## What You Need

- An audio file of a medical dictation (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.flac`)
- A Gemini API key or a running Ollama instance

## Steps

1. Install dependencies:
   ```bash
   uv sync
   ```
2. Configure environment:
   ```bash
   cp .env.example .env
   ```
3. Start the web app:
   ```bash
   uv run streamlit run frontend/app.py
   ```
4. Upload audio and click `Analyze`.
5. Download the JSON output.

## Output Sections

- `anamnese`
- `befunde`
- `diagnose`
- `procedere`
- `medikamente`
- `notizen`
