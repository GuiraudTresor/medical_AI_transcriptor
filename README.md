# Medical AI Transcriptor

Transcribes German medical dictations (audio) and converts them into a structured clinical summary (JSON).

You speak — the app listens, transcribes, and organises the result into categories: symptoms, findings, diagnoses, treatment plan, medications, and notes.

---

## What You Need Before Starting

| Tool | Purpose |
| --- | --- |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | Runs the app and manages Python packages |
| [ffmpeg](https://ffmpeg.org/download.html) | Decodes audio files (MP3, M4A, etc.) |
| [Python 3.10+](https://www.python.org/downloads/) | Required runtime (uv usually handles this automatically) |

You also need a free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).

---

## Quick Start

**Step 1 — Install dependencies:**

```bash
uv sync
```

**Step 2 — Create your settings file:**

```bash
cp .env.example .env
```

Open `.env` and fill in your API key:

```
GEMINI_API_KEY=your-api-key-here
GEMINI_MODEL=gemini-3-flash-preview
```

**Step 3 — Launch the app:**

```bash
uv run streamlit run frontend/app.py
```

Your browser will open automatically. Upload a WAV, MP3, M4A, OGG, or FLAC file, then click **Start Analysis**.

---

## How It Works

```
Audio file (WAV / MP3 / M4A / OGG / FLAC)
        |
        v
+---------------------------+
|       faster-whisper      |  Speech-to-text  (runs locally)
+------------+--------------+
             |
             | Transcribed text
             v
+---------------------------+
|       Gemini API          |  Structured extraction (cloud)
+------------+--------------+
             |
             | JSON
             v
+---------------------------+
|      ClinicalSummary      |  Validated output
+---------------------------+
```

- Audio transcription always runs **locally** — nothing is uploaded.
- Only the transcript text is sent to the Gemini API.

---

## Project Layout

```
medical_AI_transcriptor/
├── frontend/
│   └── app.py              # Streamlit user interface
├── backend/
│   ├── __init__.py
│   ├── constants.py        # Prompts, schema, default config values
│   ├── extractor.py        # Gemini clinical extraction
│   ├── models.py           # Data models (Pydantic)
│   ├── transcriber.py      # Whisper speech-to-text
│   └── utils.py            # Environment config helpers
├── docs/
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── README.md
```

---

## Docker

### Build

```bash
docker build -t medical-ai-transcriptor .
```

### Run

```bash
docker run --rm -it \
  -e GEMINI_API_KEY=your-key \
  -e GEMINI_MODEL=gemini-3-flash-preview \
  -p 8501:8501 \
  medical-ai-transcriptor
```

Or with Docker Compose (reads from your `.env` automatically):

```bash
docker compose up -d
```

---

## Configuration Reference

| Variable | Default | Description |
| --- | --- | --- |
| `GEMINI_API_KEY` | — | Your Gemini API key |
| `GEMINI_MODEL` | `gemini-3-flash-preview` | Gemini model identifier |
| `WHISPER_MODEL` | `small` | `tiny` · `base` · `small` · `medium` · `large-v2` · `large-v3` |
| `WHISPER_DEVICE` | `cpu` | `cpu` or `cuda` (for NVIDIA GPU) |
| `WHISPER_COMPUTE_TYPE` | `int8` | `int8` (CPU) or `float16` (GPU) |

**Whisper model guide:**

| Model | Speed | Accuracy | RAM (approx.) |
| --- | --- | --- | --- |
| `tiny` / `base` | Fastest | Lower | < 500 MB |
| `small` | Fast | Good | ~500 MB |
| `medium` | Balanced | Better — recommended for medical use | ~1.5 GB |
| `large-v3` | Slowest | Best | ~3 GB |

---

## Notes on Quality

- Transcription accuracy depends on audio quality, speaking pace, and the chosen Whisper model.
- For CPU-only systems, `small` is a good starting point. Use `medium` or `large-v3` for higher accuracy.
- Medical content should be reviewed by a qualified professional before clinical use.

---

## Development

```bash
uv sync --extra dev
uv run ruff check .
uv run mypy .
uv run pytest
```
