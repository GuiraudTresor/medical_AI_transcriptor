# Medical AI Transcriptor

Transcribes German medical dictations (audio) and converts them into a structured clinical summary (JSON).

You speak — the app listens, transcribes, and organises the result into categories: symptoms, findings, diagnoses, treatment plan, medications, and notes.

---

## What You Need Before Starting

Install the following tools. Each name is a link to the download page:

| Tool | Purpose |
| --- | --- |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | Runs the app and manages Python packages |
| [ffmpeg](https://ffmpeg.org/download.html) | Decodes audio files (MP3, M4A, etc.) |
| [Python 3.10+](https://www.python.org/downloads/) | Required runtime (uv usually handles this automatically) |

You also need **one** of the following to power the AI extraction step:

- **Gemini (recommended for most users):** A free API key from [Google AI Studio](https://aistudio.google.com/apikey). No local installation needed.
- **Ollama (advanced, fully offline):** Download from [ollama.com](https://ollama.com/download). Runs entirely on your own machine.

---

## Quick Start

**Step 1 — Open a terminal in the project folder and install dependencies:**

```bash
uv sync
```

**Step 2 — Create your settings file:**

```bash
cp .env.example .env
```

Open `.env` in any text editor and fill in your Gemini API key:

```
LLM_BACKEND=gemini
GEMINI_API_KEY=your-key-here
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
|       LLM Extractor       |  Structured extraction
|       Gemini / Ollama     |  (cloud or local)
+------------+--------------+
             |
             | JSON
             v
+---------------------------+
|      ClinicalSummary      |  Validated output
+---------------------------+
```

- Audio transcription always runs **locally** on your machine — nothing is uploaded.
- Only the resulting text transcript is sent to the selected AI backend.
- With Ollama, the entire pipeline stays offline.

---

## Project Layout

```
medical_AI_transcriptor/
├── frontend/
│   └── app.py              # Streamlit user interface
├── backend/
│   ├── __init__.py
│   ├── cli.py              # Command-line entry point
│   ├── extractor.py        # Gemini / Ollama clinical extraction
│   ├── models.py           # Data models (Pydantic)
│   └── transcriber.py      # Whisper speech-to-text
├── docs/
├── .env.example
├── Dockerfile
├── pyproject.toml
└── README.md
```

---

## Command-Line Usage

```bash
uv run python -m backend.cli path/to/dictation.wav
```

With options:

```bash
uv run python -m backend.cli path/to/dictation.mp3 \
  --whisper-model medium \
  --llm-backend gemini \
  --output result.json
```

---

## Docker

### Build

```bash
docker build -t medical-ai-transcriptor .
```

### Run (UI)

```bash
docker run --rm -it \
  -e GEMINI_API_KEY=your-key \
  -p 8501:8501 \
  medical-ai-transcriptor
```

### Run (CLI)

```bash
docker run --rm -it \
  -e GEMINI_API_KEY=your-key \
  -v /path/to/audio:/audio \
  medical-ai-transcriptor \
  python -m backend.cli /audio/dictation.wav --output /audio/result.json
```

---

## Configuration Reference

All settings can be placed in `.env` or passed as environment variables.

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_BACKEND` | `gemini` | `gemini` or `ollama` |
| `GEMINI_API_KEY` | — | Your Gemini API key |
| `GOOGLE_API_KEY` | — | Alternative name for the Gemini API key |
| `GEMINI_MODEL` | `gemini-3-flash-preview` | Gemini model identifier |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server address |
| `OLLAMA_MODEL` | `llama3` | Ollama model name |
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

- Transcription accuracy depends heavily on audio quality, speaking pace, and the chosen Whisper model.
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
