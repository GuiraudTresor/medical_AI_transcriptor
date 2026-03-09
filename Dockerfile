FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

WORKDIR /app

COPY pyproject.toml ./

RUN uv pip install --system --no-cache \
    faster-whisper \
    httpx \
    pydantic \
    streamlit \
    python-dotenv

COPY backend ./backend
COPY frontend ./frontend
COPY .streamlit ./.streamlit
    
ARG WHISPER_MODEL=small
ARG PRELOAD_WHISPER_MODEL=0
ENV WHISPER_MODEL=${WHISPER_MODEL}
ENV PRELOAD_WHISPER_MODEL=${PRELOAD_WHISPER_MODEL}

RUN python - <<'EOF'
from faster_whisper import WhisperModel
import os

model_size = os.environ.get("WHISPER_MODEL", "small")
should_preload = os.environ.get("PRELOAD_WHISPER_MODEL", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

if not should_preload:
    print("Skipping Whisper pre-download (PRELOAD_WHISPER_MODEL=0).")
else:
    print(f"Pre-downloading Whisper model: {model_size}")
    try:
        WhisperModel(model_size, device="cpu", compute_type="int8")
        print("Done.")
    except Exception as exc:
        print(f"Warning: pre-download failed: {exc}")
        print("Continuing build. Model will be downloaded on first run.")
EOF

ENV WHISPER_DEVICE=cpu
ENV WHISPER_COMPUTE_TYPE=int8
ENV LLM_BACKEND=gemini

ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_SERVER_PORT=8501

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "frontend/app.py", "--server.headless=true"]
