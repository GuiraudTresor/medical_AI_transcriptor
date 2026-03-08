"""
Speech-to-text transcription using faster-whisper.

faster-whisper is chosen over openai-whisper because it:
- Runs 4× faster on CPU with the same accuracy
- Has a smaller memory footprint (CTranslate2 backend)
- Supports German medical vocabulary well via the medium/large models
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Literal

from faster_whisper import WhisperModel

from backend.models import TranscriptionResult

# Model sizes ordered by accuracy / resource trade-off.
# "small"  → fast, good for clear audio, ~244 MB VRAM
# "medium" → balanced, recommended for medical dictations, ~769 MB VRAM
# "large-v3" → best accuracy, requires ~1.5 GB VRAM / more RAM on CPU
WhisperSize = Literal["tiny", "base", "small", "medium", "large-v2", "large-v3"]

DEFAULT_MODEL: WhisperSize = os.getenv("WHISPER_MODEL", "small")  # type: ignore[assignment]
_COMPUTE_TYPE: str = os.getenv("WHISPER_COMPUTE_TYPE", "int8")  # int8 → efficient on CPU
_DEVICE: str = os.getenv("WHISPER_DEVICE", "cpu")


class Transcriber:
    """Wraps faster-whisper for German medical audio transcription."""

    def __init__(
        self,
        model_size: WhisperSize = DEFAULT_MODEL,
        device: str = _DEVICE,
        compute_type: str = _COMPUTE_TYPE,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model: WhisperModel | None = None

    def _load_model(self) -> WhisperModel:
        """Lazy-load the model on first use."""
        if self._model is None:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

    def transcribe(self, audio_path: str | Path) -> TranscriptionResult:
        """
        Transcribe an audio file and return a :class:`TranscriptionResult`.

        Parameters
        ----------
        audio_path:
            Path to a WAV or MP3 file.

        Returns
        -------
        TranscriptionResult
            Transcribed text plus metadata.
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        if audio_path.suffix.lower() not in {".wav", ".mp3", ".m4a", ".ogg", ".flac"}:
            raise ValueError(f"Unsupported audio format: {audio_path.suffix}")

        model = self._load_model()

        segments, info = model.transcribe(
            str(audio_path),
            language="de",          # Force German for consistent medical transcription
            beam_size=5,
            vad_filter=True,        # Voice activity detection to skip silence
            vad_parameters={
                "min_silence_duration_ms": 500,
            },
            word_timestamps=False,
        )

        full_text = " ".join(seg.text.strip() for seg in segments)

        return TranscriptionResult(
            text=full_text,
            language=info.language,
            model_used=f"faster-whisper/{self.model_size}",
        )

    def transcribe_bytes(self, audio_bytes: bytes, suffix: str = ".wav") -> TranscriptionResult:
        """
        Convenience wrapper: write *audio_bytes* to a temp file, then transcribe.

        Parameters
        ----------
        audio_bytes:
            Raw audio file content.
        suffix:
            File extension including the dot (e.g. ``".mp3"``).
        """
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            return self.transcribe(tmp_path)
        finally:
            os.unlink(tmp_path)
