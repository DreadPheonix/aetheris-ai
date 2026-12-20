"""Audio API routes for the AI Companion."""

import io
import logging
from typing import Optional

import numpy as np
import soundfile as sf
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/audio", tags=["audio"])

# These will be set by the main API on startup
_stt = None
_tts = None


def init_audio(stt, tts) -> None:
    """Initialize audio components (called from main API)."""
    global _stt, _tts
    _stt = stt
    _tts = tts


@router.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    """Transcribe uploaded audio file to text.

    Accepts WAV audio file, returns transcribed text.
    """
    if _stt is None:
        raise HTTPException(
            status_code=503,
            detail="STT not initialized. Install faster-whisper via: pip install faster-whisper",
        )

    try:
        contents = await file.read()
        audio_data, sample_rate = sf.read(io.BytesIO(contents), dtype="float32")

        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1)

        if sample_rate != 16000 and len(audio_data) > 0:
            old_indices = np.linspace(0, len(audio_data), len(audio_data), endpoint=False)
            new_length = max(1, int(len(audio_data) * 16000 / sample_rate))
            new_indices = np.linspace(0, len(audio_data), new_length, endpoint=False)
            audio_data = np.interp(new_indices, old_indices, audio_data)

        text = _stt.transcribe(audio_data.astype(np.float32))
        return {"text": text, "success": True}
    except Exception as e:
        logger.error("Transcription error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/synthesize")
async def synthesize_speech(text: str = Form(...), voice: Optional[str] = Form(None)):
    """Synthesize text to speech audio.

    Returns WAV audio bytes.
    """
    if _tts is None:
        raise HTTPException(
            status_code=503,
            detail="TTS not initialized. Install Kokoro via: pip install kokoro-onnx OR pip install kokoro",
        )

    try:
        original_voice = _tts.voice
        if voice:
            _tts.voice = voice

        audio_bytes = _tts.synthesize_to_bytes(text)

        if voice:
            _tts.voice = original_voice

        if not audio_bytes:
            raise HTTPException(status_code=500, detail="TTS produced no audio")

        return Response(
            content=audio_bytes,
            media_type="audio/wav",
            headers={"Content-Disposition": "inline; filename=speech.wav"},
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("TTS error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
