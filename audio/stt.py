"""Speech-to-Text module using faster-whisper."""

import logging
from typing import Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)


class SpeechToText:
    """Handles microphone recording and speech transcription using faster-whisper.

    Runs on CPU to avoid VRAM contention with Ollama (which uses the GPU for LLM).
    """

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        sample_rate: int = 16000,
    ) -> None:
        """Initialize the STT engine.

        Args:
            model_size: Whisper model size (tiny, base, small).
            device: Device for inference (cpu recommended to preserve VRAM).
            compute_type: Quantization type (int8 for CPU).
            sample_rate: Audio sample rate (16000 for Whisper).
        """
        self.sample_rate = sample_rate
        self.model_size = model_size
        self._model = None  # Lazy load
        self._device = device
        self._compute_type = compute_type
        logger.info("STT initialized: model=%s, device=%s", model_size, device)

    def _ensure_model(self) -> None:
        """Lazy-load the Whisper model on first use."""
        if self._model is not None:
            return

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Run: pip install faster-whisper"
            ) from exc

        logger.info("Loading Whisper model '%s' on %s...", self.model_size, self._device)
        self._model = WhisperModel(
            self.model_size,
            device=self._device,
            compute_type=self._compute_type,
        )
        logger.info("Whisper model loaded successfully.")

    def record(self, duration: float = 5.0) -> np.ndarray:
        """Record audio from the default microphone.

        Args:
            duration: Recording duration in seconds.

        Returns:
            1D numpy float32 array of audio samples.
        """
        import sounddevice as sd

        logger.info("Recording microphone for %.1fs...", duration)
        audio = sd.rec(
            int(duration * self.sample_rate),
            samplerate=self.sample_rate,
            channels=1,
            dtype=np.float32,
        )
        sd.wait()
        logger.info("Recording complete.")
        return audio.flatten()

    def record_until_silence(
        self,
        silence_threshold: float = 0.01,
        silence_duration: float = 1.5,
        max_duration: float = 30.0,
        chunk_duration: float = 0.5,
    ) -> np.ndarray:
        """Record audio until silence is detected (Voice Activity Detection).

        Continuously records in chunks and stops when the audio energy
        drops below the threshold for `silence_duration` seconds.

        Args:
            silence_threshold: RMS energy below which audio is considered silence.
            silence_duration: How long silence must persist to stop recording.
            max_duration: Maximum recording duration (safety limit).
            chunk_duration: Size of each recording chunk in seconds.

        Returns:
            1D numpy float32 array of audio samples.
        """
        import sounddevice as sd

        logger.info("Recording until silence detected...")
        chunk_size = int(chunk_duration * self.sample_rate)
        chunks = []
        silent_time = 0.0
        total_time = 0.0

        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype=np.float32,
            blocksize=chunk_size,
        ) as stream:
            while total_time < max_duration:
                audio_chunk, overflowed = stream.read(chunk_size)
                if overflowed:
                    logger.warning("Audio buffer overflow detected")

                chunk_flat = audio_chunk.flatten()
                chunks.append(chunk_flat)

                rms = float(np.sqrt(np.mean(chunk_flat**2)))
                if rms < silence_threshold:
                    silent_time += chunk_duration
                else:
                    silent_time = 0.0

                total_time += chunk_duration

                if silent_time >= silence_duration and total_time > (silence_duration + 0.5):
                    logger.info("Silence detected after %.1fs", total_time)
                    break

        if not chunks:
            return np.array([], dtype=np.float32)

        audio = np.concatenate(chunks)
        logger.info("Recorded %.1fs of audio", len(audio) / self.sample_rate)
        return audio

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe audio array to text.

        Args:
            audio: 1D numpy float32 array at 16kHz.

        Returns:
            Transcribed text string.
        """
        self._ensure_model()

        if len(audio) == 0:
            return ""

        segments, info = self._model.transcribe(audio, beam_size=5)

        text_parts = []
        for segment in segments:
            text_parts.append(segment.text.strip())

        result = " ".join(text_parts).strip()
        logger.info(
            "Transcription: '%s' (lang=%s, prob=%.2f)",
            result,
            info.language,
            info.language_probability,
        )
        return result

    def listen_and_transcribe(self, duration: float = 5.0) -> str:
        """Record from microphone and transcribe in one call.

        Args:
            duration: Recording duration in seconds.

        Returns:
            Transcribed text string.
        """
        audio = self.record(duration)
        return self.transcribe(audio)

    def listen_until_silence_and_transcribe(self, **kwargs) -> str:
        """Record until silence and transcribe in one call.

        Returns:
            Transcribed text string.
        """
        audio = self.record_until_silence(**kwargs)
        return self.transcribe(audio)
