"""Text-to-Speech module using Kokoro TTS (supports both PyTorch and ONNX)."""

import io
import logging
from pathlib import Path
from typing import Generator, Optional

import numpy as np
import sounddevice as sd
import soundfile as sf

logger = logging.getLogger(__name__)


class TextToSpeech:
    """Handles text-to-speech synthesis using Kokoro TTS.

    Kokoro is an 82M parameter TTS model that runs efficiently on CPU.
    It produces high-quality, emotive human speech at 24kHz.
    Supports both PyTorch (kokoro) and ONNX (kokoro-onnx) runtimes.
    """

    def __init__(
        self,
        voice: str = "af_heart",
        speed: float = 1.0,
        lang_code: str = "a",
        sample_rate: int = 24000,
    ) -> None:
        """Initialize the TTS engine.

        Args:
            voice: Kokoro voice name (e.g. 'af_heart', 'af_bella', 'am_adam').
            speed: Speech speed multiplier.
            lang_code: Language code ('a' = American English, 'b' = British English).
            sample_rate: Output sample rate (Kokoro uses 24kHz).
        """
        self.voice = voice
        self.speed = speed
        self.lang_code = lang_code
        self.sample_rate = sample_rate
        self._engine_type: Optional[str] = None
        self._pipeline = None  # Lazy load
        logger.info(
            "TTS initialized: voice=%s, speed=%.1f, lang=%s",
            voice,
            speed,
            lang_code,
        )

    def _ensure_pipeline(self) -> None:
        """Lazy-load the Kokoro TTS engine on first use."""
        if self._pipeline is not None:
            return

        # Attempt 1: Kokoro ONNX Runtime
        try:
            from kokoro_onnx import Kokoro

            model_dir = Path.home() / ".cache" / "kokoro"
            model_dir.mkdir(parents=True, exist_ok=True)
            model_path = model_dir / "kokoro-v1.0.onnx"
            voices_path = model_dir / "voices-v1.0.bin"

            # Auto-download ONNX weights if not present
            if not model_path.exists() or not voices_path.exists():
                logger.info("Downloading Kokoro ONNX weights to %s...", model_dir)
                import urllib.request

                base_url = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
                if not model_path.exists():
                    urllib.request.urlretrieve(f"{base_url}/kokoro-v1.0.onnx", str(model_path))
                if not voices_path.exists():
                    urllib.request.urlretrieve(f"{base_url}/voices-v1.0.bin", str(voices_path))

            self._pipeline = Kokoro(str(model_path), str(voices_path))
            self._engine_type = "onnx"
            logger.info("Kokoro ONNX TTS engine loaded.")
            return
        except ImportError:
            pass
        except Exception as e:
            logger.warning("Could not initialize Kokoro ONNX: %s. Trying PyTorch...", e)

        # Attempt 2: Kokoro PyTorch
        try:
            from kokoro import KPipeline

            self._pipeline = KPipeline(lang_code=self.lang_code)
            self._engine_type = "pytorch"
            logger.info("Kokoro PyTorch TTS pipeline loaded.")
            return
        except ImportError:
            pass

        raise RuntimeError(
            "Neither 'kokoro-onnx' nor 'kokoro' is installed. "
            "Install one via: pip install kokoro-onnx OR pip install kokoro"
        )

    def synthesize(self, text: str) -> np.ndarray:
        """Synthesize text to audio.

        Args:
            text: Text to convert to speech.

        Returns:
            1D numpy float32 array of audio samples at 24kHz.
        """
        self._ensure_pipeline()

        if not text.strip():
            return np.array([], dtype=np.float32)

        if self._engine_type == "onnx":
            samples, _ = self._pipeline.create(text, voice=self.voice, speed=self.speed)
            return samples.astype(np.float32)
        else:
            chunks = []
            generator = self._pipeline(text, voice=self.voice, speed=self.speed)
            for gs, ps, audio in generator:
                if audio is not None:
                    chunks.append(audio)
            if not chunks:
                return np.array([], dtype=np.float32)
            return np.concatenate(chunks).astype(np.float32)

    def synthesize_streaming(self, text: str) -> Generator[np.ndarray, None, None]:
        """Synthesize text to audio in streaming chunks.

        Args:
            text: Text to convert to speech.

        Yields:
            numpy float32 arrays of audio chunks.
        """
        self._ensure_pipeline()

        if not text.strip():
            return

        if self._engine_type == "onnx":
            # ONNX yields the whole sentence array rapidly
            yield self.synthesize(text)
        else:
            generator = self._pipeline(text, voice=self.voice, speed=self.speed)
            for gs, ps, audio in generator:
                if audio is not None:
                    yield audio.astype(np.float32)

    def speak(self, text: str) -> None:
        """Synthesize and immediately play text through speakers.

        Args:
            text: Text to speak aloud.
        """
        audio = self.synthesize(text)
        if len(audio) > 0:
            logger.info("Playing audio through speakers...")
            sd.play(audio, samplerate=self.sample_rate)
            sd.wait()
            logger.info("Playback complete.")

    def save_to_file(self, text: str, filepath: str) -> str:
        """Synthesize text and save to a WAV file.

        Args:
            text: Text to convert.
            filepath: Output file path.

        Returns:
            The filepath of the saved audio.
        """
        audio = self.synthesize(text)
        if len(audio) > 0:
            sf.write(filepath, audio, self.sample_rate)
            logger.info("Saved audio to %s", filepath)
        return filepath

    def synthesize_to_bytes(self, text: str) -> bytes:
        """Synthesize text and return as WAV bytes (for HTTP responses).

        Args:
            text: Text to convert.

        Returns:
            WAV file bytes.
        """
        audio = self.synthesize(text)
        if len(audio) == 0:
            return b""

        buffer = io.BytesIO()
        sf.write(buffer, audio, self.sample_rate, format="WAV")
        buffer.seek(0)
        return buffer.read()
