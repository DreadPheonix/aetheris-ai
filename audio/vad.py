"""Voice Activity Detection utilities."""
import logging
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)

class VoiceActivityDetector:
    """Simple energy-based voice activity detector."""
    
    def __init__(
        self,
        energy_threshold: float = 0.01,
        sample_rate: int = 16000,
    ):
        self.energy_threshold = energy_threshold
        self.sample_rate = sample_rate
        self._calibrated = False
        self._noise_floor = 0.0
    
    def calibrate(self, ambient_audio: np.ndarray) -> float:
        """Calibrate the noise floor from ambient audio.
        
        Args:
            ambient_audio: A few seconds of ambient noise.
            
        Returns:
            The calculated noise floor.
        """
        self._noise_floor = np.sqrt(np.mean(ambient_audio ** 2)) * 2
        self._calibrated = True
        threshold = max(self._noise_floor, self.energy_threshold)
        logger.info(f"VAD calibrated: noise_floor={self._noise_floor:.4f}, threshold={threshold:.4f}")
        return threshold
    
    def is_speech(self, audio_chunk: np.ndarray) -> bool:
        """Check if an audio chunk contains speech.
        
        Args:
            audio_chunk: Audio samples to analyze.
            
        Returns:
            True if speech is detected.
        """
        rms = np.sqrt(np.mean(audio_chunk ** 2))
        threshold = max(self._noise_floor, self.energy_threshold) if self._calibrated else self.energy_threshold
        return rms > threshold
    
    def get_energy(self, audio_chunk: np.ndarray) -> float:
        """Get the RMS energy of an audio chunk.
        
        Args:
            audio_chunk: Audio samples.
            
        Returns:
            RMS energy value.
        """
        return float(np.sqrt(np.mean(audio_chunk ** 2)))
