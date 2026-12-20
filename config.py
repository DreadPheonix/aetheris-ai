"""Central configuration for Aetheris."""

import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
MEMORY_DB_PATH = os.getenv("COMPANION_MEMORY_DB_PATH", str(BASE_DIR / "memory_db"))

# Ollama Configuration
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("COMPANION_LLM_MODEL", "llama3.1:8b-instruct-q4_K_M")
EMBED_MODEL = os.getenv("COMPANION_EMBED_MODEL", "nomic-embed-text")
LLM_NUM_CTX = int(os.getenv("COMPANION_NUM_CTX", "2048"))
LLM_TIMEOUT = int(os.getenv("COMPANION_TIMEOUT", "300"))
LLM_KEEP_ALIVE = os.getenv("COMPANION_KEEP_ALIVE", "30m")

# Memory Configuration
MEMORY_COLLECTION = os.getenv("COMPANION_MEMORY_COLLECTION", "companion_memory")
MEMORY_TOP_K = 3
USER_ID = os.getenv("COMPANION_USER_ID", "default_user")

# Server Configuration
API_HOST = os.getenv("COMPANION_HOST", "127.0.0.1")
API_PORT = int(os.getenv("COMPANION_PORT", "8000"))
MAX_UPLOAD_MB = int(os.getenv("COMPANION_MAX_UPLOAD_MB", "10"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# Audio Configuration (pinned to CPU to reserve VRAM for the LLM)
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "base")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
SAMPLE_RATE = 16000

# TTS Configuration
TTS_VOICE = os.getenv("TTS_VOICE", "af_heart")
TTS_SPEED = 1.0
TTS_SAMPLE_RATE = 24000

# Assistant Persona
COMPANION_NAME = os.getenv("COMPANION_NAME", "Aetheris")
