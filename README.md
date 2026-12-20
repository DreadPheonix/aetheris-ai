# Aetheris

Self-hosted personal AI with time-aware memory, offline voice, and document RAG—optimized for 4GB VRAM

## Key Features

- **Local LLM Inference:** Runs locally via Ollama (`llama.cpp` backend), defaulting to `llama3.1:8b-instruct-q4_K_M` and configurable via `COMPANION_LLM_MODEL` to support quantized models such as **Bonsai 2 9B** over Ollama or a local `llama.cpp` server. Streams responses over `/api/chat` with client-disconnect cancellation and token-budgeted history trimming.
- **CPU-Offloaded Offline Voice:** `faster-whisper` (`base`, `int8` on CPU) handles Speech-to-Text while `kokoro-onnx` (`24 kHz`, CPU) synthesizes speech, keeping 100% of GPU VRAM free for the LLM. Includes Web Audio push-to-talk with a 400ms trailing syllable buffer.
- **Mem0 + ChromaDB Time-Aware Memory:** Extracts conversational facts in a serialized background writer thread (`memory-writer`) with timezone-aware local timestamps, converting legacy UTC entries cleanly on recall (`[YYYY-MM-DD HH:MM TZ]`) alongside live `Current System Time` injection.
- **Document RAG Upload:** Accepts `.txt` and text-based `.pdf` files via `POST /upload` (size-bounded with HTTP `413`, scanned-PDF detection via HTTP `400`, overlapping 500-character chunking, background embedding via `nomic-embed-text`, and job progress polling via `GET /upload/{job_id}`).

## Architecture & Hardware Target

- **Backend:** FastAPI + Uvicorn serving real-time WebSocket (`/ws/chat` with same-origin checks), SSE (`/chat`), synchronous chat (`/chat/sync`), memory endpoints (`/memories/{user_id}`), document RAG (`/upload`), audio routes (`/audio/transcribe`, `/audio/synthesize`), and the zero-build web UI.
- **Hardware Tuning (Arch Linux / NVIDIA RTX 3050 4 GB VRAM):** Binds `127.0.0.1:8000` by default with no wildcard CORS. Both chat inference and Mem0 background fact-extraction match `LLM_NUM_CTX = 2048` to avoid Ollama KV-cache reloads and reduce VRAM overflow.

## Project Structure

```text
.
├── api.py                 # FastAPI gateway, WS/SSE streaming, RAG upload & static UI
├── companion.py           # /api/chat streaming, LangChain system prompt, token-budget trimming
├── config.py              # Environment-backed configuration & 4GB VRAM defaults
├── core_chat.py           # Standalone interactive CLI client
├── memory.py              # Mem0 + ChromaDB wrapper, single-writer queue, tz-aware timestamps
├── audio/
│   ├── api_routes.py      # /audio/transcribe (numpy resampling) & /audio/synthesize
│   ├── stt.py             # CPU faster-whisper transcription & VAD recording
│   ├── tts.py             # CPU kokoro-onnx (with kokoro PyTorch fallback) synthesis
│   └── vad.py             # Energy-based Voice Activity Detection
├── frontend/
│   ├── index.html         # Zero-build SPA (chat, push-to-talk, memory drawer, file drop)
│   ├── style.css          # Dark/light system theme CSS
│   └── app.js             # WebSocket client, WAV encoder, upload & memory UI
├── tests/
│   └── test_smoke.py      # End-to-end unittest suite (imports, health, RAG, timestamps, trimming)
├── .env.example           # Placeholder environment template
├── requirements.txt       # Python package dependencies
└── run.sh                 # Launcher for Web UI (./run.sh) and CLI (./run.sh --cli)
```

## Prerequisites & Setup

1. **System packages (Arch Linux example):**
   ```bash
   sudo pacman -S python portaudio ollama-cuda   # or ollama for CPU-only hosts
   sudo systemctl enable --now ollama
   ```
2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```
3. **Install Python dependencies (plus optional Mem0 NLP lemmatization):**
   ```bash
   pip install -r requirements.txt
   pip install "mem0ai[nlp]"   # optional: silences Mem0 spaCy warnings
   ```
4. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
5. **Pull models into Ollama:**
   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3.1:8b-instruct-q4_K_M
   # Or import/pull Bonsai 2 9B (quantized GGUF) and set COMPANION_LLM_MODEL in .env:
   # ollama create bonsai-2-9b -f Modelfile
   ```

## Running Aetheris

- **Web UI & API (default `http://127.0.0.1:8000`):**
  ```bash
  ./run.sh
  ```
- **Terminal CLI Mode:**
  ```bash
  ./run.sh --cli
  ```
- **Smoke Tests:**
  ```bash
  ./venv/bin/python3 -m unittest tests/test_smoke.py
  ```

## Configuration & Performance Notes

- **Timeouts & Keep-Alive:** `COMPANION_TIMEOUT=300` prevents `ReadTimeout` errors on large prompts/CPU fallback; `COMPANION_KEEP_ALIVE=30m` keeps models resident in memory between turns.
- **4 GB VRAM Tuning (Ollama Service):** Set `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, and `OLLAMA_CONTEXT_LENGTH=2048` in Ollama's systemd environment override to shrink KV cache footprint and keep 4-bit quantized models fits within 4 GB VRAM. Ensure `ollama-cuda` (or Vulkan backend) is active so `ollama ps` reports GPU offload instead of `100% CPU`.
- **Same-Origin Microphone & Security:** Browsers only expose `navigator.mediaDevices` on `http://localhost`, `http://127.0.0.1`, or HTTPS. `/ws/chat` rejects cross-origin handshakes.

## License

MIT License — see [LICENSE](LICENSE).
