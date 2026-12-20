#!/usr/bin/env bash
# ==============================================================================
# Aetheris Launcher Script
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Load optional local .env overrides
if [ -f ".env" ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

# 1. Activate Virtual Environment
if [ -d "venv" ]; then
    source venv/bin/activate
else
    echo "❌ Error: Virtual environment 'venv' not found in $SCRIPT_DIR"
    exit 1
fi

OLLAMA_URL="${OLLAMA_BASE_URL:-http://localhost:11434}"

# 2. Check Ollama Status
if ! curl -s "${OLLAMA_URL}/api/tags" > /dev/null 2>&1; then
    echo "⚠️  Warning: Ollama does not seem to be responding on ${OLLAMA_URL}"
    echo "   Please make sure Ollama is running: systemctl start ollama (or ollama serve)"
    echo ""
fi

# 3. Parse Mode
MODE="${1:-web}"

if [ "$MODE" == "--cli" ] || [ "$MODE" == "cli" ]; then
    echo "🚀 Starting Aetheris in CLI Terminal Mode..."
    python3 core_chat.py
else
    HOST="${COMPANION_HOST:-127.0.0.1}"
    PORT="${COMPANION_PORT:-8000}"
    MODEL="${COMPANION_LLM_MODEL:-llama3.1:8b-instruct-q4_K_M}"
    echo "=========================================================="
    echo "  ✨ Aetheris — Local Voice-Enabled AI Companion"
    echo "=========================================================="
    echo "  🌐 Web UI:       http://${HOST}:${PORT}"
    echo "  📡 API Docs:     http://${HOST}:${PORT}/docs"
    echo "  🧠 Brain:        ${MODEL} via Ollama"
    echo "  💾 Memory:       Mem0 + ChromaDB + Nomic Embeddings"
    echo "  🎙️ Audio:        faster-whisper (CPU) + Kokoro (CPU)"
    echo "=========================================================="
    echo ""
    python3 -m uvicorn api:app --host "$HOST" --port "$PORT"
fi
