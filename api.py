"""FastAPI server exposing the AI Companion over HTTP, WebSocket, and Web UI.

Endpoints:
    GET    /                   — Modern Web UI
    POST   /chat               — Real-time SSE streaming chat
    POST   /chat/sync          — Synchronous (full response) chat
    GET    /health              — System health check
    GET    /memories/{user_id}  — List all memories for a user
    DELETE /memories/{user_id}  — Clear all memories for a user
    WS     /ws/chat             — Real-time bidirectional WebSocket chat
    POST   /audio/transcribe    — Speech-to-text audio file transcription
    POST   /audio/synthesize    — Text-to-speech audio synthesis
"""

import asyncio
import json
import logging
import threading
from contextlib import asynccontextmanager
import io
from pathlib import Path
from typing import AsyncGenerator
from urllib.parse import urlparse
import uuid

import requests as http_requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from companion import Companion
from config import (
    API_HOST,
    API_PORT,
    BASE_DIR,
    COMPANION_NAME,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    OLLAMA_BASE_URL,
    USER_ID,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_MODEL_SIZE,
)
from memory import CompanionMemory, chunk_text
from audio.api_routes import router as audio_router, init_audio

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application state — populated during lifespan startup
# ---------------------------------------------------------------------------

_memory: CompanionMemory | None = None
_companion: Companion | None = None
_stt = None
_tts = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise shared resources on startup and tear down on shutdown."""
    global _memory, _companion, _stt, _tts
    logger.info("Starting AI Companion API…")

    # 1. Initialise memory and core chat engine
    _memory = CompanionMemory()
    _companion = Companion(memory=_memory)
    logger.info("Companion '%s' is ready.", COMPANION_NAME)

    # 2. Lazily attempt to initialize Audio components
    try:
        from audio.stt import SpeechToText
        from audio.tts import TextToSpeech

        _stt = SpeechToText(
            model_size=WHISPER_MODEL_SIZE,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
        )
        _tts = TextToSpeech()
        init_audio(_stt, _tts)
        logger.info("Audio pipeline initialized (CPU mode).")
    except Exception as e:
        logger.warning(
            "Audio pipeline not available yet (%s). Text and Web UI are fully operational.", e
        )

    yield

    logger.info("Shutting down AI Companion API.")


app = FastAPI(
    title=f"{COMPANION_NAME} — Local AI Companion API",
    version="1.0.0",
    lifespan=lifespan,
)

# Include audio router
app.include_router(audio_router)

# Mount frontend directory for static assets
FRONTEND_DIR = Path(BASE_DIR) / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    """Payload for chat endpoints."""
    message: str
    user_id: str = USER_ID


class ChatSyncResponse(BaseModel):
    """Payload returned by the synchronous chat endpoint."""
    response: str


class HealthResponse(BaseModel):
    """Payload returned by the health endpoint."""
    status: str
    companion: str
    ollama_reachable: bool
    audio_enabled: bool


class MemoriesResponse(BaseModel):
    """Payload returned by the memories list endpoint."""
    user_id: str
    memories: list[str]


class UploadResponse(BaseModel):
    """Payload returned by the document upload and upload status endpoints."""
    status: str
    job_id: str
    filename: str
    chunks: int
    ingested_chunks: int = 0
    message: str
    error: str | None = None


_upload_jobs: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_companion() -> Companion:
    """Return the initialised Companion or raise 503."""
    if _companion is None:
        raise HTTPException(status_code=503, detail="Companion not initialised yet.")
    return _companion


def _get_memory() -> CompanionMemory:
    """Return the initialised CompanionMemory or raise 503."""
    if _memory is None:
        raise HTTPException(status_code=503, detail="Memory backend not initialised yet.")
    return _memory


def _ollama_reachable() -> bool:
    """Check whether Ollama is reachable."""
    try:
        resp = http_requests.get(f"{OLLAMA_BASE_URL}/api/version", timeout=3)
        return resp.status_code == 200
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Web UI Routes
# ---------------------------------------------------------------------------


@app.get("/")
async def serve_index():
    """Serve the companion web UI."""
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(
            index_file,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    return {"message": f"{COMPANION_NAME} API is running. Frontend not found at {FRONTEND_DIR}."}


@app.get("/style.css")
async def serve_css():
    """Serve style.css fallback."""
    css_file = FRONTEND_DIR / "style.css"
    if css_file.exists():
        return FileResponse(
            css_file,
            media_type="text/css",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    raise HTTPException(status_code=404, detail="style.css not found")


@app.get("/app.js")
async def serve_js():
    """Serve app.js fallback."""
    js_file = FRONTEND_DIR / "app.js"
    if js_file.exists():
        return FileResponse(
            js_file,
            media_type="application/javascript",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    raise HTTPException(status_code=404, detail="app.js not found")


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Return system health information."""
    return HealthResponse(
        status="ok",
        companion=COMPANION_NAME,
        ollama_reachable=_ollama_reachable(),
        audio_enabled=(_stt is not None and _tts is not None),
    )


@app.post("/chat")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    """Stream a chat response as Server-Sent Events (SSE) in real time.

    Tokens are streamed to the client as soon as Ollama generates them.
    """
    companion = _get_companion()

    async def _event_generator() -> AsyncGenerator[str, None]:
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def _worker():
            try:
                for chunk in companion.chat(req.message, user_id=req.user_id):
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=_worker, daemon=True).start()

        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, Exception):
                error_payload = json.dumps({"error": str(item)})
                yield f"data: {error_payload}\n\n"
                break
            # Send both 'content' and 'text' for client compatibility
            payload = json.dumps({"content": item, "text": item})
            yield f"data: {payload}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/chat/sync", response_model=ChatSyncResponse)
async def chat_sync(req: ChatRequest) -> ChatSyncResponse:
    """Return the full chat response synchronously."""
    companion = _get_companion()
    loop = asyncio.get_running_loop()
    response_text = await loop.run_in_executor(
        None, lambda: companion.chat_sync(req.message, user_id=req.user_id)
    )
    return ChatSyncResponse(response=response_text)


@app.get("/memories/{user_id}", response_model=MemoriesResponse)
async def list_memories(user_id: str) -> MemoriesResponse:
    """List all stored memories for a user."""
    mem = _get_memory()
    memories = mem.get_all(user_id=user_id)
    return MemoriesResponse(user_id=user_id, memories=memories)


@app.delete("/memories/{user_id}")
async def clear_memories(user_id: str) -> dict:
    """Delete all memories for a user."""
    mem = _get_memory()
    mem.delete_all(user_id=user_id)
    return {"status": "ok", "detail": f"All memories deleted for user '{user_id}'."}


def _extract_upload_text(ext: str, content_bytes: bytes) -> str:
    if ext == ".txt":
        return content_bytes.decode("utf-8", errors="replace").strip()
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content_bytes))
    pages = [p.extract_text() for p in reader.pages]
    return "\n\n".join(t for t in pages if t).strip()


@app.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    user_id: str = Form(USER_ID),
) -> UploadResponse | JSONResponse:
    """Accept .txt or .pdf files up to MAX_UPLOAD_MB and queue RAG ingestion."""
    filename = file.filename or "unknown_file"
    ext = Path(filename).suffix.lower()

    if ext not in (".txt", ".pdf"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Only .txt and .pdf files are supported.",
        )

    content_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File is too large. Maximum allowed size is {MAX_UPLOAD_MB} MB.",
        )

    loop = asyncio.get_running_loop()
    try:
        extracted_text = await loop.run_in_executor(None, _extract_upload_text, ext, content_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse {ext} file: {e}")

    chunks = chunk_text(extracted_text)
    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file contains no readable text content (scanned or image-only PDFs are not supported).",
        )

    mem = _get_memory()
    job_id = uuid.uuid4().hex[:12]
    job = {
        "status": "processing",
        "job_id": job_id,
        "filename": filename,
        "chunks": len(chunks),
        "ingested_chunks": 0,
        "message": f"Queued {len(chunks)} chunks from '{filename}' for background ingestion.",
        "error": None,
    }
    _upload_jobs[job_id] = job
    if len(_upload_jobs) > 50:
        _upload_jobs.pop(next(iter(_upload_jobs)))

    def _on_progress(done_count: int) -> None:
        job["ingested_chunks"] = done_count

    future = mem.add_document(
        text=extracted_text,
        user_id=user_id,
        filename=filename,
        wait=False,
        on_progress=_on_progress,
        chunks=chunks,
    )

    def _on_done(fut) -> None:
        exc = fut.exception()
        if exc:
            job["status"] = "failed"
            job["error"] = str(exc)
            job["message"] = f"Failed to ingest '{filename}': {exc}"
        else:
            stored = fut.result() or 0
            job["ingested_chunks"] = stored
            job["status"] = "ok" if stored > 0 else "failed"
            job["message"] = f"Successfully ingested {stored} chunks from '{filename}' into memory."

    if future is not None:
        future.add_done_callback(_on_done)
        if len(chunks) <= 10:
            try:
                stored = await asyncio.wait_for(asyncio.wrap_future(future), timeout=2.0) or 0
                job["ingested_chunks"] = stored
                job["status"] = "ok" if stored > 0 else "failed"
                job["message"] = f"Successfully ingested {stored} chunks from '{filename}' into memory."
            except asyncio.TimeoutError:
                pass

    if job["status"] == "ok":
        return UploadResponse(**job)
    return JSONResponse(status_code=202, content=job)


@app.get("/upload/{job_id}", response_model=UploadResponse)
async def upload_status(job_id: str) -> UploadResponse:
    """Return background ingestion progress for an uploaded document."""
    job = _upload_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Upload job not found.")
    return UploadResponse(**job)


# ---------------------------------------------------------------------------
# WebSocket Endpoint
# ---------------------------------------------------------------------------


@app.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket) -> None:
    """Bidirectional WebSocket chat endpoint with true real-time streaming.

    Expects JSON messages:
        {"type": "text" | "audio_transcription", "content": str, "user_id": str}

    Sends back JSON messages:
        {"type": "chunk", "content": str, "text": str}
        {"type": "done"}
        {"type": "error", "content": str, "detail": str}
    """
    origin = websocket.headers.get("origin")
    host = websocket.headers.get("host")
    if origin and urlparse(origin).netloc != host:
        await websocket.close(code=1008)
        return

    await websocket.accept()
    companion = _get_companion()

    pending: list[str] = []
    cancel_event: threading.Event | None = None
    try:
        while True:
            raw = pending.pop(0) if pending else await websocket.receive_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "content": "Invalid JSON.", "detail": "Invalid JSON."})
                continue

            msg_type = data.get("type", "text")
            content = data.get("content", "")
            user_id = data.get("user_id") or USER_ID

            if not content:
                await websocket.send_json({"type": "error", "content": "Empty content.", "detail": "Empty content."})
                continue

            if msg_type not in ("text", "audio_transcription"):
                await websocket.send_json(
                    {"type": "error", "content": f"Unsupported message type: {msg_type}", "detail": f"Unsupported message type: {msg_type}"}
                )
                continue

            cancel_event = threading.Event()
            queue: asyncio.Queue = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def _ws_worker():
                try:
                    for chunk in companion.chat(content, user_id=user_id, cancel_event=cancel_event):
                        loop.call_soon_threadsafe(queue.put_nowait, chunk)
                except Exception as exc:
                    loop.call_soon_threadsafe(queue.put_nowait, exc)
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            threading.Thread(target=_ws_worker, daemon=True).start()

            async def _watch_disconnect():
                while not cancel_event.is_set():
                    msg = await websocket.receive()
                    if msg.get("type") == "websocket.disconnect":
                        cancel_event.set()
                        return
                    if "text" in msg:
                        pending.append(msg["text"])

            watcher = asyncio.create_task(_watch_disconnect())
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    if isinstance(item, Exception):
                        await websocket.send_json({"type": "error", "content": str(item), "detail": str(item)})
                        break
                    await websocket.send_json({"type": "chunk", "content": item, "text": item})
                if not cancel_event.is_set():
                    await websocket.send_json({"type": "done"})
            except (WebSocketDisconnect, Exception):
                cancel_event.set()
                raise
            finally:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)

            if cancel_event.is_set():
                break

    except WebSocketDisconnect:
        if cancel_event is not None:
            cancel_event.set()
        logger.info("WebSocket client disconnected.")
    except Exception:
        logger.exception("WebSocket error.")
        try:
            await websocket.send_json({"type": "error", "content": "Internal server error.", "detail": "Internal server error."})
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    uvicorn.run(
        "api:app",
        host=API_HOST,
        port=API_PORT,
        reload=False,
        log_level="info",
    )
