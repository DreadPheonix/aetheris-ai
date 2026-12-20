"""Memory management module using Mem0 + ChromaDB + Ollama.

Provides persistent long-term memory for the AI Companion by storing
conversation turns and document chunks with timezone-aware timestamps.
"""

from concurrent.futures import Future
from datetime import datetime, timezone
import logging
import queue
import threading
from typing import Any, Callable, List, Optional

from mem0 import Memory

from config import (
    EMBED_MODEL,
    LLM_KEEP_ALIVE,
    LLM_MODEL,
    LLM_NUM_CTX,
    MEMORY_COLLECTION,
    MEMORY_DB_PATH,
    MEMORY_TOP_K,
    OLLAMA_BASE_URL,
)

logger = logging.getLogger(__name__)


def local_now() -> datetime:
    """Return the current timezone-aware local datetime."""
    return datetime.now().astimezone()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Split text into overlapping chunks for vector embedding."""
    text = text.strip()
    if not text:
        return []

    chunks: List[str] = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        start += chunk_size - overlap
    return chunks


def _parse_ts(raw: str, assume_utc: bool = False) -> Optional[str]:
    raw_clean = raw.strip()
    if len(raw_clean) == 10 and raw_clean[4] == "-" and raw_clean[7] == "-":
        return raw_clean
    try:
        dt = datetime.fromisoformat(raw_clean.replace("Z", "+00:00"))
    except ValueError:
        return raw_clean
    if dt.tzinfo is None:
        dt = (dt.replace(tzinfo=timezone.utc) if assume_utc else dt).astimezone()
    else:
        dt = dt.astimezone()
    return dt.strftime("%Y-%m-%d %H:%M %Z").strip()


def _format_memory_item(item: Any) -> str:
    """Extract memory text and prefix with its local-timezone timestamp."""
    if isinstance(item, str):
        return item
    if not isinstance(item, dict):
        return str(item)

    mem_text = item.get("memory", "")
    if not mem_text:
        return ""

    meta = item.get("metadata") or {}
    if meta.get("timestamp"):
        display_ts = _parse_ts(str(meta["timestamp"]), assume_utc=False)
    elif meta.get("date"):
        display_ts = str(meta["date"]).strip()
    elif item.get("created_at"):
        display_ts = _parse_ts(str(item["created_at"]), assume_utc=True)
    else:
        display_ts = None

    if display_ts and not mem_text.startswith(f"[{display_ts}]"):
        return f"[{display_ts}] {mem_text}"
    return mem_text


def _extract_memories(results: Any) -> List[str]:
    raw_items = (
        results.get("results", [])
        if isinstance(results, dict)
        else (results if isinstance(results, list) else [])
    )
    return [m for item in raw_items if (m := _format_memory_item(item))]


class CompanionMemory:
    """Thread-safe Mem0 wrapper using one background writer queue."""

    def __init__(self) -> None:
        config = {
            "vector_store": {
                "provider": "chroma",
                "config": {
                    "collection_name": MEMORY_COLLECTION,
                    "path": MEMORY_DB_PATH,
                },
            },
            "llm": {
                "provider": "ollama",
                "config": {
                    "model": LLM_MODEL,
                    "ollama_base_url": OLLAMA_BASE_URL,
                },
            },
            "embedder": {
                "provider": "ollama",
                "config": {
                    "model": EMBED_MODEL,
                    "ollama_base_url": OLLAMA_BASE_URL,
                },
            },
        }

        try:
            self._memory = Memory.from_config(config)
            self._patch_mem0_ollama_ctx()
            logger.info("CompanionMemory initialised successfully.")
        except Exception:
            logger.exception("Failed to initialise Mem0 Memory — memory features will be unavailable.")
            self._memory = None

        # Single writer thread prevents concurrent ChromaDB/SQLite/Mem0 writes.
        self._write_queue: queue.Queue = queue.Queue()
        self._writer = threading.Thread(target=self._writer_loop, name="memory-writer", daemon=True)
        self._writer.start()

    def _patch_mem0_ollama_ctx(self) -> None:
        """Ensure Mem0's Ollama calls match LLM_NUM_CTX and LLM_KEEP_ALIVE."""
        llm_client = getattr(getattr(self._memory, "llm", None), "client", None)
        if llm_client is not None and hasattr(llm_client, "chat"):
            orig_chat = llm_client.chat

            def _chat_with_ctx(*args: Any, **kwargs: Any) -> Any:
                opts = dict(kwargs.get("options") or {})
                opts.setdefault("num_ctx", LLM_NUM_CTX)
                kwargs["options"] = opts
                kwargs.setdefault("keep_alive", LLM_KEEP_ALIVE)
                return orig_chat(*args, **kwargs)

            llm_client.chat = _chat_with_ctx

        emb_client = getattr(getattr(self._memory, "embedding_model", None), "client", None)
        if emb_client is not None and hasattr(emb_client, "embed"):
            orig_embed = emb_client.embed

            def _embed_with_keep_alive(*args: Any, **kwargs: Any) -> Any:
                kwargs.setdefault("keep_alive", LLM_KEEP_ALIVE)
                return orig_embed(*args, **kwargs)

            emb_client.embed = _embed_with_keep_alive

    def _writer_loop(self) -> None:
        while True:
            fn, future = self._write_queue.get()
            try:
                res = fn()
                if future is not None:
                    future.set_result(res)
            except Exception as exc:
                logger.exception("Memory writer task failed.")
                if future is not None:
                    future.set_exception(exc)
            finally:
                self._write_queue.task_done()

    def _enqueue(self, fn: Callable[[], Any], wait: bool = True) -> Any:
        if self._memory is None:
            return None
        future: Future = Future()
        self._write_queue.put((fn, future))
        return future.result() if wait else future

    def add_conversation(
        self,
        user_msg: str,
        assistant_msg: str,
        user_id: str,
        timestamp: Optional[str] = None,
        date: Optional[str] = None,
        wait: bool = True,
    ) -> Any:
        """Queue a conversation turn for extraction and storage in memory."""
        if self._memory is None:
            logger.warning("Memory backend unavailable — skipping add_conversation.")
            return None

        now = local_now()
        current_time = timestamp or now.isoformat(timespec="seconds")
        current_date = date or now.strftime("%Y-%m-%d")
        messages = [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]
        metadata = {"timestamp": current_time, "date": current_date}

        def _write() -> Any:
            return self._memory.add(messages, user_id=user_id, metadata=metadata)

        return self._enqueue(_write, wait=wait)

    def add_document(
        self,
        text: str,
        user_id: str,
        filename: str = "",
        chunk_size: int = 500,
        overlap: int = 50,
        wait: bool = True,
        on_progress: Optional[Callable[[int], None]] = None,
        chunks: Optional[List[str]] = None,
    ) -> Any:
        """Chunk and embed a document into memory via the single writer queue."""
        if self._memory is None:
            logger.warning("Memory backend unavailable — skipping add_document.")
            return 0 if wait else None

        doc_chunks = chunks if chunks is not None else chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        if not doc_chunks:
            return 0 if wait else None

        now = local_now()
        current_time = now.isoformat(timespec="seconds")
        current_date = now.strftime("%Y-%m-%d")

        def _write_doc() -> int:
            stored = 0
            for idx, chunk in enumerate(doc_chunks):
                chunk_content = f"[{filename}] {chunk}" if filename else chunk
                try:
                    self._memory.add(
                        chunk_content,
                        user_id=user_id,
                        metadata={
                            "source": filename,
                            "chunk_index": idx,
                            "timestamp": current_time,
                            "date": current_date,
                        },
                        infer=False,
                    )
                    stored += 1
                    if on_progress is not None:
                        on_progress(stored)
                except Exception:
                    logger.exception("Failed to store chunk %d for file '%s'.", idx, filename)
            logger.info("Ingested %d/%d chunks for file '%s' (user: %s).", stored, len(doc_chunks), filename, user_id)
            return stored

        return self._enqueue(_write_doc, wait=wait)

    def search(self, query: str, user_id: str, top_k: int = MEMORY_TOP_K) -> List[str]:
        """Return relevant timestamp-formatted memory strings for *query*."""
        if self._memory is None:
            return []
        try:
            results = self._memory.search(query, filters={"user_id": user_id}, top_k=top_k)
            return _extract_memories(results)[:top_k]
        except Exception:
            logger.exception("Memory search failed for user '%s'.", user_id)
            return []

    def get_all(self, user_id: str) -> List[str]:
        """Return all stored memories for a user, annotated with local timestamps."""
        if self._memory is None:
            return []
        try:
            results = self._memory.get_all(filters={"user_id": user_id}, top_k=100)
            return _extract_memories(results)
        except Exception:
            logger.exception("Failed to retrieve all memories for user '%s'.", user_id)
            return []

    def delete_all(self, user_id: str) -> None:
        """Delete all memories for a user via the writer queue."""
        if self._memory is None:
            return
        self._enqueue(lambda: self._memory.delete_all(user_id=user_id), wait=True)
        logger.info("Deleted all memories for user '%s'.", user_id)
