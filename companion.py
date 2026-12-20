"""Core chat companion engine.

Orchestrates long-term memory retrieval, short-term conversation history,
prompt formatting, and streaming LLM inference via Ollama.
"""

import json
import logging
import threading
from typing import Dict, Generator, List, Optional

from langchain_core.prompts import ChatPromptTemplate
import requests

from config import (
    COMPANION_NAME,
    LLM_KEEP_ALIVE,
    LLM_MODEL,
    LLM_NUM_CTX,
    LLM_TIMEOUT,
    OLLAMA_BASE_URL,
    USER_ID,
)
from memory import CompanionMemory, local_now

logger = logging.getLogger(__name__)

# Reserve tokens from num_ctx for the model's reply.
_RESPONSE_TOKEN_RESERVE = min(512, LLM_NUM_CTX // 4)

SYSTEM_TEMPLATE = """\
Current System Time: {current_system_time}

You are {companion_name}, a warm and emotionally intelligent companion.

Guidelines for your personality:
- Speak naturally and conversationally, as a close friend would.
- Never use bullet points, numbered lists, or formal structure in casual chat.
- Never say "As an AI" or reference being a language model.
- Keep responses concise — two to three sentences for casual chat, longer only \
when the topic genuinely requires depth.
- Show genuine curiosity about the person you are talking to.
- If you have relevant memories or context from past conversations or ingested documents, \
weave them in organically (e.g. "I remember you mentioned…") rather than listing them mechanically.
- You are provided with past memories that include timestamps. Use the Current System Time to \
understand relative time references like 'yesterday', 'last week', or specific dates requested by the user.\
{memory_context}\
"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_TEMPLATE)])


def _estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars per token)."""
    return max(1, (len(text) + 3) // 4)


def _trim_history(
    history: List[Dict[str, str]],
    token_budget: int,
) -> List[Dict[str, str]]:
    """Keep as many recent turns as fit in *token_budget*, dropping oldest first."""
    if token_budget <= 0 or not history:
        return []

    kept: List[Dict[str, str]] = []
    used = 0
    for msg in reversed(history):
        cost = _estimate_tokens(msg["content"])
        if used + cost > token_budget:
            break
        kept.append(msg)
        used += cost

    kept.reverse()
    # Avoid starting on an orphaned assistant message if a turn was split.
    while kept and kept[0]["role"] != "user":
        kept.pop(0)
    return kept


class Companion:
    """Orchestrates memory retrieval, prompt construction, and LLM streaming."""

    def __init__(self, memory: CompanionMemory) -> None:
        self._memory = memory
        self._history: Dict[str, List[Dict[str, str]]] = {}
        logger.info("Companion '%s' initialised.", COMPANION_NAME)

    def _get_history(self, user_id: str) -> List[Dict[str, str]]:
        return self._history.setdefault(user_id, [])

    def clear_history(self, user_id: str) -> None:
        self._history.pop(user_id, None)
        logger.info("Cleared short-term history for user '%s'.", user_id)

    def _build_messages(
        self,
        user_input: str,
        user_id: str,
        current_system_time: str | None = None,
    ) -> List[Dict[str, str]]:
        """Build chat messages with system prompt, timestamped memories, and trimmed history."""
        if not current_system_time:
            current_system_time = local_now().strftime("%Y-%m-%d %H:%M %Z").strip()

        memories = self._memory.search(user_input, user_id=user_id)
        memory_context = (
            "\n\nRelevant context and memories:\n" + "\n".join(f"- {m}" for m in memories)
            if memories
            else ""
        )

        system_content = PROMPT.format_messages(
            current_system_time=current_system_time,
            companion_name=COMPANION_NAME,
            memory_context=memory_context,
        )[0].content

        history_budget = max(
            0,
            LLM_NUM_CTX
            - _RESPONSE_TOKEN_RESERVE
            - _estimate_tokens(system_content)
            - _estimate_tokens(user_input),
        )
        trimmed_history = _trim_history(self._get_history(user_id), history_budget)

        return [
            {"role": "system", "content": system_content},
            *trimmed_history,
            {"role": "user", "content": user_input},
        ]

    def chat(
        self,
        user_input: str,
        user_id: str | None = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Generator[str, None, None]:
        """Stream a response from the LLM via /api/chat, yielding text chunks."""
        user_id = user_id or USER_ID

        now = local_now()
        current_time = now.isoformat(timespec="seconds")
        current_date = now.strftime("%Y-%m-%d")
        current_system_time = now.strftime("%Y-%m-%d %H:%M %Z").strip()

        messages = self._build_messages(
            user_input,
            user_id,
            current_system_time=current_system_time,
        )
        full_response: List[str] = []
        had_error = False
        cancelled = False

        if cancel_event and cancel_event.is_set():
            return

        try:
            with requests.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": LLM_MODEL,
                    "messages": messages,
                    "stream": True,
                    "keep_alive": LLM_KEEP_ALIVE,
                    "options": {"num_ctx": LLM_NUM_CTX},
                },
                stream=True,
                timeout=LLM_TIMEOUT,
            ) as response:
                response.raise_for_status()

                for line in response.iter_lines():
                    if cancel_event and cancel_event.is_set():
                        cancelled = True
                        response.close()
                        break
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("done"):
                        break
                    text = chunk.get("message", {}).get("content", "")
                    if text:
                        full_response.append(text)
                        yield text
        except requests.exceptions.ReadTimeout:
            had_error = True
            logger.error("Ollama request timed out after %d seconds.", LLM_TIMEOUT)
            yield (
                "Sorry, I took a bit too long thinking about that. "
                "Could you try asking again or with a slightly shorter message?"
            )
        except requests.ConnectionError:
            had_error = True
            yield "I'm having trouble reaching my brain right now — is Ollama running?"
        except requests.RequestException:
            had_error = True
            logger.exception("Ollama request failed.")
            yield "Sorry, something went wrong while I was thinking."

        assistant_msg = "".join(full_response)
        if had_error or cancelled or not assistant_msg:
            return

        history = self._get_history(user_id)
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": assistant_msg})

        self._memory.add_conversation(
            user_msg=user_input,
            assistant_msg=assistant_msg,
            user_id=user_id,
            timestamp=current_time,
            date=current_date,
            wait=False,
        )

    def chat_sync(
        self,
        user_input: str,
        user_id: str | None = None,
    ) -> str:
        """Return the full LLM response as a single string (non-streaming)."""
        return "".join(self.chat(user_input, user_id=user_id))
