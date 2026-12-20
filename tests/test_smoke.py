"""End-to-end smoke tests for Aetheris AI Companion."""

import importlib
import io
import json
import re
import sys
from pathlib import Path
import unittest
import uuid

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402
from companion import Companion, _estimate_tokens  # noqa: E402
from config import LLM_NUM_CTX  # noqa: E402
from memory import _format_memory_item  # noqa: E402


class SmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.user_id = f"smoke_{uuid.uuid4().hex[:8]}"
        cls._ctx = TestClient(api.app)
        cls.client = cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        try:
            if api._memory is not None:
                api._memory._write_queue.join()
            cls.client.delete(f"/memories/{cls.user_id}")
        finally:
            cls._ctx.__exit__(None, None, None)

    def test_01_modules_import(self) -> None:
        for mod in (
            "config",
            "memory",
            "companion",
            "core_chat",
            "api",
            "audio.stt",
            "audio.tts",
            "audio.vad",
            "audio.api_routes",
        ):
            self.assertIsNotNone(importlib.import_module(mod))

    def test_02_health(self) -> None:
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["ollama_reachable"])

    def test_03_timestamp_format(self) -> None:
        local_item = {
            "memory": "User builds local tools",
            "metadata": {"timestamp": "2026-12-12T18:18:00+05:30"},
        }
        formatted = _format_memory_item(local_item)
        self.assertRegex(formatted, r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2} [^\]]+\] ")

        # Legacy pre-timestamp UTC record must convert cleanly to local time.
        legacy_utc = {"memory": "Legacy fact", "created_at": "2026-10-21T17:17:45+00:00"}
        legacy_fmt = _format_memory_item(legacy_utc)
        self.assertRegex(legacy_fmt, r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2} [^\]]+\] Legacy fact$")
        self.assertNotIn("2026-10-21 17:17", legacy_fmt)

    def test_04_oversized_history_prompt(self) -> None:
        comp = Companion(memory=api._get_memory())
        for i in range(40):
            comp._history.setdefault("hist_test", []).extend(
                [
                    {"role": "user", "content": f"old_turn_{i:02d}_" + "a" * 300},
                    {"role": "assistant", "content": f"old_reply_{i:02d}_" + "b" * 300},
                ]
            )
        msgs = comp._build_messages("Final question", "hist_test")
        est = sum(_estimate_tokens(m["content"]) for m in msgs)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("Current System Time:", msgs[0]["content"])
        self.assertEqual(msgs[1]["role"], "user")
        self.assertEqual(msgs[-1], {"role": "user", "content": "Final question"})
        self.assertNotIn("old_turn_00_", json.dumps(msgs))
        self.assertIn("old_turn_39_", json.dumps(msgs))
        self.assertLessEqual(est, LLM_NUM_CTX - 512)

    def test_05_upload_and_recall(self) -> None:
        passkey = "ZEBRA-9472"
        payload = f"Archive note: the observatory passkey is {passkey}.".encode()
        r = self.client.post(
            "/upload",
            files={"file": ("passkey.txt", io.BytesIO(payload), "text/plain")},
            data={"user_id": self.user_id},
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

        mem_r = self.client.get(f"/memories/{self.user_id}")
        self.assertEqual(mem_r.status_code, 200)
        memories = mem_r.json()["memories"]
        self.assertTrue(any(passkey in m for m in memories), f"Missing {passkey} in {memories}")
        self.assertTrue(all(re.match(r"^\[\d{4}-\d{2}-\d{2} ", m) for m in memories))

        chat_r = self.client.post(
            "/chat/sync",
            json={"message": "What is the observatory passkey in my archive note?", "user_id": self.user_id},
        )
        self.assertEqual(chat_r.status_code, 200)
        self.assertIn(passkey, chat_r.json()["response"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
