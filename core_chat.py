#!/usr/bin/env python3
"""Standalone CLI chat script for testing the AI Companion without the API.

Usage:
    python core_chat.py

Commands:
    /memories  — dump all stored memories for the current user
    /clear     — clear the short-term conversation history
    /quit      — exit the chat
"""

import logging
import sys

from config import COMPANION_NAME, USER_ID
from companion import Companion
from memory import CompanionMemory

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------

BANNER = f"""
╔══════════════════════════════════════════╗
║   ✦  {COMPANION_NAME} — AI Companion  ✦       ║
╠══════════════════════════════════════════╣
║  Commands:                               ║
║    /memories  — show stored memories     ║
║    /clear     — clear conversation       ║
║    /quit      — exit                     ║
╚══════════════════════════════════════════╝
"""


def main() -> None:
    """Run the interactive CLI chat loop."""
    print(BANNER)

    user_id = USER_ID
    print(f"  User ID: {user_id}")
    print(f"  (set COMPANION_USER_ID env var to change)\n")

    # Initialise components
    print("  Initialising memory…", end=" ", flush=True)
    memory = CompanionMemory()
    print("done.")

    print(f"  Initialising {COMPANION_NAME}…", end=" ", flush=True)
    companion = Companion(memory=memory)
    print("done.\n")

    print(f"{COMPANION_NAME}: Hey! I'm here whenever you want to talk. 💬\n")

    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except EOFError:
                # Handles piped input ending
                break

            if not user_input:
                continue

            # ----- Slash commands ----- #

            if user_input.lower() == "/quit":
                print(f"\n{COMPANION_NAME}: Take care! Talk to you soon. ✨")
                break

            if user_input.lower() == "/memories":
                memories = memory.get_all(user_id=user_id)
                if memories:
                    print(f"\n📝  Memories for '{user_id}':")
                    for i, mem in enumerate(memories, 1):
                        print(f"  {i}. {mem}")
                else:
                    print("\n📝  No memories stored yet.")
                print()
                continue

            if user_input.lower() == "/clear":
                companion.clear_history(user_id=user_id)
                print("  ✓ Conversation history cleared.\n")
                continue

            # ----- Normal chat ----- #

            print(f"\n{COMPANION_NAME}: ", end="", flush=True)
            for chunk in companion.chat(user_input, user_id=user_id):
                sys.stdout.write(chunk)
                sys.stdout.flush()
            print("\n")

    except KeyboardInterrupt:
        print(f"\n\n{COMPANION_NAME}: Caught you sneaking out! Take care. 👋")
        sys.exit(0)


if __name__ == "__main__":
    main()
