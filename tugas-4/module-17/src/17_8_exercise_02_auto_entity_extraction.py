"""
Module 17 - Memory & State
Exercise 2: Automatic Entity Extraction in Conversation Loop

After each assistant response, runs EntityMemory.extract_and_update on the full
user+assistant exchange, then injects the updated entity context into the next system prompt.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from common_phase4 import (
    MODULE_17_DIR,
    chat_completion,
    get_openai_model,
    load_corpus_documents,
    load_phase4_env,
    load_phase4_module,
)

load_phase4_env()

_entity_mod = load_phase4_module("module-17/src/17_4_entity_memory.py")
_window_mod = load_phase4_module("module-17/src/17_2_window_memory.py")

EntityMemory = _entity_mod.EntityMemory
WindowMemory = _window_mod.WindowMemory


@dataclass
class TurnLog:
    turn_index: int
    user_message: str
    assistant_response: str
    system_prompt_used: str
    updated_entities: List[str]


class AutoEntityConversationLoop:
    """
    Conversation loop that injects known entity context into each system prompt
    and automatically extracts/updates entities after every assistant response.
    """

    def __init__(
        self,
        base_system_prompt: str = "You are a helpful AI assistant.",
        entity_memory: Optional[EntityMemory] = None,
        model: Optional[str] = None,
        reply_fn: Optional[Callable[[str, str], str]] = None,
    ):
        self.base_system_prompt = base_system_prompt
        self.entity_memory = (
            entity_memory if entity_memory is not None else EntityMemory(auto_extract=True)
        )
        self.window = WindowMemory(max_messages=10)
        self.model = model or get_openai_model()
        self._reply_fn = reply_fn
        self.turn_logs: List[TurnLog] = []

    def build_system_prompt(self, current_query: str = "") -> str:
        """Inject relevant or stored entity facts into the next system prompt."""
        entity_ctx = ""
        if current_query:
            entity_ctx = self.entity_memory.get_relevant_context(current_query)
        if not entity_ctx and self.entity_memory.entities:
            entity_ctx = self.entity_memory.format_for_prompt()

        if entity_ctx:
            return f"{self.base_system_prompt}\n\n{entity_ctx}"
        return self.base_system_prompt

    def process_turn(
        self,
        user_message: str,
        assistant_override: Optional[str] = None,
    ) -> TurnLog:
        """Run one conversation turn and extract entities on the full exchange."""
        system_prompt = self.build_system_prompt(user_message)

        if assistant_override is not None:
            assistant_reply = assistant_override
        elif self._reply_fn is not None:
            assistant_reply = self._reply_fn(system_prompt, user_message)
        else:
            history_str = self.window.format_for_prompt()
            prompt = f"History:\n{history_str}\n\nUser: {user_message}" if history_str else user_message
            assistant_reply = chat_completion(
                prompt=prompt,
                system=system_prompt,
                model=self.model,
                temperature=0.2,
                max_tokens=512,
            )

        self.window.add_turn("user", user_message)
        self.window.add_turn("assistant", assistant_reply)

        exchange = f"User: {user_message}\nAssistant: {assistant_reply}"
        updated_entities = self.entity_memory.extract_and_update(exchange, role="exchange")

        log = TurnLog(
            turn_index=len(self.turn_logs) + 1,
            user_message=user_message,
            assistant_response=assistant_reply,
            system_prompt_used=system_prompt,
            updated_entities=updated_entities,
        )
        self.turn_logs.append(log)
        return log


def demo():
    print("=" * 60)
    print("EXERCISE 2 - AUTO ENTITY EXTRACTION CONVERSATION LOOP")
    print("=" * 60)

    sample_path = MODULE_17_DIR / "data" / "sample_conversations.json"
    turns = json.loads(sample_path.read_text(encoding="utf-8"))["conversation_turns"]

    loop = AutoEntityConversationLoop()
    for i, turn in enumerate(turns, 1):
        print(f"\n--- Turn {i} ---")
        log = loop.process_turn(turn["user"], assistant_override=turn["assistant"])
        print(f"System prompt injected entities? {'Known ' in log.system_prompt_used}")
        print(f"User:      {log.user_message}")
        print(f"Assistant: {log.assistant_response}")
        print(f"Updated entities after exchange: {log.updated_entities}")

    print("\n--- Final System Prompt Preview (Next Turn) ---")
    print(loop.build_system_prompt("What does Alice Chen use at DataFlow AI?"))

    # Also summarize extracted entities across corpus documents if desired
    corpus_docs = load_corpus_documents()
    print(f"\nCorpus documents available: {len(corpus_docs)}")


if __name__ == "__main__":
    try:
        demo()
    except Exception as e:
        print(f"[SKIPPED - requires API]: {e}")
