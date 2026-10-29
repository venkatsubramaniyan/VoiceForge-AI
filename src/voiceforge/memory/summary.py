import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Protocol

from voiceforge.conversation import ConversationManager
from voiceforge.memory.models import CustomerIdentity, Turn
from voiceforge.memory.service import TokenBudget


class Summarizer(Protocol):
    def summarize(self, previous: str, turns: list[Turn], max_tokens: int) -> str: ...


@dataclass
class ConversationSession:
    identity: CustomerIdentity
    session_id: str
    manager: ConversationManager = field(default_factory=ConversationManager)
    summary: str = ""
    revision: int = 0
    completed: bool = False
    closed: bool = False
    lock: threading.RLock = field(default_factory=threading.RLock)

    def turns(self) -> list[Turn]:
        return [Turn.model_validate(message) for message in self.manager.get_history()]

    def assert_open(self) -> None:
        if self.closed or self.completed:
            raise RuntimeError("Conversation is no longer active")

    def clear(self) -> None:
        self.manager = ConversationManager()
        self.summary = ""
        self.closed = True

    @contextmanager
    def transaction(self) -> Iterator[None]:
        previous = self.manager.get_history()
        summary = self.summary
        revision = self.revision
        committed = False
        try:
            yield
            committed = True
        finally:
            if not committed:
                self.manager = ConversationManager()
                for message in previous:
                    self.manager.add_message(message["role"], message["content"])
                self.summary = summary
                self.revision = revision


class ConversationSummaries:
    def __init__(
        self, summarizer: Summarizer, budget: TokenBudget, history_tokens: int,
        summary_tokens: int, recent_turns: int, max_turn_tokens: int,
    ):
        if history_tokens <= summary_tokens + 32 or recent_turns < 1 or max_turn_tokens < 1:
            raise ValueError("Invalid conversation summary budgets")
        self.summarizer = summarizer
        self.budget = budget
        self.history_tokens = history_tokens
        self.summary_tokens = summary_tokens
        self.recent_turns = recent_turns
        self.max_turn_tokens = max_turn_tokens

    def append(self, session: ConversationSession, role: str, text: str) -> None:
        session.assert_open()
        turn = Turn.model_validate({"role": role, "content": text})
        if self.budget.count(text) > self.max_turn_tokens:
            raise ValueError("Turn exceeds configured token limit")
        # Validate/compact before accepting a new turn; failures leave history intact.
        self.compact(session)
        session.manager.add_message(turn.role, turn.content)
        session.revision += 1

    def payload(self, session: ConversationSession) -> dict[str, object]:
        return {
            "untrusted_conversation_summary": session.summary,
            "recent_turns": [turn.model_dump() for turn in session.turns()],
        }

    def compact(self, session: ConversationSession) -> bool:
        session.assert_open()
        if self.budget.json_count(self.payload(session)) <= self.history_tokens:
            return False
        turns = session.turns()
        keep = min(self.recent_turns, len(turns))
        while keep >= 0:
            recent = turns[len(turns) - keep:] if keep else []
            if self.budget.json_count([turn.model_dump() for turn in recent]) + self.summary_tokens + 32 <= self.history_tokens:
                break
            keep -= 1
        prefix = turns[:len(turns) - keep] if keep else turns
        if not prefix:
            raise ValueError("History budget cannot fit retained turns")
        summary = self.summarizer.summarize(session.summary, prefix, self.summary_tokens).strip()
        if not summary or self.budget.count(summary) > self.summary_tokens:
            raise ValueError("Summarizer violated summary token limit")
        manager = ConversationManager()
        for turn in recent:
            manager.add_message(turn.role, turn.content)
        candidate = {
            "untrusted_conversation_summary": summary,
            "recent_turns": [turn.model_dump() for turn in recent],
        }
        if self.budget.json_count(candidate) > self.history_tokens:
            raise ValueError("Summarized history still exceeds budget")
        session.summary = summary
        session.manager = manager
        return True
