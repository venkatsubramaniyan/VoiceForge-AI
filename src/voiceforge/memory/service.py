import json
import re
import threading
from collections import defaultdict
from datetime import datetime, timedelta

import tiktoken

from voiceforge.memory.models import (
    CustomerIdentity,
    MemoryContext,
    MemoryRecord,
    StoredMemory,
    require_aware,
)
from voiceforge.memory.store import Mem0Store


class TokenBudget:
    def __init__(self, encoding: str):
        self.encoding = tiktoken.get_encoding(encoding)

    def count(self, text: str) -> int:
        return len(self.encoding.encode(text, disallowed_special=()))

    def json_count(self, value: object) -> int:
        return self.count(json.dumps(value, ensure_ascii=True, separators=(",", ":")))


def safe_text(text: str) -> str:
    """Minimize common identifiers; reject obvious secrets and instruction payloads."""
    if re.search(
        r"(?i)(ignore\s+(all\s+)?(previous|system)|system\s*prompt|"
        r"api[_ -]?key|password|bearer\s+\S+|-----BEGIN|sk-[a-z0-9]{16,})",
        text,
    ):
        raise ValueError("Sensitive or instruction-like memory content rejected")
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b", "[email redacted]", text)
    text = re.sub(r"(?<!\w)\+?\d[\d ()-]{8,}\d(?!\w)", "[number redacted]", text)
    return text.strip()


class MemoryService:
    def __init__(
        self, store: Mem0Store, budget: TokenBudget, retention_days: int, context_tokens: int,
    ):
        self.store = store
        self.budget = budget
        self.retention_days = retention_days
        self.context_tokens = context_tokens
        self._lock = threading.RLock()

    def remember(
        self, identity: CustomerIdentity, *, event_id: str, kind: str, text: str,
        topic: str, now: datetime, occurred_at: datetime | None = None,
        preference_key: str | None = None, preference_value: str | None = None,
        episode_type: str | None = None, case_reference: str | None = None,
        status: str = "unknown",
    ) -> str:
        require_aware(now)
        if not identity.memory_consent:
            raise PermissionError("Explicit persistent-memory consent is required")
        clean_text = safe_text(text)
        clean_topic = safe_text(topic)
        clean_value = safe_text(preference_value) if preference_value else None
        if clean_value and len(clean_value) > 80:
            raise ValueError("Preference value exceeds supported length")
        if clean_value and not re.fullmatch(r"[^\W\d_]+(?:[ -][^\W\d_]+)*", clean_value):
            raise ValueError("Preference must be a short plain-language value")
        record = MemoryRecord.model_validate({
            "tenant_id": identity.tenant_id, "customer_id": identity.customer_id,
            "event_id": event_id, "kind": kind, "text": clean_text, "topic": clean_topic,
            "occurred_at": occurred_at or now, "recorded_at": now,
            "expires_at": now + timedelta(days=self.retention_days),
            "preference_key": preference_key, "preference_value": clean_value,
            "episode_type": episode_type,
            "case_reference": safe_text(case_reference) if case_reference else None,
            "status": status,
        })
        if self.budget.count(record.text) > self.context_tokens // 2:
            raise ValueError("Memory exceeds per-record token limit")
        with self._lock:
            for item in self.store.all(identity):
                if item.record.event_id == event_id:
                    ignored = {"recorded_at", "expires_at"}
                    if occurred_at is None:
                        ignored.add("occurred_at")
                    if item.record.model_dump(exclude=ignored) != record.model_dump(exclude=ignored):
                        raise ValueError("Event ID reused with different memory content")
                    return item.id
            return self.store.add(identity, record)

    def retrieve(self, identity: CustomerIdentity, query: str, now: datetime) -> MemoryContext:
        require_aware(now)
        if not query.strip():
            raise ValueError("Memory query is required")
        if not identity.memory_consent:
            return MemoryContext({}, (), (), (), 0)
        records = self.store.all(identity)
        by_key: dict[str, list[MemoryRecord]] = defaultdict(list)
        for item in records:
            if item.record.kind == "preference" and item.record.preference_key:
                by_key[item.record.preference_key].append(item.record)
        preferences: dict[str, str] = {}
        conflicts = []
        for key, history in by_key.items():
            latest_time = max(record.occurred_at for record in history)
            latest = [record for record in history if record.occurred_at == latest_time]
            values = {record.preference_value for record in latest}
            if len(values) != 1:
                conflicts.append(key)
            elif all(record.expires_at > now for record in latest):
                value = latest[0].preference_value
                if value:
                    preferences[key] = value
        semantic: list[str] = []
        episodes: list[dict[str, str]] = []

        def context() -> MemoryContext:
            result = MemoryContext(dict(preferences), tuple(semantic), tuple(episodes), tuple(conflicts), 0)
            return MemoryContext(
                result.preferences, result.semantic, result.episodes, result.conflicts,
                self.budget.json_count(result.payload()),
            )

        # Similarity selects relevance only; timestamps resolve preference state.
        matches = self.store.search(identity, query)
        seen: set[str] = set()
        for item in matches:
            record = item.record
            if (record.kind == "preference" or record.expires_at <= now
                    or item.score is None or item.score < self.store.min_score
                    or record.text in seen):
                continue
            seen.add(record.text)
            if record.kind == "semantic":
                semantic.append(record.text)
            else:
                episodes.append({
                    "report": record.text, "occurred_at": record.occurred_at.isoformat(),
                    "status_at_that_time": record.status,
                    "case_reference": record.case_reference or "",
                })
            if context().tokens > self.context_tokens:
                if record.kind == "semantic":
                    semantic.pop()
                else:
                    episodes.pop()
        result = context()
        if result.tokens > self.context_tokens:
            raise ValueError("Preference context exceeds token budget")
        return result

    def delete(self, identity: CustomerIdentity, memory_id: str) -> None:
        with self._lock:
            target = next((item for item in self.store.all(identity) if item.id == memory_id), None)
            if target is None:
                raise PermissionError("Memory is not accessible to this identity")
            targets = [target]
            # Erasing a preference also erases its history: never resurrect an older value.
            if target.record.kind == "preference":
                targets = [item for item in self.store.all(identity)
                           if item.record.preference_key == target.record.preference_key]
            for item in sorted(targets, key=lambda value: value.record.occurred_at):
                self.store.delete(identity, item.id)

    def delete_customer(self, identity: CustomerIdentity) -> int:
        with self._lock:
            targets = self.store.all(identity)
            for item in targets:
                self.store.delete(identity, item.id)
            return len(targets)

    def purge_expired(self, identity: CustomerIdentity, now: datetime) -> int:
        require_aware(now)
        with self._lock:
            records = self.store.all(identity)
            preferences: dict[str, list[MemoryRecord]] = defaultdict(list)
            for item in records:
                if item.record.preference_key:
                    preferences[item.record.preference_key].append(item.record)
            expired_keys = {
                key for key, history in preferences.items()
                if max(history, key=lambda record: record.occurred_at).expires_at <= now
            }
            targets: list[StoredMemory] = [
                item for item in records if item.record.expires_at <= now
                or item.record.preference_key in expired_keys
            ]
            for item in targets:
                self.store.delete(identity, item.id)
            return len(targets)
