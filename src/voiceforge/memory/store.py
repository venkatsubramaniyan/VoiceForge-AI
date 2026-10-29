import logging
import sqlite3
from collections.abc import Callable
from typing import Protocol, TypeVar

from openai import OpenAIError
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from voiceforge.memory.models import (
    CapacityExceeded,
    CustomerIdentity,
    MemoryIntegrityError,
    MemoryRecord,
    MemoryUnavailable,
    ScopeViolation,
    StoredMemory,
)

logger = logging.getLogger(__name__)
T = TypeVar("T")


class Mem0Client(Protocol):
    def add(self, messages: str, **kwargs: object) -> object: ...
    def search(self, query: str, **kwargs: object) -> object: ...
    def get_all(self, **kwargs: object) -> object: ...
    def get(self, memory_id: str) -> object: ...
    def delete(self, memory_id: str) -> object: ...


class BackendRow(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str = Field(min_length=1)
    user_id: str
    memory: str
    metadata: dict[str, object]
    score: float | None = None


class BackendResults(BaseModel):
    results: list[BackendRow]


class Mem0Store:
    """All access is scoped and all returned rows are independently checked."""

    def __init__(self, client: Mem0Client, scan_limit: int, search_limit: int, min_score: float):
        self.client = client
        self.scan_limit = scan_limit
        self.search_limit = search_limit
        self.min_score = min_score

    def _call(self, operation: Callable[[], T]) -> T:
        try:
            return operation()
        except (OpenAIError, sqlite3.Error, OSError, ConnectionError,
                ResponseHandlingException, UnexpectedResponse) as error:
            logger.error("Persistent memory backend unavailable (%s)", type(error).__name__)
            raise MemoryUnavailable("Persistent memory backend unavailable") from error

    def _filters(self, identity: CustomerIdentity) -> dict[str, object]:
        return {"user_id": identity.scope, "vf_schema": 1, "tenant_scope": identity.tenant_id}

    def _decode(self, identity: CustomerIdentity, raw: object) -> list[StoredMemory]:
        try:
            rows = BackendResults.model_validate(raw).results
            results = []
            for row in rows:
                if row.user_id != identity.scope:
                    raise ScopeViolation("Backend returned a different customer scope")
                record = MemoryRecord.model_validate_json(str(row.metadata["vf_record"]))
                if (record.tenant_id, record.customer_id) != (identity.tenant_id, identity.customer_id):
                    raise ScopeViolation("Record scope does not match trusted identity")
                if row.memory != record.text:
                    raise MemoryIntegrityError("Memory text differs from structured metadata")
                results.append(StoredMemory(row.id, record, row.score))
            return results
        except (ValidationError, KeyError):
            raise MemoryIntegrityError("Invalid structured memory response") from None

    def all(self, identity: CustomerIdentity) -> list[StoredMemory]:
        response = self._call(lambda: self.client.get_all(
            filters=self._filters(identity), top_k=self.scan_limit + 1, show_expired=True,
        ))
        records = self._decode(identity, response)
        if len(records) > self.scan_limit:
            raise CapacityExceeded("Customer memory scan limit reached; maintenance required")
        return records

    def search(self, identity: CustomerIdentity, query: str) -> list[StoredMemory]:
        matches = []
        for kind in ("semantic", "episode"):
            response = self._call(lambda: self.client.search(
                query, filters={**self._filters(identity), "vf_kind": kind},
                top_k=self.search_limit, threshold=self.min_score, show_expired=True,
            ))
            rows = self._decode(identity, response)
            if any(item.record.kind != kind for item in rows):
                raise MemoryIntegrityError("Backend ignored memory-kind filter")
            matches.extend(rows)
        return sorted(matches, key=lambda item: item.score if item.score is not None else -1, reverse=True)

    def add(self, identity: CustomerIdentity, record: MemoryRecord) -> str:
        if (record.tenant_id, record.customer_id) != (identity.tenant_id, identity.customer_id):
            raise ScopeViolation("Cannot write another customer's memory")
        response = self._call(lambda: self.client.add(
            record.text, user_id=identity.scope, infer=False,
            metadata={"vf_schema": 1, "tenant_scope": identity.tenant_id, "vf_kind": record.kind,
                      "vf_record": record.model_dump_json()},
        ))
        if not isinstance(response, dict) or not isinstance(response.get("results"), list):
            raise MemoryIntegrityError("Missing memory write acknowledgement")
        results = response["results"]
        if (len(results) != 1 or not isinstance(results[0], dict)
                or not results[0].get("id") or results[0].get("event") != "ADD"):
            raise MemoryIntegrityError("Memory write was not acknowledged")
        return str(results[0]["id"])

    def delete(self, identity: CustomerIdentity, memory_id: str) -> None:
        raw = self._call(lambda: self.client.get(memory_id))
        if raw is None:
            raise KeyError("Memory does not exist")
        self._decode(identity, {"results": [raw]})
        self._call(lambda: self.client.delete(memory_id))
        if self._call(lambda: self.client.get(memory_id)) is not None:
            raise MemoryIntegrityError("Memory deletion could not be verified")
