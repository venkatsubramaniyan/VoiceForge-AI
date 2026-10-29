import copy
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from voiceforge.memory.models import CustomerIdentity
from voiceforge.memory.service import MemoryService, TokenBudget
from voiceforge.memory.store import Mem0Store


class FakeMem0:
    def __init__(self):
        self.rows = {}
        self.fail = False
        self.leak = False
        self.scores = {}
        self.calls = []

    def _check(self):
        if self.fail:
            raise ConnectionError("synthetic backend outage")

    def add(self, messages, **kwargs):
        self._check()
        self.calls.append(("add", kwargs))
        memory_id = str(uuid4())
        self.rows[memory_id] = {
            "id": memory_id, "user_id": kwargs["user_id"], "memory": messages,
            "metadata": copy.deepcopy(kwargs["metadata"]),
        }
        return {"results": [{"id": memory_id, "event": "ADD"}]}

    def get_all(self, **kwargs):
        self._check()
        self.calls.append(("get_all", kwargs))
        rows = [row for row in self.rows.values()
                if self.leak or (
                    row["user_id"] == kwargs["filters"]["user_id"]
                    and ("vf_kind" not in kwargs["filters"]
                         or row["metadata"]["vf_kind"] == kwargs["filters"]["vf_kind"])
                )]
        return {"results": copy.deepcopy(rows[:kwargs["top_k"]])}

    def search(self, query, **kwargs):
        self._check()
        self.calls.append(("search", kwargs))
        rows = self.get_all(**kwargs)["results"]
        for row in rows:
            row["score"] = self.scores.get(row["id"], 0.8)
        return {"results": rows}

    def get(self, memory_id):
        self._check()
        return copy.deepcopy(self.rows.get(memory_id))

    def delete(self, memory_id):
        self._check()
        self.rows.pop(memory_id, None)


@pytest.fixture
def now():
    return datetime(2026, 10, 28, 12, tzinfo=timezone.utc)


@pytest.fixture
def identity():
    # Test-only assertion: no production authentication is implied.
    return CustomerIdentity("test-tenant", "test-customer", ("test-group",), True)


@pytest.fixture
def backend():
    return FakeMem0()


@pytest.fixture
def budget():
    return TokenBudget("cl100k_base")


@pytest.fixture
def service(backend, budget):
    return MemoryService(Mem0Store(backend, 100, 20, 0.4), budget, 30, 512)
