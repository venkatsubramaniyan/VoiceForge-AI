from unittest.mock import Mock, patch

from voiceforge.memory.models import CustomerIdentity
from voiceforge.memory.service import MemoryService, TokenBudget
from voiceforge.memory.store import Mem0Store


def test_real_mem0_qdrant_metadata_filtering_and_reopen(tmp_path, monkeypatch):
    """Real local storage and SDK; deterministic fake embeddings, no Azure requests."""
    monkeypatch.setenv("MEM0_TELEMETRY", "false")
    from datetime import datetime, timezone
    from mem0 import Memory

    embedder = Mock()
    embedder.embed.return_value = [1.0, 0.0, 0.0]
    config = {
        "vector_store": {"provider": "qdrant", "config": {
            "collection_name": "module7-local-test", "path": str(tmp_path / "vectors"),
            "embedding_model_dims": 3,
        }},
        "history_db_path": ":memory:",
    }
    one = CustomerIdentity("fixture-tenant", "fixture-customer", (), True)
    two = CustomerIdentity("fixture-other-tenant", "fixture-customer", (), True)
    now = datetime.now(timezone.utc)
    with (
        patch("mem0.memory.main.EmbedderFactory.create", return_value=embedder),
        patch("mem0.memory.main.LlmFactory.create", return_value=Mock()),
    ):
        memory = Memory.from_config(config)
        try:
            service = MemoryService(Mem0Store(memory, 100, 10, 0.1), TokenBudget("cl100k_base"), 30, 512)
            memory_id = service.remember(
                one, event_id="local-event", kind="episode", text="Reported delayed claim",
                topic="claim", now=now, episode_type="reported_issue", status="pending",
            )
            assert service.store.all(two) == []
            assert service.store.all(one)[0].id == memory_id
            assert service.retrieve(one, "claim enquiry", now).episodes
        finally:
            memory.close()
            memory.vector_store.client.close()
        reopened = Memory.from_config(config)
        try:
            service = MemoryService(Mem0Store(reopened, 100, 10, 0.1), TokenBudget("cl100k_base"), 30, 512)
            assert service.store.all(one)[0].record.text == "Reported delayed claim"
            service.delete(one, memory_id)
            assert service.store.all(one) == []
        finally:
            reopened.close()
            reopened.vector_store.client.close()
