from unittest.mock import Mock, patch

import pytest

from voiceforge.memory.config import MemorySettings
from voiceforge.memory.models import CustomerIdentity
from voiceforge.memory.runtime import MemoryRuntime


@pytest.fixture
def settings(tmp_path):
    return MemorySettings.model_validate({
        "endpoint": "https://unit-test.invalid/openai/v1/",
        "api_version": "test-version", "chat_deployment": "test-chat",
        "embedding_deployment": "test-embedding", "embedding_dimensions": 3072,
        "qdrant_path": tmp_path / "vectors", "collection": "test-collection",
        "retention_days": 30, "scan_limit": 100, "search_limit": 10, "min_score": 0.4,
        "memory_tokens": 512, "context_tokens": 4096, "summary_tokens": 128,
        "recent_turns": 4, "max_turn_tokens": 256, "output_tokens": 512,
        "timeout_seconds": 10, "token_encoding": "cl100k_base", "procedures": (),
        "search_endpoint": "https://search-unit-test.invalid", "search_index": "test-index",
        "tts_voice": "test-voice", "speech_key": "test-placeholder", "speech_region": "test-region",
    })


def test_runtime_closes_owned_resources_and_sessions(settings, monkeypatch):
    monkeypatch.setenv("MEM0_TELEMETRY", "false")
    from mem0 import Memory

    memory = Mock()
    credential = Mock()
    credential.__enter__ = Mock(return_value=credential)
    credential.__exit__ = Mock()
    client = Mock()
    client.__enter__ = Mock(return_value=client)
    client.__exit__ = Mock()
    search = Mock()
    search.__enter__ = Mock(return_value=search)
    search.__exit__ = Mock()
    with (
        patch.object(Memory, "from_config", return_value=memory) as factory,
        patch("voiceforge.memory.runtime.DefaultAzureCredential", return_value=credential),
        patch("voiceforge.memory.runtime.get_bearer_token_provider", return_value=Mock()),
        patch("voiceforge.memory.runtime.AzureOpenAI", return_value=client),
        patch("voiceforge.memory.runtime.OpenAI", return_value=client),
        patch("voiceforge.memory.runtime.SearchClient", return_value=search),
    ):
        with MemoryRuntime(settings) as runtime:
            assert factory.call_args.args[0]["history_db_path"] == ":memory:"
            auth = Mock()
            auth.authenticate.return_value = CustomerIdentity("test-tenant", "test-customer", (), True)
            adapter = runtime.adapter(auth, Mock())
            session = adapter.open("test-credential")
            state = adapter._sessions[session]
            assert runtime.memory.store.client is memory
        assert state.closed and state.turns() == []
        assert not adapter._sessions
        memory.close.assert_called_once()
        memory.vector_store.client.close.assert_called_once()
        memory.embedding_model.client.close.assert_called_once()
        memory.llm.client.close.assert_called_once()
        memory.embedding_model.credential.close.assert_called_once()
        memory.llm.credential.close.assert_called_once()
        credential.__exit__.assert_called_once()


def test_settings_hide_sensitive_fields(settings):
    assert "test-placeholder" not in repr(settings)
    assert "speech_key" not in settings.model_dump()
