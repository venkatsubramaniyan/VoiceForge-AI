import pytest

from voiceforge.tts import provider_factory as factory


def test_default_provider_preserves_injected_azure_factory(monkeypatch):
    expected = object()
    monkeypatch.setattr(factory, "settings", lambda: {})
    assert factory.create_tts_provider(azure_factory=lambda: expected) is expected


def test_openai_selection_is_independent_of_azure_llm_credentials(monkeypatch):
    import voiceforge.tts.openai_speech_adapter as adapter
    expected = object()
    monkeypatch.setattr(factory, "settings", lambda: {"VOICEFORGE_TTS_PROVIDER": "openai"})
    monkeypatch.setattr(adapter, "OpenAISpeechTTSProvider", lambda: expected)
    assert factory.create_tts_provider() is expected


def test_unknown_provider_is_explicit_error(monkeypatch):
    monkeypatch.setattr(factory, "settings", lambda: {"VOICEFORGE_TTS_PROVIDER": "unknown"})
    with pytest.raises(ValueError, match="azure or openai"):
        factory.create_tts_provider()
