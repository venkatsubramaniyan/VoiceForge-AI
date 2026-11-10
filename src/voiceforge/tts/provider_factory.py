from collections.abc import Callable

from .azure_speech_adapter import AzureSpeechTTSProvider
from .contracts import TTSProvider
from .settings import settings


def create_tts_provider(
    *, azure_factory: Callable[[], TTSProvider] = AzureSpeechTTSProvider,
) -> TTSProvider:
    """Selection affects streaming playback only; legacy Azure remains unchanged."""
    provider = (settings().get("VOICEFORGE_TTS_PROVIDER") or "azure").strip().lower()
    if provider == "azure":
        return azure_factory()
    if provider == "openai":
        from .openai_speech_adapter import OpenAISpeechTTSProvider

        return OpenAISpeechTTSProvider()
    raise ValueError("VOICEFORGE_TTS_PROVIDER must be azure or openai")
