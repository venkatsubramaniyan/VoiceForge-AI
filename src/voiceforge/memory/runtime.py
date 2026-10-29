import logging
import os
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType

from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from azure.search.documents import SearchClient
from openai import AzureOpenAI, OpenAI

from voiceforge.memory.azure import AzureMemoryModel
from voiceforge.memory.config import MemorySettings
from voiceforge.memory.service import MemoryService, TokenBudget
from voiceforge.memory.store import Mem0Store
from voiceforge.memory.summary import ConversationSummaries
from voiceforge.memory.workflow import Authenticator, MemoryConversationAdapter, SpeechOutput
from voiceforge.rag.retrieval import AzureSearchRetrievalService
from voiceforge.rag.evaluation import RagQualityEvaluator

logger = logging.getLogger(__name__)


class AzureSpeechOutput:
    def __init__(self, settings: MemorySettings):
        self.settings = settings

    def speak(self, text: str) -> None:
        import azure.cognitiveservices.speech as speechsdk

        config = speechsdk.SpeechConfig(
            subscription=self.settings.speech_key, region=self.settings.speech_region,
        )
        config.speech_synthesis_voice_name = self.settings.tts_voice
        synthesizer = speechsdk.SpeechSynthesizer(
            speech_config=config,
            audio_config=speechsdk.audio.AudioOutputConfig(use_default_speaker=True),
        )
        result = synthesizer.speak_text_async(text).get()
        if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
            logger.error("Memory conversation TTS synthesis did not complete")
            raise RuntimeError("Azure TTS synthesis failed")


class MemoryRuntime:
    """One runtime owns one local Qdrant process lock and all Azure clients."""

    def __init__(self, settings: MemorySettings):
        self.settings = settings
        self._stack = ExitStack()

    def __enter__(self) -> "MemoryRuntime":
        settings = self.settings
        # Set before Mem0's lazy import; no customer data is sent to telemetry.
        os.environ["MEM0_TELEMETRY"] = "false"
        from mem0 import Memory

        with ExitStack() as stack:
            credential = stack.enter_context(DefaultAzureCredential())
            provider = get_bearer_token_provider(
                credential, "https://cognitiveservices.azure.com/.default",
            )
            endpoint = settings.endpoint.split("/openai/")[0]
            self.client = stack.enter_context(AzureOpenAI(
                azure_endpoint=endpoint, api_version=settings.api_version,
                azure_ad_token_provider=provider, timeout=settings.timeout_seconds,
                max_retries=0,
            ))
            settings.qdrant_path.mkdir(parents=True, exist_ok=True)
            azure_kwargs = {
                "azure_endpoint": endpoint, "api_version": settings.api_version,
            }
            memory = Memory.from_config({
                "llm": {"provider": "azure_openai", "config": {
                    "model": settings.chat_deployment, "is_reasoning_model": True,
                    "azure_kwargs": {**azure_kwargs, "azure_deployment": settings.chat_deployment},
                }},
                "embedder": {"provider": "azure_openai", "config": {
                    "model": settings.embedding_deployment,
                    "embedding_dims": settings.embedding_dimensions,
                    "azure_kwargs": {**azure_kwargs, "azure_deployment": settings.embedding_deployment},
                }},
                "vector_store": {"provider": "qdrant", "config": {
                    "collection_name": settings.collection, "path": str(settings.qdrant_path),
                    "embedding_model_dims": settings.embedding_dimensions,
                }},
                # Persist only scoped memory records, not raw conversation/audit copies.
                "history_db_path": ":memory:",
            })
            stack.callback(memory.close)
            stack.callback(memory.vector_store.client.close)
            for backend in (memory.llm, memory.embedding_model):
                client = getattr(backend, "client", None)
                if client is not None:
                    client.timeout = settings.timeout_seconds
                    client.max_retries = 0
                    stack.callback(client.close)
                owned_credential = getattr(backend, "credential", None)
                if owned_credential is not None:
                    stack.callback(owned_credential.close)
            search = stack.enter_context(SearchClient(
                endpoint=settings.search_endpoint, index_name=settings.search_index,
                credential=credential,
            ))
            budget = TokenBudget(settings.token_encoding)
            self.memory = MemoryService(
                Mem0Store(memory, settings.scan_limit, settings.search_limit, settings.min_score),
                budget, settings.retention_days, settings.memory_tokens,
            )
            self.model = AzureMemoryModel(
                self.client, settings.chat_deployment, settings.output_tokens,
                budget, settings.context_tokens,
            )
            self.summaries = ConversationSummaries(
                self.model, budget,
                settings.context_tokens - settings.memory_tokens - settings.max_turn_tokens * 2,
                settings.summary_tokens, settings.recent_turns, settings.max_turn_tokens,
            )
            if self.summaries.history_tokens < settings.summary_tokens + settings.max_turn_tokens:
                raise ValueError("Insufficient history budget")
            embedding_client = stack.enter_context(OpenAI(
                base_url=endpoint + "/openai/v1/", api_key=provider,
                timeout=settings.timeout_seconds, max_retries=0,
            ))
            if settings.embedding_dimensions != 3072:
                raise ValueError("Existing RAG requires 3072-dimensional embeddings")
            self.knowledge = AzureSearchRetrievalService(
                search_client=search, embedding_client=embedding_client,
                embedding_deployment=settings.embedding_deployment,
            )
            self.verifier = RagQualityEvaluator(embedding_client, settings.chat_deployment)
            self._stack = stack.pop_all()
        return self

    def adapter(
        self, authenticator: Authenticator, speech: SpeechOutput | None = None,
    ) -> MemoryConversationAdapter:
        adapter = MemoryConversationAdapter(
            authenticator, self.memory, self.summaries, self.model, self.knowledge, self.verifier,
            speech or AzureSpeechOutput(self.settings), self.settings.procedures,
            self.settings.context_tokens, lambda: datetime.now(timezone.utc),
        )
        self._stack.callback(adapter.shutdown)
        return adapter

    def __exit__(
        self, exc_type: type[BaseException] | None,
        exc: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        self._stack.close()


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]
