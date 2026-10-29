import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol
from uuid import uuid4

from voiceforge.conversation import IntentSlotManager
from voiceforge.memory.azure import ResponseDraft
from voiceforge.memory.models import (
    CustomerIdentity, ExtractedMemories, MemoryUnavailable, Turn,
)
from voiceforge.memory.service import MemoryService
from voiceforge.memory.summary import ConversationSession, ConversationSummaries
from voiceforge.rag.evaluation import QualityAssessment
from voiceforge.rag.models import GroundedAnswer, RetrievedEvidence, SourceCitation

logger = logging.getLogger(__name__)


class Authenticator(Protocol):
    def authenticate(self, credential: str) -> CustomerIdentity:
        """Validate a credential using the application's real identity infrastructure."""
        ...


class KnowledgeRetriever(Protocol):
    def retrieve(
        self, question: str, authorized_principals: Sequence[str], top_k: int = 5,
    ) -> list[RetrievedEvidence]: ...


class ConversationModel(Protocol):
    def response_budget(self, procedures: tuple[str, ...]) -> int: ...
    def respond(self, procedures: tuple[str, ...], payload: dict[str, object]) -> ResponseDraft: ...
    def extract(self, summary: str, turns: list[Turn]) -> ExtractedMemories: ...


class SpeechOutput(Protocol):
    def speak(self, text: str) -> None: ...


class EvidenceVerifier(Protocol):
    def evaluate(
        self, question: str, answer: GroundedAnswer, evidence: list[RetrievedEvidence],
    ) -> QualityAssessment: ...


@dataclass(frozen=True)
class TurnResult:
    text: str
    citations: tuple[SourceCitation, ...]
    memory_available: bool
    input_tokens: int
    latency_ms: float


class MemoryConversationAdapter:
    """Opt-in boundary for confirmed STT text and existing intent/RAG/TTS components."""

    def __init__(
        self, authenticator: Authenticator, memory: MemoryService,
        summaries: ConversationSummaries, model: ConversationModel,
        knowledge: KnowledgeRetriever, verifier: EvidenceVerifier, speech: SpeechOutput,
        procedures: tuple[str, ...], context_tokens: int, clock: Callable[[], datetime],
    ):
        self.authenticator = authenticator
        self.memory = memory
        self.summaries = summaries
        self.model = model
        self.knowledge = knowledge
        self.verifier = verifier
        self.speech = speech
        self.procedures = procedures
        self.context_tokens = context_tokens
        self.clock = clock
        self._sessions: dict[str, ConversationSession] = {}
        self._pending: dict[str, tuple[datetime, ExtractedMemories]] = {}

    def open(self, credential: str) -> str:
        identity = self.authenticator.authenticate(credential)
        session_id = str(uuid4())
        self._sessions[session_id] = ConversationSession(identity, session_id)
        return session_id

    def _session(self, credential: str, session_id: str) -> ConversationSession:
        identity = self.authenticator.authenticate(credential)
        session = self._sessions.get(session_id)
        if session is None or session.identity != identity:
            raise PermissionError("Conversation is not authorized for this identity")
        return session

    def respond(
        self, credential: str, session_id: str, utterance: str,
        intent: Literal["general", "policy_question", "claim_status"] = "policy_question",
        *, speak: bool = True,
    ) -> TurnResult:
        started = time.perf_counter()
        session = self._session(credential, session_id)
        with session.lock, session.transaction():
            session.assert_open()
            if session_id in self._pending:
                raise RuntimeError("Finalization is pending; retry finish or close the session")
            if intent not in {"general", "policy_question", "claim_status"}:
                raise ValueError("Unknown application intent")
            self.summaries.append(session, "user", utterance)
            self.summaries.compact(session)
            manager = IntentSlotManager()
            manager.set_intent(intent)
            available = True
            try:
                memory = self.memory.retrieve(session.identity, utterance, self.clock()).payload()
            except MemoryUnavailable:
                logger.warning("Responding without persistent memory; failure reported to caller")
                available = False
                memory = {"availability": "unavailable"}
            evidence = []
            if manager.intent == "policy_question":
                if not session.identity.principals:
                    raise PermissionError("Authorized RAG principals are required")
                evidence = self.knowledge.retrieve(
                    utterance, session.identity.principals, top_k=5,
                )
            context_limit = min(self.context_tokens, self.model.response_budget(self.procedures))
            payload: dict[str, object] = {
                "question": utterance, "intent": manager.intent,
                "memory": memory, "conversation": self.summaries.payload(session),
                "authorized_knowledge": [],
                "live_claim_records_available": False,
            }
            # Reserve output and instructions separately in runtime configuration.
            knowledge: list[dict[str, object]] = []
            selected: set[str] = set()
            for item in evidence:
                candidate_knowledge = [*knowledge, item.model_dump()]
                candidate = {**payload, "authorized_knowledge": candidate_knowledge}
                # Count the same JSON representation sent to Azure.
                if self.memory.budget.count(json.dumps(candidate, ensure_ascii=True)) <= context_limit:
                    payload = candidate
                    knowledge = candidate_knowledge
                    selected.add(item.chunk_id)
            if self.memory.budget.count(json.dumps(payload, ensure_ascii=True)) > context_limit:
                raise ValueError("Combined context exceeds configured token limit")
            draft = self.model.respond(self.procedures, payload)
            by_id = {item.chunk_id: item for item in evidence if item.chunk_id in selected}
            if any(chunk_id not in by_id for chunk_id in draft.cited_chunk_ids):
                raise ValueError("Response cited an unauthorized or omitted source")
            if manager.intent == "policy_question" and draft.has_sufficient_evidence:
                if not draft.cited_chunk_ids:
                    raise ValueError("Policy response is missing authorized citations")
            if manager.intent == "policy_question" and not draft.has_sufficient_evidence:
                text = "I do not have sufficient authorized policy information to answer that."
            elif manager.intent == "claim_status":
                text = (
                    "I do not have access to verified current claim records. "
                    "Previous customer reports cannot confirm your current claim status."
                )
            else:
                text = draft.answer.strip()
            if self.memory.budget.count(text) > self.summaries.max_turn_tokens:
                raise ValueError("Response exceeds turn limit")
            citations = tuple(
                SourceCitation(
                    chunk_id=source.chunk_id, document_id=source.document_id,
                    document_name=source.document_name, blob_version_id=source.blob_version_id,
                    page_numbers=source.page_numbers,
                )
                for chunk_id in dict.fromkeys(draft.cited_chunk_ids)
                for source in [by_id[chunk_id]]
            ) if manager.intent == "policy_question" and draft.has_sufficient_evidence else ()
            if citations:
                assessment = self.verifier.evaluate(
                    utterance,
                    GroundedAnswer(
                        answer=text, citations=list(citations), has_sufficient_evidence=True,
                    ),
                    list(by_id.values()),
                )
                if not assessment.faithful or not assessment.citations_support_answer:
                    logger.warning("Policy answer failed authorized-evidence validation")
                    text = "I cannot verify an answer from the authorized policy evidence."
                    citations = ()
            self.summaries.append(session, "assistant", text)
            result = TurnResult(
                text, citations, available,
                self.memory.budget.count(json.dumps(payload, ensure_ascii=True)),
                (time.perf_counter() - started) * 1000,
            )
            if speak:
                self.speech.speak(text)
            return result

    def finish(self, credential: str, session_id: str) -> list[str]:
        session = self._session(credential, session_id)
        with session.lock:
            if session.completed:
                return []
            session.assert_open()
            if not session.identity.memory_consent or not session.turns():
                session.completed = True
                session.manager = type(session.manager)()
                session.summary = ""
                return []
            if session_id not in self._pending:
                self.summaries.compact(session)
                extraction = self.model.extract(session.summary, session.turns())
                self._pending[session_id] = (self.clock(), extraction)
            now, extraction = self._pending[session_id]
            ids = []
            for index, preference in enumerate(extraction.preferences):
                ids.append(self.memory.remember(
                    session.identity, event_id=f"{session_id}:preference:{index}",
                    kind="preference", text=f"{preference.key}: {preference.value}",
                    topic=preference.key, now=now,
                    preference_key=preference.key, preference_value=preference.value,
                ))
            for index, semantic in enumerate(extraction.semantic):
                ids.append(self.memory.remember(
                    session.identity, event_id=f"{session_id}:semantic:{index}",
                    kind="semantic", text=semantic.text, topic=semantic.topic, now=now,
                ))
            if extraction.episode:
                episode = extraction.episode
                ids.append(self.memory.remember(
                    session.identity, event_id=f"{session_id}:episode",
                    kind="episode", text=episode.text, topic=episode.topic, now=now,
                    episode_type=episode.episode_type,
                    case_reference=episode.case_reference, status=episode.status,
                ))
            session.completed = True
            session.manager = type(session.manager)()
            session.summary = ""
            self._pending.pop(session_id)
            return ids

    def close(self, credential: str, session_id: str) -> None:
        session = self._session(credential, session_id)
        with session.lock:
            session.clear()
            self._pending.pop(session_id, None)
            self._sessions.pop(session_id)

    def shutdown(self) -> None:
        for session in list(self._sessions.values()):
            with session.lock:
                session.clear()
        self._sessions.clear()
        self._pending.clear()
