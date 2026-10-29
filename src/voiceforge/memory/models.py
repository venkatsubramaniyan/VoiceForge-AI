import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator


class MemoryErrorBase(RuntimeError):
    """A memory operation failed without a safe result."""


class MemoryUnavailable(MemoryErrorBase):
    pass


class MemoryIntegrityError(MemoryErrorBase):
    pass


class ScopeViolation(MemoryErrorBase):
    pass


class CapacityExceeded(MemoryErrorBase):
    pass


@dataclass(frozen=True)
class CustomerIdentity:
    """Trusted backend assertion, never constructed from conversational text."""

    tenant_id: str
    customer_id: str
    principals: tuple[str, ...]
    memory_consent: bool

    def __post_init__(self):
        if not self.tenant_id.strip() or not self.customer_id.strip():
            raise ValueError("Tenant and customer identity are required")
        if any(not value.strip() for value in self.principals):
            raise ValueError("Empty authorization principal")

    @property
    def scope(self) -> str:
        value = json.dumps([self.tenant_id, self.customer_id])
        return hashlib.sha256(value.encode()).hexdigest()


PreferenceKey = Literal["preferred_language", "communication_style"]
EpisodeType = Literal["previous_call", "claim_enquiry", "reported_issue", "resolution", "follow_up"]
EpisodeStatus = Literal["reported", "pending", "resolved", "unknown"]


class MemoryRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    tenant_id: str = Field(min_length=1)
    customer_id: str = Field(min_length=1)
    event_id: str = Field(min_length=1, max_length=200)
    kind: Literal["semantic", "preference", "episode"]
    text: str = Field(min_length=1)
    topic: str = Field(min_length=1, max_length=80)
    occurred_at: AwareDatetime
    recorded_at: AwareDatetime
    expires_at: AwareDatetime
    preference_key: PreferenceKey | None = None
    preference_value: str | None = Field(default=None, max_length=80)
    episode_type: EpisodeType | None = None
    case_reference: str | None = Field(default=None, max_length=120)
    status: EpisodeStatus = "unknown"
    provenance: Literal["customer_report"] = "customer_report"

    @model_validator(mode="after")
    def validate_kind(self):
        if self.expires_at <= self.recorded_at:
            raise ValueError("Expiry must follow recording time")
        if self.occurred_at > self.recorded_at:
            raise ValueError("Future memory occurrence is not allowed")
        if self.kind == "preference":
            if not self.preference_key or not self.preference_value:
                raise ValueError("Structured preference is required")
        elif self.preference_key is not None or self.preference_value is not None:
            raise ValueError("Only preferences can contain preference state")
        if (self.kind == "episode") != (self.episode_type is not None):
            raise ValueError("Episode type must match record kind")
        return self


@dataclass(frozen=True)
class StoredMemory:
    id: str
    record: MemoryRecord
    score: float | None = None


@dataclass(frozen=True)
class MemoryContext:
    preferences: dict[str, str]
    semantic: tuple[str, ...]
    episodes: tuple[dict[str, str], ...]
    conflicts: tuple[str, ...]
    tokens: int

    def payload(self) -> dict[str, object]:
        return {
            "preferences": self.preferences,
            "customer_reported_facts": self.semantic,
            "historical_customer_reports_not_verified_records": self.episodes,
            "unresolved_preference_conflicts": self.conflicts,
        }


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class PreferenceCandidate(BaseModel):
    key: PreferenceKey
    value: str = Field(min_length=1, max_length=80)


class SemanticCandidate(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    topic: str = Field(min_length=1, max_length=80)


class EpisodeCandidate(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    topic: str = Field(min_length=1, max_length=80)
    episode_type: EpisodeType
    case_reference: str | None = Field(max_length=120)
    status: EpisodeStatus


class ExtractedMemories(BaseModel):
    preferences: list[PreferenceCandidate] = Field(default_factory=list, max_length=2)
    semantic: list[SemanticCandidate] = Field(default_factory=list, max_length=4)
    episode: EpisodeCandidate | None = None


def require_aware(value: datetime) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("An aware timestamp is required")
