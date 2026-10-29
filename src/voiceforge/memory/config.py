import json
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class MemorySettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    endpoint: str
    api_version: str
    chat_deployment: str
    embedding_deployment: str
    embedding_dimensions: int = Field(gt=0)
    qdrant_path: Path
    collection: str
    retention_days: int = Field(gt=0)
    scan_limit: int = Field(gt=0)
    search_limit: int = Field(gt=0)
    min_score: float = Field(ge=0, le=1)
    memory_tokens: int = Field(ge=128)
    context_tokens: int = Field(ge=512)
    summary_tokens: int = Field(ge=32)
    recent_turns: int = Field(ge=2)
    max_turn_tokens: int = Field(ge=32)
    output_tokens: int = Field(ge=64)
    timeout_seconds: float = Field(gt=0)
    token_encoding: str
    procedures: tuple[str, ...]
    search_endpoint: str
    search_index: str
    tts_voice: str
    speech_key: str = Field(repr=False, exclude=True)
    speech_region: str

    @field_validator("endpoint", "search_endpoint")
    @classmethod
    def secure_endpoint(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.query:
            raise ValueError("Expected an HTTPS endpoint without credentials or query")
        return value.rstrip("/")

    @model_validator(mode="after")
    def check_limits(self):
        if self.memory_tokens + self.summary_tokens + self.max_turn_tokens >= self.context_tokens:
            raise ValueError("Context budget must leave room for history and knowledge")
        history_tokens = self.context_tokens - self.memory_tokens - self.max_turn_tokens * 2
        if history_tokens < self.summary_tokens + self.max_turn_tokens:
            raise ValueError("Context budget cannot fit the configured summary and recent turns")
        if self.search_limit > self.scan_limit:
            raise ValueError("Search limit cannot exceed scan limit")
        if not self.collection.strip() or not self.token_encoding.strip():
            raise ValueError("Collection and encoding are required")
        return self

    @classmethod
    def from_env(cls, root: Path) -> "MemorySettings":
        values = dotenv_values(root / ".env")

        def required(name: str) -> str:
            value = values.get(name)
            if value is None or not value.strip():
                raise ValueError(f"Missing project-root .env setting: {name}")
            return value.strip()

        def local_path(name: str) -> Path:
            value = Path(required(name))
            return (root / value).resolve()

        names = {
            "endpoint": "AZURE_OPENAI_ENDPOINT",
            "api_version": "MEM0_AZURE_OPENAI_API_VERSION",
            "chat_deployment": "AZURE_OPENAI_CHAT_DEPLOYMENT",
            "embedding_deployment": "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
            "embedding_dimensions": "MEM0_EMBEDDING_DIMENSIONS",
            "collection": "MEM0_QDRANT_COLLECTION",
            "retention_days": "MEMORY_RETENTION_DAYS",
            "scan_limit": "MEMORY_SCAN_LIMIT",
            "search_limit": "MEMORY_SEARCH_LIMIT",
            "min_score": "MEMORY_MIN_SCORE",
            "memory_tokens": "MEMORY_CONTEXT_TOKENS",
            "context_tokens": "MEMORY_TOTAL_CONTEXT_TOKENS",
            "summary_tokens": "MEMORY_SUMMARY_TOKENS",
            "recent_turns": "MEMORY_RECENT_TURNS",
            "max_turn_tokens": "MEMORY_MAX_TURN_TOKENS",
            "output_tokens": "MEMORY_OUTPUT_TOKENS",
            "timeout_seconds": "MEMORY_TIMEOUT_SECONDS",
            "token_encoding": "MEMORY_TOKEN_ENCODING",
            "search_endpoint": "AZURE_SEARCH_ENDPOINT",
            "search_index": "AZURE_SEARCH_INDEX_NAME",
            "tts_voice": "MEMORY_TTS_VOICE",
            "speech_key": "AZURE_SPEECH_KEY",
            "speech_region": "AZURE_SPEECH_REGION",
        }
        data: dict[str, object] = {field: required(name) for field, name in names.items()}
        data["qdrant_path"] = local_path("MEM0_QDRANT_PATH")
        data["procedures"] = json.loads(required("MEMORY_APPROVED_PROCEDURES_JSON"))
        try:
            return cls.model_validate(data)
        except ValidationError as error:
            messages = [
                f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
                for item in error.errors(include_input=False)
            ]
            raise ValueError("Invalid memory configuration: " + "; ".join(messages)) from None
