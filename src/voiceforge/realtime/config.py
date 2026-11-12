from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values


ROOT = Path(__file__).resolve().parents[3]


def _integer(values: dict[str, str | None], name: str, default: int, low: int, high: int) -> int:
    raw = values.get(name)
    try:
        value = int(raw) if raw else default
    except ValueError:
        raise ValueError(f"{name} must be an integer from {low} to {high}") from None
    if not low <= value <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}")
    return value


def _flag(values: dict[str, str | None], name: str, default: str = "0") -> bool:
    value = values.get(name) or default
    if value not in {"0", "1"}:
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


def _decimal(
    values: dict[str, str | None],
    name: str,
    default: float,
    low: float,
    high: float,
) -> float:
    raw = values.get(name)
    try:
        value = float(raw) if raw else default
    except ValueError:
        raise ValueError(f"{name} must be a number from {low} to {high}") from None
    if not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low} to {high}")
    return value


@dataclass(frozen=True)
class RealtimeSettings:
    origins: frozenset[str]
    development_auth: bool
    token_lifetime_seconds: int
    session_lifetime_seconds: int
    heartbeat_seconds: int
    message_max_bytes: int
    audio_queue_chunks: int
    max_sessions: int
    max_session_audio_bytes: int
    sample_rate_hz: int
    frame_ms: int
    vad_enabled: bool = True
    vad_rms_threshold: float = 0.035
    barge_in_min_speech_ms: int = 300
    issuer: str = "voiceforge-realtime"
    audience: str = "voiceforge-browser"
    signing_key: bytes | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> RealtimeSettings:
        values = dict(dotenv_values(env_file or ROOT / ".env", interpolate=False))
        origin_text = values.get("VOICEFORGE_REALTIME_ALLOWED_ORIGINS") or (
            "http://localhost:5173,http://127.0.0.1:5173"
        )
        origins = frozenset(item.strip().rstrip("/") for item in origin_text.split(",") if item.strip())
        if not origins or any(not item.startswith(("http://", "https://")) for item in origins):
            raise ValueError("VOICEFORGE_REALTIME_ALLOWED_ORIGINS must contain HTTP(S) origins")
        development_auth = _flag(values, "VOICEFORGE_REALTIME_DEV_AUTH", "1")
        signing_key_value = values.get("VOICEFORGE_REALTIME_SIGNING_KEY") or ""
        if not development_auth and len(signing_key_value.encode("utf-8")) < 32:
            raise ValueError(
                "Production realtime mode requires a signing key of at least 32 bytes"
            )
        return cls(
            origins=origins,
            development_auth=development_auth,
            token_lifetime_seconds=_integer(values, "VOICEFORGE_REALTIME_TOKEN_LIFETIME_SECONDS", 60, 10, 300),
            session_lifetime_seconds=_integer(values, "VOICEFORGE_REALTIME_SESSION_LIFETIME_SECONDS", 1800, 60, 86400),
            heartbeat_seconds=_integer(values, "VOICEFORGE_REALTIME_HEARTBEAT_SECONDS", 20, 5, 120),
            message_max_bytes=_integer(values, "VOICEFORGE_REALTIME_MESSAGE_MAX_BYTES", 8192, 1024, 65536),
            audio_queue_chunks=_integer(values, "VOICEFORGE_REALTIME_AUDIO_QUEUE_CHUNKS", 32, 1, 256),
            max_sessions=_integer(values, "VOICEFORGE_REALTIME_MAX_SESSIONS", 16, 1, 1024),
            max_session_audio_bytes=_integer(values, "VOICEFORGE_REALTIME_MAX_SESSION_AUDIO_BYTES", 48_000 * 60 * 10, 48_000, 48_000 * 60 * 60),
            sample_rate_hz=16_000,
            frame_ms=20,
            vad_enabled=_flag(values, "VOICEFORGE_REALTIME_VAD_ENABLED", "1"),
            vad_rms_threshold=_decimal(
                values, "VOICEFORGE_REALTIME_VAD_RMS_THRESHOLD", 0.035, 0.001, 0.5,
            ),
            barge_in_min_speech_ms=_integer(
                values, "VOICEFORGE_REALTIME_BARGE_IN_MIN_SPEECH_MS", 300, 100, 2000,
            ),
            signing_key=signing_key_value.encode("utf-8") or None,
        )
