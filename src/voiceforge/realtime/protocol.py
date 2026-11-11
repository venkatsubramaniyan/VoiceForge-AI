from __future__ import annotations

import json
import struct
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError


PROTOCOL_VERSION = 1
_BINARY_HEADER = struct.Struct("!4sBII")
_BINARY_MAGIC = b"VF12"
_AUDIO_BYTES_PER_FRAME = 2
class _Message(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    v: Literal[1]
    type: str


class AuthMessage(_Message):
    type: Literal["auth"]
    session_id: str = Field(min_length=16, max_length=64)
    token: str = Field(min_length=32, max_length=256)


class TextMessage(_Message):
    type: Literal["text.submit"]
    turn_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=4096)


class InterruptMessage(_Message):
    type: Literal["turn.interrupt"]
    turn_id: str = Field(min_length=1, max_length=64)


class AudioPlayedMessage(_Message):
    type: Literal["audio.played"]
    turn_id: str = Field(min_length=1, max_length=64)
    sequence: int = Field(ge=0, le=0xFFFFFFFF, strict=True)


class HeartbeatMessage(_Message):
    type: Literal["heartbeat"]
    nonce: str = Field(min_length=1, max_length=64)


class EndMessage(_Message):
    type: Literal["session.end"]


_CONTROL = TypeAdapter(Annotated[
    Union[
        AuthMessage, TextMessage, InterruptMessage, AudioPlayedMessage,
        HeartbeatMessage, EndMessage,
    ],
    Field(discriminator="type"),
])


def parse_control(
    raw: str,
) -> AuthMessage | TextMessage | InterruptMessage | AudioPlayedMessage | HeartbeatMessage | EndMessage:
    try:
        value = json.loads(raw)
        if not isinstance(value, dict) or value.get("v") != PROTOCOL_VERSION:
            raise ValueError("Unsupported protocol version")
        return _CONTROL.validate_python(value)
    except (json.JSONDecodeError, ValidationError, ValueError, TypeError):
        raise ValueError("Invalid version 1 control message") from None


def encode_audio_frame(sequence: int, pcm: bytes, *, channels: int = 1, sample_width: int = 2) -> bytes:
    frame_width = channels * sample_width
    if sequence < 0 or sequence > 0xFFFFFFFF or not pcm or len(pcm) % frame_width:
        raise ValueError("Invalid PCM output frame")
    frames = len(pcm) // frame_width
    return _BINARY_HEADER.pack(_BINARY_MAGIC, PROTOCOL_VERSION, sequence, frames) + pcm


def decode_audio_frame(payload: bytes, *, expected_sequence: int, max_bytes: int) -> bytes:
    if len(payload) < _BINARY_HEADER.size + 2 or len(payload) > max_bytes:
        raise ValueError("Audio frame size is invalid")
    magic, version, sequence, frames = _BINARY_HEADER.unpack_from(payload)
    pcm = payload[_BINARY_HEADER.size:]
    if (
        magic != _BINARY_MAGIC or version != PROTOCOL_VERSION
        or sequence != expected_sequence or frames <= 0
        or len(pcm) != frames * _AUDIO_BYTES_PER_FRAME
    ):
        raise ValueError("Audio frame header, order or PCM length is invalid")
    return pcm
