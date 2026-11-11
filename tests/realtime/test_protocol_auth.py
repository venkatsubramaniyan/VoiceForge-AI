import time
from dataclasses import replace

import pytest

from voiceforge.realtime.auth import (
    AuthorizationError, SessionAuthority, SessionBusyError,
)
from voiceforge.realtime.config import RealtimeSettings
from voiceforge.realtime.protocol import decode_audio_frame, encode_audio_frame, parse_control


@pytest.fixture
def settings():
    return RealtimeSettings(
        origins=frozenset({"http://localhost:5173"}),
        development_auth=True,
        token_lifetime_seconds=10,
        session_lifetime_seconds=60,
        heartbeat_seconds=5,
        message_max_bytes=8192,
        audio_queue_chunks=4,
        max_sessions=4,
        max_session_audio_bytes=48_000,
        sample_rate_hz=16_000,
        frame_ms=20,
    )


def test_versioned_control_rejects_unknown_fields_and_versions():
    parsed = parse_control('{"v":1,"type":"heartbeat","nonce":"a"}')
    assert parsed.type == "heartbeat"
    with pytest.raises(ValueError, match="version 1"):
        parse_control('{"v":2,"type":"heartbeat","nonce":"a"}')
    with pytest.raises(ValueError, match="version 1"):
        parse_control('{"v":1,"type":"heartbeat","nonce":"a","secret":"no"}')


def test_audio_played_control_is_turn_scoped_and_sequence_checked():
    parsed = parse_control(
        '{"v":1,"type":"audio.played","turn_id":"turn-a","sequence":7}',
    )
    assert parsed.type == "audio.played"
    assert parsed.turn_id == "turn-a"
    assert parsed.sequence == 7
    with pytest.raises(ValueError, match="version 1"):
        parse_control(
            '{"v":1,"type":"audio.played","turn_id":"turn-a","sequence":-1}',
        )


def test_binary_audio_framing_checks_sequence_size_and_samples():
    pcm = bytes(range(20))
    encoded = encode_audio_frame(0, pcm)
    assert decode_audio_frame(encoded, expected_sequence=0, max_bytes=1024) == pcm
    with pytest.raises(ValueError, match="order"):
        decode_audio_frame(encoded, expected_sequence=1, max_bytes=1024)
    with pytest.raises(ValueError, match="size"):
        decode_audio_frame(encoded, expected_sequence=0, max_bytes=10)
    with pytest.raises(ValueError, match="Invalid PCM"):
        encode_audio_frame(0, b"\x00")


def test_connection_tickets_are_signed_session_scoped_and_single_use(settings):
    authority = SessionAuthority(settings, signing_key=b"k" * 32)
    first, token, resume = authority.create("customer-a")
    second, _, _ = authority.create("customer-b")
    assert authority.consume(first.session_id, token, "customer-a") is first
    with pytest.raises(AuthorizationError, match="already used"):
        authority.consume(first.session_id, token, "customer-a")
    with pytest.raises(AuthorizationError, match="not owned"):
        authority.get_owned(first.session_id, "customer-b")
    with pytest.raises(AuthorizationError):
        authority.consume(second.session_id, token, "customer-a")
    next_ticket, next_resume = authority.resume(first.session_id, resume, "customer-a")
    with pytest.raises(AuthorizationError):
        authority.resume(first.session_id, resume, "customer-a")
    assert authority.consume(first.session_id, next_ticket, "customer-a") is first
    assert next_resume != resume


def test_connection_ticket_expiry_and_session_expiry_are_checked(settings, monkeypatch):
    authority = SessionAuthority(settings, signing_key=b"x" * 32)
    session, ticket, _ = authority.create()
    now = time.time()
    monkeypatch.setattr("voiceforge.realtime.auth.time.time", lambda: now + 11)
    with pytest.raises(AuthorizationError, match="expired"):
        authority.consume(session.session_id, ticket)
    monkeypatch.setattr(
        "voiceforge.realtime.auth.time.time",
        lambda: now + settings.session_lifetime_seconds + 1,
    )
    with pytest.raises(AuthorizationError, match="unavailable"):
        authority.get_owned(session.session_id)


def test_connected_session_cannot_rotate_its_resume_credential(settings):
    authority = SessionAuthority(settings, signing_key=b"w" * 32)
    session, _, resume_token = authority.create()
    session.connected = True
    with pytest.raises(SessionBusyError, match="active connection"):
        authority.resume(session.session_id, resume_token)


def test_expired_sessions_do_not_consume_the_concurrent_session_limit(settings, monkeypatch):
    authority = SessionAuthority(replace(settings, max_sessions=1), signing_key=b"z" * 32)
    session, _, _ = authority.create()
    now = time.time()
    monkeypatch.setattr(
        "voiceforge.realtime.auth.time.time",
        lambda: now + settings.session_lifetime_seconds + 1,
    )
    replacement, _, _ = authority.create()
    assert replacement.session_id != session.session_id
    with pytest.raises(AuthorizationError, match="unavailable"):
        authority.get_owned(session.session_id)
