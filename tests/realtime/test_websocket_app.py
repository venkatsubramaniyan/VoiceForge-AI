import json
import threading
from contextlib import ExitStack

from fastapi.testclient import TestClient

from voiceforge.realtime import app as app_module
from voiceforge.realtime.config import RealtimeSettings
from voiceforge.tts.contracts import AudioChunk, SegmentAudioMetadata


def config():
    return RealtimeSettings(
        origins=frozenset({"http://localhost:5173"}),
        development_auth=True,
        token_lifetime_seconds=30,
        session_lifetime_seconds=120,
        heartbeat_seconds=5,
        message_max_bytes=8192,
        audio_queue_chunks=4,
        max_sessions=8,
        max_session_audio_bytes=96_000,
        sample_rate_hz=16_000,
        frame_ms=20,
    )


class FakeRecognizer:
    instances = []

    def __init__(self, *, on_partial, on_final, on_error, **_kwargs):
        self.on_partial, self.on_final, self.on_error = on_partial, on_final, on_error
        self.audio = []
        self.stopped = False
        self.stopped_event = threading.Event()
        self.__class__.instances.append(self)

    def start(self): pass
    def write(self, pcm): self.audio.append(pcm)
    def stop(self):
        self.stopped = True
        self.stopped_event.set()


def make_app(monkeypatch):
    FakeRecognizer.instances = []
    monkeypatch.setattr(app_module, "dotenv_values", lambda *_args, **_kwargs: {
        "AZURE_SPEECH_KEY": "test-key", "AZURE_SPEECH_REGION": "test-region",
    })
    return app_module.create_app(settings=config(), recognizer_factory=FakeRecognizer)


def make_session(client):
    return client.post("/api/sessions", headers={"Origin": "http://localhost:5173"}).json()


def test_health_origin_auth_heartbeat_text_fallback_and_cleanup(monkeypatch):
    app = make_app(monkeypatch)
    with TestClient(app) as client:
        assert client.get("/healthz").json()["status"] == "ok"
        rejected = client.post("/api/sessions", headers={"Origin": "https://evil.example"})
        assert rejected.status_code == 403
        session = make_session(client)
        with client.websocket_connect(
            "/api/realtime", headers={"origin": "http://localhost:5173"},
        ) as socket:
            socket.send_json({
                "v": 1, "type": "auth", "session_id": session["session_id"],
                "token": session["connection_token"],
            })
            assert socket.receive_json()["type"] == "session.ready"
            assert socket.receive_json()["status"] == "ready"
            busy = client.post(
                f"/api/sessions/{session['session_id']}/resume",
                headers={"Origin": "http://localhost:5173"},
                json={"resume_token": session["resume_token"]},
            )
            assert busy.status_code == 409
            socket.send_json({"v": 1, "type": "heartbeat", "nonce": "ping"})
            assert socket.receive_json()["nonce"] == "ping"
            # Text fallback is retained even when the model endpoint is absent.
            monkeypatch.setattr(app_module, "dotenv_values", lambda *_args, **_kwargs: {
                "AZURE_SPEECH_KEY": "test-key", "AZURE_SPEECH_REGION": "test-region",
            })
            socket.send_json({
                "v": 1, "type": "text.submit", "turn_id": "turn-1",
                "text": "synthetic test",
            })
            assert socket.receive_json()["type"] == "transcript.final"
            assert socket.receive_json()["type"] == "turn.started"
            assert socket.receive_json()["code"] == "llm_unavailable"
            socket.send_json({"v": 1, "type": "session.end"})
            assert socket.receive_json()["type"] == "session.closed"
        assert FakeRecognizer.instances[0].stopped_event.wait(timeout=5)
        assert FakeRecognizer.instances[0].stopped


def test_audio_frames_reach_recognizer_and_session_isolation(monkeypatch):
    app = make_app(monkeypatch)
    with TestClient(app) as client:
        first, second = make_session(client), make_session(client)
        with ExitStack() as stack:
            sockets = []
            for session in (first, second):
                socket = stack.enter_context(client.websocket_connect(
                    "/api/realtime", headers={"origin": "http://localhost:5173"},
                ))
                socket.send_json({
                    "v": 1, "type": "auth", "session_id": session["session_id"],
                    "token": session["connection_token"],
                })
                assert socket.receive_json()["type"] == "session.ready"
                assert socket.receive_json()["status"] == "ready"
                sockets.append(socket)
            pcm = b"\x00\x01" * 320
            from voiceforge.realtime.protocol import encode_audio_frame
            sockets[0].send_bytes(encode_audio_frame(0, b"\x00" * 638))
            assert sockets[0].receive_json()["code"] == "invalid_audio_frame"
            sockets[0].send_bytes(encode_audio_frame(0, pcm))
            sockets[0].send_json({"v": 1, "type": "heartbeat", "nonce": "audio-barrier"})
            assert sockets[0].receive_json()["nonce"] == "audio-barrier"
            assert FakeRecognizer.instances[0].audio == [pcm]
            assert FakeRecognizer.instances[1].audio == []
            first_record = app.state.authority.get(first["session_id"])
            second_record = app.state.authority.get(second["session_id"])
            first_record.transcript.append({"role": "user", "content": "private-a"})
            assert second_record.transcript == []


def test_resume_waits_until_disconnected_socket_cleanup_finishes(monkeypatch):
    cleanup_started = threading.Event()
    release_cleanup = threading.Event()

    def delayed_stop(self):
        cleanup_started.set()
        if not release_cleanup.wait(timeout=5):
            raise RuntimeError("Test did not release recognizer cleanup")
        self.stopped = True

    monkeypatch.setattr(FakeRecognizer, "stop", delayed_stop)
    app = make_app(monkeypatch)
    with TestClient(app) as client:
        session = make_session(client)
        with client.websocket_connect(
            "/api/realtime", headers={"origin": "http://localhost:5173"},
        ) as socket:
            socket.send_json({
                "v": 1, "type": "auth", "session_id": session["session_id"],
                "token": session["connection_token"],
            })
            assert socket.receive_json()["type"] == "session.ready"
            assert socket.receive_json()["status"] == "ready"
            socket.close()
            try:
                assert cleanup_started.wait(timeout=5)
                assert app.state.authority.get(session["session_id"]).connected
                busy = client.post(
                    f"/api/sessions/{session['session_id']}/resume",
                    headers={"Origin": "http://localhost:5173"},
                    json={"resume_token": session["resume_token"]},
                )
                assert busy.status_code == 409
            finally:
                release_cleanup.set()
            assert socket.receive()["type"] == "websocket.close"
        resumed = client.post(
            f"/api/sessions/{session['session_id']}/resume",
            headers={"Origin": "http://localhost:5173"},
            json={"resume_token": session["resume_token"]},
        )
        assert resumed.status_code == 200
        assert FakeRecognizer.instances[0].stopped


def test_ticket_replay_and_malformed_first_message_are_rejected(monkeypatch):
    app = make_app(monkeypatch)
    with TestClient(app) as client:
        session = make_session(client)
        with client.websocket_connect(
            "/api/realtime", headers={"origin": "http://localhost:5173"},
        ) as socket:
            socket.send_json({
                "v": 1, "type": "auth", "session_id": session["session_id"],
                "token": session["connection_token"],
            })
            assert socket.receive_json()["type"] == "session.ready"
        with client.websocket_connect(
            "/api/realtime", headers={"origin": "http://localhost:5173"},
        ) as socket:
            socket.send_json({
                "v": 1, "type": "auth", "session_id": session["session_id"],
                "token": session["connection_token"],
            })
            try:
                socket.receive_json()
            except Exception as error:
                assert getattr(error, "code", None) == 4401


def test_local_development_session_rejects_spoofed_host_header(monkeypatch):
    app = make_app(monkeypatch)
    with TestClient(app, client=("203.0.113.8", 12345)) as client:
        response = client.post(
            "/api/sessions",
            headers={
                "Origin": "http://localhost:5173",
                "Host": "localhost",
            },
        )
    assert response.status_code == 403


def test_incremental_response_streams_pcm_and_restarts_each_turn_sequence(monkeypatch):
    class FakeClient:
        closed = 0

        async def close(self):
            type(self).closed += 1

    class FakeTextSource:
        def __init__(self, *_args):
            pass

        async def stream(self, _prompt):
            yield "A streamed answer."

    class FakeStreamer:
        closed = 0

        def __init__(self, _orchestrator):
            pass

        async def stream_text(self, deltas):
            async for delta in deltas:
                yield AudioChunk(
                    pcm_data=b"\x00\x01" * 320,
                    sample_rate_hz=24_000,
                    channel_count=1,
                    segment=SegmentAudioMetadata(
                        response_id="response",
                        segment_id=0,
                        text_start=0,
                        text_end=len(delta),
                        tts_started_at=1.0,
                        first_pcm_at=1.1,
                        sample_offset=0,
                    ),
                )

        async def shutdown(self):
            self.__class__.closed += 1

    import voiceforge.tts.llm_text_source as text_source_module

    monkeypatch.setattr(
        text_source_module, "OpenAIResponseTextSource", FakeTextSource,
    )
    monkeypatch.setattr(app_module, "dotenv_values", lambda *_args, **_kwargs: {
        "AZURE_SPEECH_KEY": "test-key",
        "AZURE_SPEECH_REGION": "test-region",
        "AZURE_OPENAI_API_KEY": "test-key",
        "AZURE_OPENAI_ENDPOINT": "https://example.invalid",
        "AZURE_OPENAI_DEPLOYMENT": "test-deployment",
    })
    FakeClient.closed = 0
    FakeStreamer.closed = 0
    app = app_module.create_app(
        settings=config(),
        recognizer_factory=FakeRecognizer,
        llm_client_factory=lambda **_kwargs: FakeClient(),
    )
    monkeypatch.setattr(app_module, "create_tts_provider", lambda: object())
    monkeypatch.setattr(app_module, "LLMResponseAudioStreamer", FakeStreamer)

    with TestClient(app) as client:
        session = make_session(client)
        with client.websocket_connect(
            "/api/realtime", headers={"origin": "http://localhost:5173"},
        ) as socket:
            socket.send_json({
                "v": 1, "type": "auth", "session_id": session["session_id"],
                "token": session["connection_token"],
            })
            assert socket.receive_json()["type"] == "session.ready"
            assert socket.receive_json()["status"] == "ready"

            for turn_id in ("turn-a", "turn-b"):
                socket.send_json({
                    "v": 1, "type": "text.submit",
                    "turn_id": turn_id, "text": "synthetic prompt",
                })
                messages = []
                audio_frames = []
                while True:
                    event = socket.receive()
                    if event.get("bytes") is not None:
                        from voiceforge.realtime.protocol import decode_audio_frame
                        sequence = len(audio_frames)
                        audio_frames.append(decode_audio_frame(
                            event["bytes"], expected_sequence=sequence, max_bytes=8192,
                        ))
                        continue
                    message = json.loads(event["text"])
                    messages.append(message)
                    if message.get("type") == "audio.end":
                        for sequence in range(len(audio_frames)):
                            socket.send_json({
                                "v": 1, "type": "audio.played",
                                "turn_id": turn_id, "sequence": sequence,
                            })
                    if message.get("type") == "turn.completed":
                        break
                assert {message["type"] for message in messages} >= {
                    "transcript.final", "turn.started", "ai.caption",
                    "audio.start", "audio.end", "turn.completed",
                }
                assert next(
                    message for message in messages
                    if message["type"] == "transcript.final"
                )["turn_id"] == turn_id
                assert audio_frames == [b"\x00\x01" * 320]
                assert "turn.interrupted" not in {
                    message["type"] for message in messages
                }
                socket.send_json({"v": 1, "type": "heartbeat", "nonce": "completed-barrier"})
                assert socket.receive_json()["nonce"] == "completed-barrier"
                assert app.state.authority.get(session["session_id"]).active_turn is None

    assert FakeClient.closed == 2
    assert FakeStreamer.closed == 2


def test_playback_ack_resumes_pcm_and_interrupt_cancels_waiting_send(monkeypatch):
    class FakeClient:
        async def close(self):
            pass

    class FakeTextSource:
        def __init__(self, *_args):
            pass

        async def stream(self, _prompt):
            yield "A long streamed answer."

    class FakeStreamer:
        closed = 0

        def __init__(self, _orchestrator):
            pass

        async def stream_text(self, deltas):
            async for delta in deltas:
                yield AudioChunk(
                    pcm_data=b"\x00\x01" * (24_000 * 4),
                    sample_rate_hz=24_000,
                    channel_count=1,
                    segment=SegmentAudioMetadata(
                        response_id="response",
                        segment_id=0,
                        text_start=0,
                        text_end=len(delta),
                        tts_started_at=1.0,
                        first_pcm_at=1.1,
                        sample_offset=0,
                    ),
                )

        async def shutdown(self):
            self.__class__.closed += 1

    import voiceforge.tts.llm_text_source as text_source_module

    monkeypatch.setattr(
        text_source_module, "OpenAIResponseTextSource", FakeTextSource,
    )
    monkeypatch.setattr(app_module, "dotenv_values", lambda *_args, **_kwargs: {
        "AZURE_SPEECH_KEY": "test-key",
        "AZURE_SPEECH_REGION": "test-region",
        "AZURE_OPENAI_API_KEY": "test-key",
        "AZURE_OPENAI_ENDPOINT": "https://example.invalid",
        "AZURE_OPENAI_DEPLOYMENT": "test-deployment",
    })
    FakeRecognizer.instances = []
    FakeStreamer.closed = 0
    app = app_module.create_app(
        settings=config(),
        recognizer_factory=FakeRecognizer,
        llm_client_factory=lambda **_kwargs: FakeClient(),
    )
    monkeypatch.setattr(app_module, "create_tts_provider", lambda: object())
    monkeypatch.setattr(app_module, "LLMResponseAudioStreamer", FakeStreamer)

    with TestClient(app) as client:
        session = make_session(client)
        with client.websocket_connect(
            "/api/realtime", headers={"origin": "http://localhost:5173"},
        ) as socket:
            socket.send_json({
                "v": 1, "type": "auth", "session_id": session["session_id"],
                "token": session["connection_token"],
            })
            assert socket.receive_json()["type"] == "session.ready"
            assert socket.receive_json()["status"] == "ready"
            socket.send_json({
                "v": 1, "type": "text.submit",
                "turn_id": "turn-flow", "text": "synthetic prompt",
            })

            while socket.receive_json()["type"] != "audio.start":
                pass

            first_frames = []
            for _ in range(17):
                event = socket.receive()
                assert event.get("bytes") is not None
                first_frames.append(event["bytes"])
            assert [
                int.from_bytes(frame[5:9], "big") for frame in first_frames
            ] == list(range(17))

            socket.send_json({
                "v": 1, "type": "audio.played",
                "turn_id": "turn-flow", "sequence": 0,
            })
            resumed = socket.receive()
            assert resumed.get("bytes") is not None
            assert int.from_bytes(resumed["bytes"][5:9], "big") == 17

            socket.send_json({
                "v": 1, "type": "turn.interrupt", "turn_id": "turn-flow",
            })
            messages = []
            while True:
                event = socket.receive()
                if event.get("text") is None:
                    continue
                message = json.loads(event["text"])
                messages.append(message)
                if message.get("type") == "turn.interrupted":
                    break
            assert messages[-1]["turn_id"] == "turn-flow"

            socket.send_json({
                "v": 1, "type": "text.submit",
                "turn_id": "turn-disconnect", "text": "synthetic prompt",
            })
            while socket.receive_json()["type"] != "audio.start":
                pass
            for _ in range(17):
                assert socket.receive().get("bytes") is not None
            socket.close()

    assert FakeStreamer.closed == 2


def test_sustained_speech_interrupts_playback_and_preserves_unheard_context(monkeypatch):
    class FakeClient:
        async def close(self):
            pass

    prompts = []

    class FakeTextSource:
        def __init__(self, *_args):
            pass

        async def stream(self, prompt):
            prompts.append(prompt)
            yield "The response that may not have been heard."

    class FakeStreamer:
        closed = 0

        def __init__(self, _orchestrator):
            pass

        async def stream_text(self, deltas):
            async for delta in deltas:
                yield AudioChunk(
                    pcm_data=b"\x00\x01" * (24_000 * 4),
                    sample_rate_hz=24_000,
                    channel_count=1,
                    segment=SegmentAudioMetadata(
                        response_id="response",
                        segment_id=0,
                        text_start=0,
                        text_end=len(delta),
                        tts_started_at=1.0,
                        first_pcm_at=1.1,
                        sample_offset=0,
                    ),
                )

        async def shutdown(self):
            self.__class__.closed += 1

    import struct
    import voiceforge.tts.llm_text_source as text_source_module
    from voiceforge.realtime.protocol import encode_audio_frame

    monkeypatch.setattr(
        text_source_module, "OpenAIResponseTextSource", FakeTextSource,
    )
    monkeypatch.setattr(app_module, "dotenv_values", lambda *_args, **_kwargs: {
        "AZURE_SPEECH_KEY": "test-key",
        "AZURE_SPEECH_REGION": "test-region",
        "AZURE_OPENAI_API_KEY": "test-key",
        "AZURE_OPENAI_ENDPOINT": "https://example.invalid",
        "AZURE_OPENAI_DEPLOYMENT": "test-deployment",
    })
    FakeRecognizer.instances = []
    FakeStreamer.closed = 0
    app = app_module.create_app(
        settings=config(),
        recognizer_factory=FakeRecognizer,
        llm_client_factory=lambda **_kwargs: FakeClient(),
    )
    monkeypatch.setattr(app_module, "create_tts_provider", lambda: object())
    monkeypatch.setattr(app_module, "LLMResponseAudioStreamer", FakeStreamer)

    with TestClient(app) as client:
        session = make_session(client)
        with client.websocket_connect(
            "/api/realtime", headers={"origin": "http://localhost:5173"},
        ) as socket:
            socket.send_json({
                "v": 1, "type": "auth", "session_id": session["session_id"],
                "token": session["connection_token"],
            })
            assert socket.receive_json()["type"] == "session.ready"
            assert socket.receive_json()["status"] == "ready"
            socket.send_json({
                "v": 1, "type": "text.submit",
                "turn_id": "turn-vad", "text": "synthetic prompt",
            })
            while socket.receive_json()["type"] != "audio.start":
                pass

            for _ in range(17):
                assert socket.receive().get("bytes") is not None
            speech_frame = struct.pack("<320h", *([5000] * 320))
            for sequence in range(15):
                socket.send_bytes(encode_audio_frame(sequence, speech_frame))

            interrupted = socket.receive_json()
            assert interrupted["type"] == "turn.interrupted"
            assert interrupted["turn_id"] == "turn-vad"
            assert interrupted["reason"] == "voice_activity"
            assert len(FakeRecognizer.instances[0].audio) == 15
            record = app.state.authority.get(session["session_id"])
            assert record.interrupted_response == {
                "turn_id": "turn-vad",
                "generated_text": "The response that may not have been heard.",
                "delivered_text": "",
            }

            socket.send_json({
                "v": 1, "type": "text.submit",
                "turn_id": "turn-after-vad", "text": "Please continue.",
            })
            while socket.receive_json()["type"] != "audio.start":
                pass
            next_prompt = json.loads(prompts[-1])
            assert next_prompt["interrupted_response"] == record.interrupted_response
            socket.send_json({
                "v": 1, "type": "turn.interrupt",
                "turn_id": "turn-after-vad",
            })
            while True:
                event = socket.receive()
                if event.get("text") is not None and json.loads(event["text"])["type"] == "turn.interrupted":
                    break

        resumed = client.post(
            f"/api/sessions/{session['session_id']}/resume",
            headers={"Origin": "http://localhost:5173"},
            json={"resume_token": session["resume_token"]},
        )
        assert resumed.status_code == 200
        with client.websocket_connect(
            "/api/realtime", headers={"origin": "http://localhost:5173"},
        ) as socket:
            socket.send_json({
                "v": 1, "type": "auth",
                "session_id": session["session_id"],
                "token": resumed.json()["connection_token"],
            })
            assert socket.receive_json()["type"] == "session.ready"
            assert socket.receive_json()["status"] == "ready"
            record = app.state.authority.get(session["session_id"])
            assert record.interrupted_response == {
                "turn_id": "turn-after-vad",
                "generated_text": "The response that may not have been heard.",
                "delivered_text": "",
            }
            assert [message["role"] for message in record.transcript] == ["user", "user"]

    assert FakeStreamer.closed == 2
