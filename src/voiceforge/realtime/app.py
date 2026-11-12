from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import logging
import math
import time
import uuid
from collections.abc import Callable
from typing import Any

from dotenv import dotenv_values
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from openai import AsyncOpenAI
from starlette.responses import JSONResponse

from voiceforge.tts.provider_factory import create_tts_provider
from voiceforge.tts.response_streamer import LLMResponseAudioStreamer
from voiceforge.tts.stream_orchestrator import TTSStreamOrchestrator

from .auth import AuthorizationError, SessionAuthority, SessionBusyError
from .azure_push_stt import AzurePushRecognizer
from .config import ROOT, RealtimeSettings
from .voice_activity import RmsVoiceActivityGate
from .protocol import (
    AudioPlayedMessage, AuthMessage, EndMessage, HeartbeatMessage,
    InterruptMessage, TextMessage, decode_audio_frame, encode_audio_frame,
    parse_control,
)


logger = logging.getLogger(__name__)
_PLAYBACK_WINDOW_SECONDS = 3.0
_PLAYBACK_ACK_TIMEOUT_SECONDS = 30.0
_VOICE_INSTRUCTIONS = (
    "You are VoiceForge AI, a friendly Indian e-commerce voice support assistant. "
    "Give concise, natural spoken responses. Do not invent order status, refund "
    "timelines, company policies, account access or actions. If the conversation "
    "contains an interrupted_response, its generated_text may not have been heard; "
    "treat delivered_text as the only approximate record of what was played and "
    "do not claim the rest was already communicated."
)


async def _cancel_task_and_wait(task: asyncio.Task[Any]) -> None:
    if not task.done():
        task.cancel()
    await asyncio.gather(task, return_exceptions=True)


class _PlaybackCredits:
    def __init__(self, turn_id: str) -> None:
        self.turn_id = turn_id
        self._condition = asyncio.Condition()
        self._pending: dict[int, float] = {}
        self._outstanding_seconds = 0.0
        self._closed = False
        self._segment_texts: dict[int, str] = {}
        self._segment_frames: dict[int, set[int]] = {}
        self._completed_segments: set[int] = set()
        self._acknowledged_frames: set[int] = set()

    async def send_frame(
        self,
        sequence: int,
        pcm: bytes,
        *,
        sample_rate_hz: int,
        frame_width: int,
        send: Callable[[], Any],
        segment_id: int | None = None,
    ) -> None:
        duration = len(pcm) / frame_width / sample_rate_hz
        if duration <= 0 or duration > _PLAYBACK_WINDOW_SECONDS:
            raise ValueError("Audio frame exceeds the playback credit window")

        async with self._condition:
            while (
                not self._closed
                and self._outstanding_seconds + duration > _PLAYBACK_WINDOW_SECONDS
            ):
                await self._condition.wait()
            if self._closed:
                raise asyncio.CancelledError
            self._pending[sequence] = duration
            self._outstanding_seconds += duration
            if segment_id is not None:
                self._segment_frames.setdefault(segment_id, set()).add(sequence)

        try:
            await send()
        except BaseException:
            async with self._condition:
                pending_duration = self._pending.pop(sequence, 0.0)
                self._outstanding_seconds -= pending_duration
                if segment_id is not None:
                    self._segment_frames.get(segment_id, set()).discard(sequence)
                self._condition.notify_all()
            raise

    async def acknowledge(self, turn_id: str, sequence: int) -> bool:
        async with self._condition:
            if self._closed or turn_id != self.turn_id:
                return False
            duration = self._pending.pop(sequence, None)
            if duration is None:
                return False
            self._acknowledged_frames.add(sequence)
            self._outstanding_seconds -= duration
            self._condition.notify_all()
            return True

    def register_segment(self, segment_id: int, text: str) -> None:
        self._segment_texts[segment_id] = text
        self._segment_frames.setdefault(segment_id, set())

    def complete_segment(self, segment_id: int) -> None:
        self._completed_segments.add(segment_id)

    def delivered_text(self) -> str:
        return "".join(
            self._segment_texts[segment_id]
            for segment_id in sorted(self._completed_segments)
            if self._segment_frames.get(segment_id)
            and self._segment_frames[segment_id] <= self._acknowledged_frames
        )

    async def close(self) -> None:
        async with self._condition:
            self._closed = True
            self._pending.clear()
            self._outstanding_seconds = 0.0
            self._segment_frames.clear()
            self._acknowledged_frames.clear()
            self._condition.notify_all()

    async def wait_until_drained(self, timeout: float) -> bool:
        async with self._condition:
            try:
                await asyncio.wait_for(
                    self._condition.wait_for(
                        lambda: self._closed or not self._pending,
                    ),
                    timeout=timeout,
                )
            except TimeoutError:
                return False
            return not self._closed


def _is_loopback_request(request: Request) -> bool:
    host = request.client.host if request.client else ""
    if host == "testclient":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def create_app(
    *,
    settings: RealtimeSettings | None = None,
    recognizer_factory: Callable[..., Any] = AzurePushRecognizer,
    llm_client_factory: Callable[..., Any] = AsyncOpenAI,
) -> FastAPI:
    config = settings or RealtimeSettings.from_env()
    authority = SessionAuthority(config, signing_key=config.signing_key)
    app = FastAPI(title="VoiceForge Realtime API", version="1.0.0")
    app.state.settings = config
    app.state.authority = authority
    app.state.recognizer_factory = recognizer_factory
    app.state.llm_client_factory = llm_client_factory
    app.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(config.origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    def check_origin(request: Request) -> str:
        origin = request.headers.get("origin", "").rstrip("/")
        if origin not in config.origins:
            raise AuthorizationError("Browser origin is not allowed")
        if config.development_auth and not _is_loopback_request(request):
            raise AuthorizationError("Development session issuance is loopback-only")
        return origin

    @app.get("/healthz")
    async def health() -> dict[str, str]:
        return {"status": "ok", "protocol": "1"}

    @app.post("/api/sessions")
    async def create_session(request: Request) -> Any:
        try:
            check_origin(request)
        except AuthorizationError as error:
            return JSONResponse({"error": str(error)}, status_code=403)
        if not config.development_auth:
            return JSONResponse(
                {"error": "Configure a trusted host identity issuer before enabling session issuance"},
                status_code=503,
            )
        try:
            session, token, resume = authority.create()
        except AuthorizationError as error:
            return JSONResponse({"error": str(error)}, status_code=429)
        logger.info("Realtime session created session_id=%s", session.session_id)
        return {
            "protocol_version": 1, "session_id": session.session_id,
            "connection_token": token, "resume_token": resume,
            "expires_in": config.session_lifetime_seconds,
            "token_expires_in": config.token_lifetime_seconds,
        }

    @app.post("/api/sessions/{session_id}/resume")
    async def resume_session(session_id: str, request: Request) -> Any:
        try:
            check_origin(request)
            body = await request.json()
            token = body.get("resume_token") if isinstance(body, dict) else None
            if not isinstance(token, str):
                raise AuthorizationError("Session resume is not authorized")
            connection_token, next_resume = authority.resume(session_id, token)
        except SessionBusyError as error:
            return JSONResponse({"error": str(error)}, status_code=409)
        except AuthorizationError as error:
            return JSONResponse({"error": str(error)}, status_code=403)
        except (ValueError, json.JSONDecodeError):
            return JSONResponse({"error": "Invalid resume request"}, status_code=400)
        return {
            "protocol_version": 1, "session_id": session_id,
            "connection_token": connection_token, "resume_token": next_resume,
            "token_expires_in": config.token_lifetime_seconds,
        }

    @app.delete("/api/sessions/{session_id}")
    async def end_session(session_id: str, request: Request) -> Any:
        try:
            check_origin(request)
            body = await request.json()
            if not isinstance(body, dict) or not isinstance(body.get("resume_token"), str):
                raise AuthorizationError("Session termination is not authorized")
            # Rotation verifies ownership and invalidates the supplied resume token;
            # deleting immediately invalidates all outstanding connection tickets.
            authority.resume(session_id, body["resume_token"])
            authority.close(session_id)
        except AuthorizationError as error:
            return JSONResponse({"error": str(error)}, status_code=403)
        return {"status": "closed"}

    @app.websocket("/api/realtime")
    async def realtime(websocket: WebSocket) -> None:
        origin = websocket.headers.get("origin", "").rstrip("/")
        host = websocket.client.host if websocket.client else ""
        is_loopback = host == "testclient"
        if not is_loopback:
            try:
                is_loopback = ipaddress.ip_address(host).is_loopback
            except ValueError:
                is_loopback = False
        try:
            if origin not in config.origins:
                await websocket.close(code=4403, reason="Origin not allowed")
                return
            if config.development_auth and not is_loopback:
                await websocket.close(code=4403, reason="Loopback development only")
                return
            await websocket.accept()
            first = await asyncio.wait_for(websocket.receive_text(), timeout=5)
            if len(first.encode("utf-8")) > config.message_max_bytes:
                raise AuthorizationError("Authentication message is too large")
            auth = parse_control(first)
            if not isinstance(auth, AuthMessage):
                raise AuthorizationError("Authentication must be the first message")
            session = authority.consume(auth.session_id, auth.token)
            if session.connected:
                raise AuthorizationError("Session already has an active connection")
            session.connected = True
        except (AuthorizationError, ValueError, TimeoutError):
            with contextlib.suppress(Exception):
                await websocket.close(code=4401, reason="Authentication failed")
            return
        loop = asyncio.get_running_loop()
        send_lock = asyncio.Lock()
        turn_lock = asyncio.Lock()
        tasks: set[asyncio.Task[Any]] = set()
        recognizer = None
        active_turn_task: asyncio.Task[None] | None = None
        playback_credits: _PlaybackCredits | None = None
        activity_gate = (
            RmsVoiceActivityGate(
                threshold=config.vad_rms_threshold,
                minimum_speech_frames=max(
                    1,
                    math.ceil(config.barge_in_min_speech_ms / config.frame_ms),
                ),
            )
            if config.vad_enabled
            else None
        )
        closing = False
        input_sequence = 0
        received_audio_bytes = 0

        async def send(value: dict[str, Any] | bytes) -> None:
            async with send_lock:
                if isinstance(value, bytes):
                    await websocket.send_bytes(value)
                else:
                    await websocket.send_json({"v": 1, "session_id": session.session_id, **value})

        def finish_task(task: asyncio.Task[Any]) -> None:
            tasks.discard(task)
            if not task.cancelled():
                error = task.exception()
                if error is not None:
                    logger.warning(
                        "Realtime callback failed session_id=%s error_type=%s",
                        session.session_id, type(error).__name__,
                    )

        def schedule(coro: Any) -> None:
            if closing:
                coro.close()
                return
            task = asyncio.create_task(coro)
            tasks.add(task)
            task.add_done_callback(finish_task)

        async def interrupt_turn(
            turn_id: str,
            *,
            reason: str,
            candidate_started_at: float | None = None,
        ) -> bool:
            async with turn_lock:
                if session.active_turn != turn_id:
                    return False
                session.active_turn = None
                task = active_turn_task
                if task is not None:
                    cancel_started = time.monotonic()
                    await _cancel_task_and_wait(task)
                    cancel_wait_ms = (time.monotonic() - cancel_started) * 1000
                else:
                    cancel_wait_ms = 0.0
                await send({
                    "type": "turn.interrupted",
                    "turn_id": turn_id,
                    "reason": reason,
                })
                latency_ms = (
                    (time.monotonic() - candidate_started_at) * 1000
                    if candidate_started_at is not None
                    else None
                )
                logger.info(
                    "Realtime response cancelled session_id=%s turn_id=%s "
                    "reason=%s detection_to_cancel_ms=%s cancel_wait_ms=%.1f",
                    session.session_id,
                    turn_id,
                    reason,
                    f"{latency_ms:.1f}" if latency_ms is not None else "n/a",
                    cancel_wait_ms,
                )
                return True

        async def process_turn(text: str, turn_id: str) -> None:
            nonlocal playback_credits
            credits = _PlaybackCredits(turn_id)
            playback_credits = credits
            output_sequence = 0
            started = time.monotonic()
            await send({"type": "turn.started", "turn_id": turn_id})
            history = session.transcript[-20:]
            prompt = json.dumps(
                {
                    "conversation": history[:-1],
                    "current_user_message": text,
                    "interrupted_response": session.interrupted_response,
                },
                ensure_ascii=False,
            )
            client = None
            streamer = None
            generated: list[str] = []
            segment_ids: set[int] = set()
            active_segment_id: int | None = None
            try:
                values = dict(dotenv_values(ROOT / ".env", interpolate=False))
                api_key = values.get("AZURE_OPENAI_API_KEY") or ""
                endpoint = values.get("AZURE_OPENAI_ENDPOINT") or ""
                model = values.get("AZURE_OPENAI_DEPLOYMENT") or ""
                if not all((api_key, endpoint, model)):
                    await send({
                        "type": "error", "turn_id": turn_id, "code": "llm_unavailable",
                        "message": "AI responses are not configured. You can continue in text mode.",
                    })
                    return
                client = llm_client_factory(api_key=api_key, base_url=endpoint)
                streamer = LLMResponseAudioStreamer(
                    TTSStreamOrchestrator(
                        create_tts_provider(), queue_chunks=config.audio_queue_chunks,
                    )
                )
                # The SDK async stream is adapted to the same validated Module 11
                # text source used by the desktop streaming pipeline.
                from voiceforge.tts.llm_text_source import OpenAIResponseTextSource

                text_source = OpenAIResponseTextSource(client, model, _VOICE_INSTRUCTIONS)

                async def capture_deltas():
                    async for delta in text_source.stream(prompt):
                        generated.append(delta)
                        yield delta

                async for chunk in streamer.stream_text(capture_deltas()):
                    if session.active_turn != turn_id:
                        return
                    if chunk.sample_width_bytes != 2 or chunk.channel_count not in (1, 2):
                        raise ValueError("Realtime playback supports mono/stereo 16-bit PCM")
                    segment = chunk.segment
                    if segment is not None:
                        if (
                            active_segment_id is not None
                            and active_segment_id != segment.segment_id
                        ):
                            credits.complete_segment(active_segment_id)
                        active_segment_id = segment.segment_id
                    if segment is not None and segment.segment_id not in segment_ids:
                        segment_ids.add(segment.segment_id)
                        # The segmenter pulls only as far as the current speakable
                        # segment; previously yielded text is available here.
                        caption = "".join(generated)[segment.text_start:segment.text_end]
                        if caption.strip():
                            credits.register_segment(segment.segment_id, caption)
                            await send({
                                "type": "ai.caption", "turn_id": turn_id,
                                "segment_id": segment.segment_id, "text": caption,
                                "text_start": segment.text_start, "text_end": segment.text_end,
                            })
                            await send({
                                "type": "audio.start", "turn_id": turn_id,
                                "segment_id": segment.segment_id,
                                "sample_rate_hz": chunk.sample_rate_hz,
                                "channels": chunk.channel_count,
                                "sample_width_bytes": chunk.sample_width_bytes,
                            })
                    frame_width = chunk.channel_count * chunk.sample_width_bytes
                    max_pcm = ((config.message_max_bytes - 13) // frame_width) * frame_width
                    for offset in range(0, len(chunk.pcm_data), max_pcm):
                        if session.active_turn != turn_id:
                            return
                        payload = chunk.pcm_data[offset:offset + max_pcm]
                        await credits.send_frame(
                            output_sequence,
                            payload,
                            sample_rate_hz=chunk.sample_rate_hz,
                            frame_width=frame_width,
                            segment_id=segment.segment_id if segment is not None else None,
                            send=lambda: send(encode_audio_frame(
                                output_sequence, payload,
                                channels=chunk.channel_count,
                                sample_width=chunk.sample_width_bytes,
                            )),
                        )
                        output_sequence += 1
                if active_segment_id is not None:
                    credits.complete_segment(active_segment_id)
                await send({"type": "audio.end", "turn_id": turn_id})
                if not await credits.wait_until_drained(_PLAYBACK_ACK_TIMEOUT_SECONDS):
                    session.interrupted_response = {
                        "turn_id": turn_id,
                        "generated_text": "".join(generated).strip(),
                        "delivered_text": credits.delivered_text(),
                    }
                    if session.active_turn == turn_id:
                        session.active_turn = None
                    await send({
                        "type": "turn.interrupted", "turn_id": turn_id,
                        "reason": "playback_ack_timeout",
                    })
                    return
                assistant = "".join(generated).strip()
                if assistant and session.active_turn == turn_id:
                    session.transcript.append(
                        {"role": "assistant", "content": assistant},
                    )
                    session.transcript = session.transcript[-40:]
                    session.interrupted_response = None
                    await send({
                        "type": "turn.completed", "turn_id": turn_id,
                        "elapsed_seconds": time.monotonic() - started,
                    })
            except asyncio.CancelledError:
                session.interrupted_response = {
                    "turn_id": turn_id,
                    "generated_text": "".join(generated).strip(),
                    "delivered_text": credits.delivered_text(),
                }
                logger.info(
                    "Realtime response interrupted session_id=%s turn_id=%s "
                    "generated_chars=%d delivered_chars=%d",
                    session.session_id,
                    turn_id,
                    len(session.interrupted_response["generated_text"]),
                    len(session.interrupted_response["delivered_text"]),
                )
                raise
            except Exception as error:
                logger.warning(
                    "Realtime turn failed session_id=%s turn_id=%s error_type=%s",
                    session.session_id, turn_id, type(error).__name__,
                )
                if session.active_turn == turn_id:
                    await send({
                        "type": "error", "turn_id": turn_id,
                        "code": "turn_failed",
                        "message": "The response could not be completed. Try again or use text mode.",
                    })
            finally:
                if session.active_turn == turn_id:
                    session.active_turn = None
                await credits.close()
                if playback_credits is credits:
                    playback_credits = None
                if streamer is not None:
                    try:
                        await streamer.shutdown()
                    except Exception as error:
                        logger.warning(
                            "Realtime TTS cleanup failed session_id=%s error_type=%s",
                            session.session_id, type(error).__name__,
                        )
                if client is not None:
                    try:
                        await client.close()
                    except Exception as error:
                        logger.warning(
                            "Realtime LLM cleanup failed session_id=%s error_type=%s",
                            session.session_id, type(error).__name__,
                        )

        async def accept_user_text(text: str, turn_id: str) -> None:
            nonlocal active_turn_task
            async with turn_lock:
                previous_turn = session.active_turn
                if previous_turn is not None:
                    if active_turn_task is not None:
                        await _cancel_task_and_wait(active_turn_task)
                    session.active_turn = None
                    await send({"type": "turn.interrupted", "turn_id": previous_turn})
                session.active_turn = turn_id
                await send({"type": "transcript.final", "turn_id": turn_id, "text": text})
                session.transcript.append({"role": "user", "content": text})
                session.transcript = session.transcript[-40:]
                active_turn_task = asyncio.create_task(process_turn(text, turn_id))

        def partial(text: str) -> None:
            schedule(send({
                "type": "transcript.partial", "turn_id": session.active_turn or "",
                "text": text,
            }))

        def final(text: str) -> None:
            turn_id = f"voice-{uuid.uuid4().hex}"
            schedule(accept_user_text(text, turn_id))

        def stt_error() -> None:
            schedule(send({
                "type": "stt.status", "status": "unavailable",
                "message": "Speech recognition stopped. Text input remains available.",
            }))

        try:
            await send({
                "type": "session.ready",
                "sample_rate_hz": config.sample_rate_hz, "channels": 1,
                "sample_width_bytes": 2, "frame_ms": config.frame_ms,
                "heartbeat_seconds": config.heartbeat_seconds,
                "vad_enabled": config.vad_enabled,
                "vad_rms_threshold": config.vad_rms_threshold,
                "barge_in_min_speech_ms": config.barge_in_min_speech_ms,
            })
            values = dict(dotenv_values(ROOT / ".env", interpolate=False))
            if values.get("AZURE_SPEECH_KEY") and values.get("AZURE_SPEECH_REGION"):
                candidate = None
                try:
                    candidate = recognizer_factory(
                        on_partial=lambda text: loop.call_soon_threadsafe(partial, text),
                        on_final=lambda text: loop.call_soon_threadsafe(final, text),
                        on_error=lambda: loop.call_soon_threadsafe(stt_error),
                        key=values["AZURE_SPEECH_KEY"],
                        region=values["AZURE_SPEECH_REGION"],
                    )
                    await asyncio.to_thread(candidate.start)
                    recognizer = candidate
                    await send({"type": "stt.status", "status": "ready"})
                except Exception as error:
                    logger.warning(
                        "Browser STT unavailable session_id=%s error_type=%s",
                        session.session_id, type(error).__name__,
                    )
                    if candidate is not None:
                        try:
                            await asyncio.to_thread(candidate.stop)
                        except Exception as cleanup_error:
                            logger.warning(
                                "Browser STT startup cleanup failed session_id=%s error_type=%s",
                                session.session_id, type(cleanup_error).__name__,
                            )
                    await send({
                        "type": "stt.status", "status": "unavailable",
                        "message": "Speech recognition could not start. Text input is available.",
                    })
            else:
                await send({
                    "type": "stt.status", "status": "unavailable",
                    "message": "Azure Speech is not configured. Text input is available.",
                })

            while True:
                message = await asyncio.wait_for(
                    websocket.receive(), timeout=config.heartbeat_seconds * 2,
                )
                if message.get("type") == "websocket.disconnect":
                    break
                if session.expires_at <= time.time():
                    await send({"type": "error", "code": "session_expired"})
                    break
                raw_text = message.get("text")
                raw_bytes = message.get("bytes")
                if raw_bytes is not None:
                    if recognizer is None:
                        await send({
                            "type": "error", "code": "stt_unavailable",
                            "message": "Microphone transcription is unavailable; use text input.",
                        })
                        continue
                    pcm = decode_audio_frame(
                        raw_bytes, expected_sequence=input_sequence,
                        max_bytes=config.message_max_bytes,
                    )
                    expected_pcm_bytes = (
                        config.sample_rate_hz * config.frame_ms // 1000 * 2
                    )
                    if len(pcm) != expected_pcm_bytes:
                        await send({"type": "error", "code": "invalid_audio_frame"})
                        continue
                    input_sequence += 1
                    received_audio_bytes += len(pcm)
                    if received_audio_bytes > config.max_session_audio_bytes:
                        await send({"type": "error", "code": "session_audio_limit"})
                        break
                    recognizer.write(pcm)
                    active_turn = session.active_turn
                    activity = activity_gate.process(pcm) if activity_gate else None
                    if activity is not None and activity.speech_started:
                        logger.info(
                            "Realtime speech activity confirmed session_id=%s "
                            "turn_id=%s rms=%.4f",
                            session.session_id,
                            active_turn or "none",
                            activity.rms,
                        )
                        if active_turn is not None:
                            await interrupt_turn(
                                active_turn,
                                reason="voice_activity",
                                candidate_started_at=activity.candidate_started_at,
                            )
                    continue
                if raw_text is None or len(raw_text.encode("utf-8")) > config.message_max_bytes:
                    await send({"type": "error", "code": "message_too_large"})
                    continue
                try:
                    control = parse_control(raw_text)
                except ValueError:
                    await send({"type": "error", "code": "invalid_message"})
                    continue
                if isinstance(control, HeartbeatMessage):
                    await send({"type": "heartbeat", "nonce": control.nonce})
                elif isinstance(control, AudioPlayedMessage):
                    if playback_credits is not None:
                        await playback_credits.acknowledge(
                            control.turn_id, control.sequence,
                        )
                elif isinstance(control, TextMessage):
                    if not control.text.strip():
                        await send({"type": "error", "code": "empty_text"})
                    else:
                        await accept_user_text(control.text.strip(), control.turn_id)
                elif isinstance(control, InterruptMessage):
                    await interrupt_turn(
                        control.turn_id,
                        reason="manual",
                    )
                elif isinstance(control, EndMessage):
                    authority.close(session.session_id)
                    await send({"type": "session.closed"})
                    break
                else:
                    await send({"type": "error", "code": "unexpected_message"})
        except (TimeoutError, WebSocketDisconnect):
            logger.info("Realtime connection ended session_id=%s", session.session_id)
        except (ValueError, RuntimeError) as error:
            logger.info(
                "Realtime protocol terminated session_id=%s error_type=%s",
                session.session_id, type(error).__name__,
            )
            with contextlib.suppress(Exception):
                await send({"type": "error", "code": "protocol_error"})
        finally:
            closing = True
            try:
                session.active_turn = None
                pending_tasks = set(tasks)
                if active_turn_task is not None:
                    pending_tasks.add(active_turn_task)
                for task in pending_tasks:
                    task.cancel()
                if pending_tasks:
                    await asyncio.gather(*pending_tasks, return_exceptions=True)
                if recognizer is not None:
                    try:
                        await asyncio.to_thread(recognizer.stop)
                    except Exception as error:
                        logger.warning(
                            "Browser STT cleanup failed session_id=%s error_type=%s",
                            session.session_id, type(error).__name__,
                        )
                try:
                    await websocket.close()
                except Exception as error:
                    logger.debug(
                        "Realtime socket cleanup ended session_id=%s error_type=%s",
                        session.session_id, type(error).__name__,
                    )
            finally:
                session.connected = False

    return app


app = create_app()
