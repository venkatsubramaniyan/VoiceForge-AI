"""Offline by default. `--live` additionally requires root-dotenv consent."""

import argparse
import asyncio
import hashlib
import json
import logging
import math
import random
import re
import sys
import threading
import time
import wave
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import sounddevice as sd
from dotenv import dotenv_values

from voiceforge.tts.azure_speech_adapter import AzureSpeechTTSConfig, AzureSpeechTTSProvider
from voiceforge.tts.contracts import AudioChunk, TTSProvider
from voiceforge.tts.playback import PCMPlayback
from voiceforge.tts.response_streamer import LLMResponseAudioStreamer
from voiceforge.tts.stream_orchestrator import TTSStreamOrchestrator
from voiceforge.tts.text_preprocessor import TextPreprocessor
from voiceforge.tts.text_segmenter import StreamingTextSegmenter

from .corpus import ROOT, Sample, load_corpus
from .metrics import audio_summary, cost_estimate, summarize, write_report


MAX_RECORDING_BYTES = 32 * 1024 * 1024
PRICING = Path(__file__).with_name("pricing.v1.json")


class EventCapture(logging.Handler):
    """Capture only allowlisted numeric instrumentation, never exception messages."""

    def __init__(self, origin: float, production_origin: float | None = None) -> None:
        super().__init__(logging.INFO)
        self.origin = origin
        self.production_origin = production_origin if production_origin is not None else time.monotonic()
        self.events: list[dict] = []
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        match = re.search(r"stage=([a-z_]+)", message)
        if not match:
            return
        stage = match[1]
        if stage not in {
            "text_first_segment", "segment_end", "segment_enqueue",
            "segment_playback_start", "provider_word_boundary",
            "synthesis_first_audio", "synthesis_completion", "provider_end",
            "pipeline_shutdown", "playback_complete", "llm_first_text", "llm_complete",
        }:
            return
        event: dict[str, Any] = {"stage": stage, "seconds": perf_counter() - self.origin}
        for key in ("segment_id", "text_start", "text_end", "sample_count",
                    "audio_seconds", "text_offset", "word_length", "audio_offset_seconds"):
            field = re.search(rf"\b{key}=([0-9.]+)", message)
            if field:
                event[key] = float(field[1])
        timestamp = re.search(r"\bmonotonic=([0-9.]+)", message)
        if timestamp:
            event["seconds"] = float(timestamp[1]) - self.production_origin
        if hasattr(record, "word_boundary"):
            event["word_boundary"] = asdict(record.word_boundary)
            event["segment_key"] = record.segment_key
        with self._lock:
            self.events.append(event)


class MeasuredProvider:
    def __init__(self, provider: TTSProvider, origin: float) -> None:
        self.provider = provider
        self.origin = origin
        self.calls: list[dict] = []
        self.first_pcm: float | None = None
        self.chunk_count = 0
        self.adjacent_equal_chunks = 0
        self._last_hash: bytes | None = None

    def stream(self, text: str) -> AsyncIterator[AudioChunk]:
        return self._stream(text, None)

    def stream_prepared(self, text: str, processor: TextPreprocessor) -> AsyncIterator[AudioChunk]:
        return self._stream(text, processor)

    async def _stream(self, text: str, processor: TextPreprocessor | None) -> AsyncIterator[AudioChunk]:
        normalized = processor.normalize(text) if processor else text
        call = {
            "start_seconds": perf_counter() - self.origin,
            "end_seconds": None, "first_pcm_seconds": None,
            "submitted_characters": len(normalized), "status": "processing",
        }
        self.calls.append(call)
        prepare = getattr(self.provider, "stream_prepared", None)
        iterator: AsyncIterator[AudioChunk] | None = None
        primary: BaseException | None = None
        try:
            iterator = (
                prepare(text, processor) if prepare is not None and processor is not None
                else self.provider.stream(normalized)
            )
            async for chunk in iterator:
                now = perf_counter() - self.origin
                if self.first_pcm is None:
                    self.first_pcm = now
                if call["first_pcm_seconds"] is None:
                    call["first_pcm_seconds"] = now
                digest = hashlib.sha256(chunk.pcm_data).digest()
                if digest == self._last_hash:
                    self.adjacent_equal_chunks += 1
                self._last_hash = digest
                self.chunk_count += 1
                yield chunk
            call["status"] = "completed"
        except BaseException as error:
            primary = error
            call["status"] = "cancelled" if isinstance(error, (asyncio.CancelledError, GeneratorExit)) else "failed"
            call["error_type"] = type(error).__name__
            call["failure_category"] = (
                "timeout" if isinstance(error, TimeoutError)
                or "timed out" in str(error).lower() or "deadline" in str(error).lower()
                else call["status"]
            )
            raise
        finally:
            call["end_seconds"] = perf_counter() - self.origin
            try:
                if iterator is not None:
                    await iterator.aclose()
            except BaseException as error:
                call["cleanup_error_type"] = type(error).__name__
                if primary is None:
                    raise
            finally:
                call["cleanup_end_seconds"] = perf_counter() - self.origin


class FakeProvider:
    """Deterministic tone, not synthetic speech quality or provider emulation."""

    async def stream(self, text: str) -> AsyncIterator[AudioChunk]:
        samples = np.arange(max(240, len(text) * 24))
        signal = (np.sin(samples * 2 * np.pi * 220 / 24000) * 4000).astype("<i2").tobytes()
        for offset in range(0, len(signal), 480):
            await asyncio.sleep(0)
            yield AudioChunk(
                pcm_data=signal[offset:offset + 480], sample_rate_hz=24000,
                channel_count=1,
            )


class FakeDevice:
    def __init__(self, *, samplerate, channels, dtype, callback, finished_callback) -> None:
        if (samplerate, channels, dtype) != (24000, 1, "int16"):
            raise ValueError("Fake benchmark device only accepts the comparison PCM profile")
        self.callback = callback
        self.finished_callback = finished_callback
        self.latency = 0.0
        self.active = False
        self.stopped = True
        self.closed = False
        self.loop = asyncio.get_running_loop()
        self.handle: asyncio.Handle | None = None

    def start(self) -> None:
        self.active, self.stopped = True, False
        self.handle = self.loop.call_soon(self._pump)

    def _pump(self) -> None:
        if not self.active:
            return
        try:
            self.callback(bytearray(480), 240, None, None)
        except (sd.CallbackStop, sd.CallbackAbort):
            self.active, self.stopped = False, True
            self.finished_callback()
            return
        self.handle = self.loop.call_later(0.001, self._pump)

    def abort(self) -> None:
        self.active, self.stopped = False, True
        if self.handle:
            self.handle.cancel()

    def close(self) -> None:
        self.abort()
        self.closed = True


class MeasuredPlayback(PCMPlayback):
    def __init__(self, origin: float, factory: Callable[..., Any]) -> None:
        super().__init__(factory)
        self.origin = origin
        self.first_playable: float | None = None
        self.device_start: float | None = None
        self.device_latency: float | None = None
        self.first_callback: float | None = None
        self.underrun_callbacks = 0
        self.underrun_frames = 0
        self.device_status_callbacks = 0
        self.callback_frames = 0
        self.enqueued_bytes = 0
        self.consumed_bytes = 0
        self.closed = False
        self.aborted = False
        self._factory = factory

    def _create_output_stream(self, session, metadata):
        def factory(**kwargs):
            callback = kwargs["callback"]

            def measured_callback(outdata, frames, time_info, status):
                if self.first_callback is None:
                    self.first_callback = perf_counter() - self.origin
                if status:
                    self.device_status_callbacks += 1
                with session.lock:
                    before = session.total_consumed_bytes
                self.callback_frames = max(self.callback_frames, frames)
                try:
                    callback(outdata, frames, time_info, status)
                finally:
                    with session.lock:
                        consumed = session.total_consumed_bytes - before
                        eos = session.input_finished.is_set()
                        cancelled = session.cancelled
                    missing = frames - consumed // (metadata[1] * metadata[2])
                    if not eos and not cancelled and missing > 0:
                        self.underrun_callbacks += 1
                        self.underrun_frames += missing

            kwargs["callback"] = measured_callback
            device = self._factory(**kwargs)
            owner = self

            class DeviceProxy:
                def __getattr__(self, name):
                    return getattr(device, name)

                def start(self):
                    device.start()
                    owner.device_start = perf_counter() - owner.origin
                    latency = float(device.latency)
                    owner.device_latency = latency if math.isfinite(latency) and latency >= 0 else None

            return DeviceProxy()

        previous = self._output_stream_factory
        self._output_stream_factory = factory
        try:
            return super()._create_output_stream(session, metadata)
        finally:
            self._output_stream_factory = previous

    async def _write_chunk(self, session, chunk):
        if self.first_playable is None:
            self.first_playable = perf_counter() - self.origin
        await super()._write_chunk(session, chunk)

    async def _release_session(self, session, *, abort):
        try:
            await super()._release_session(session, abort=abort)
        finally:
            self.enqueued_bytes = session.total_enqueued_bytes
            self.consumed_bytes = session.total_consumed_bytes
            self.closed = session.output_stream is None or bool(session.output_stream.closed)
            self.aborted = abort


async def replay(text: str, telemetry: dict, origin: float, delay: float = 0) -> AsyncIterator[str]:
    try:
        for offset in range(0, len(text), 12):
            if delay:
                await asyncio.sleep(delay)
            if telemetry.get("first_delta_seconds") is None:
                telemetry["first_delta_seconds"] = perf_counter() - origin
            yield text[offset:offset + 12]
        telemetry["text_complete_seconds"] = perf_counter() - origin
    finally:
        telemetry["source_closed"] = True


async def run_case(
    sample: Sample, provider_id: str, provider: TTSProvider, processor: TextPreprocessor,
    *, mode: str, repetition: int, output: Path, pricing: dict,
    live: bool = False, device_factory: Callable[..., Any] = FakeDevice,
    source_factory: Callable[[dict, float], AsyncIterator[str]] | None = None,
    model: str = "offline-fake",
    source_kind: str = "fixed_script_replay_not_llm",
) -> dict:
    origin = perf_counter()
    production_origin = time.monotonic()
    telemetry: dict = {"first_delta_seconds": None, "source_closed": False}
    measured = MeasuredProvider(provider, origin)
    orchestrator = TTSStreamOrchestrator(measured, preprocessor=processor)
    streamer = LLMResponseAudioStreamer(orchestrator)
    playback = MeasuredPlayback(origin, device_factory)
    capture = EventCapture(origin, production_origin)
    log = logging.getLogger("voiceforge.tts")
    previous_level = log.level
    previous_propagate = log.propagate
    log.setLevel(logging.INFO)
    log.propagate = False
    log.addHandler(capture)
    payload = bytearray()
    metadata: tuple[int, int, int] | None = None
    chunks = 0
    segments: dict[int, dict] = {}
    input_source = source_factory(telemetry, origin) if source_factory else replay(sample["text"], telemetry, origin)
    received_text = ""

    async def observe_source():
        nonlocal received_text
        primary_error: BaseException | None = None
        try:
            async for delta in input_source:
                if len(received_text) + len(delta) > 4096:
                    raise ValueError("Benchmark text limit exceeded")
                received_text += delta
                if telemetry["first_delta_seconds"] is None:
                    telemetry["first_delta_seconds"] = perf_counter() - origin
                yield delta
            telemetry["text_complete_seconds"] = perf_counter() - origin
        except BaseException as error:
            primary_error = error
            raise
        finally:
            try:
                await input_source.aclose()
                telemetry["source_closed"] = True
            except BaseException as error:
                telemetry["source_closed"] = False
                telemetry.setdefault("cleanup_error_types", []).append(type(error).__name__)
                if primary_error is None:
                    raise

    source = observe_source()
    audio: AsyncIterator[AudioChunk] | None = None
    status = "completed"
    error_type = None
    primary: BaseException | None = None
    cleanup_errors: list[str] = []
    collector: AsyncIterator[AudioChunk] | None = None
    playback_end: float | None = None

    async def collect():
        nonlocal metadata, chunks
        assert audio is not None
        async for chunk in audio:
            current = (chunk.sample_rate_hz, chunk.channel_count, chunk.sample_width_bytes)
            if current != (24000, 1, 2) or (metadata is not None and metadata != current):
                raise ValueError("Non-comparable PCM format")
            metadata = current
            if len(payload) + len(chunk.pcm_data) > MAX_RECORDING_BYTES:
                raise ValueError("Benchmark recording limit exceeded")
            payload.extend(chunk.pcm_data)
            chunks += 1
            if chunk.segment:
                meta = chunk.segment
                item = segments.setdefault(meta.segment_id, {
                    "segment_id": meta.segment_id, "text_start": meta.text_start,
                    "text_end": meta.text_end, "sample_frames": 0,
                    "tts_start_seconds": meta.tts_started_at - production_origin,
                    "first_pcm_seconds": meta.first_pcm_at - production_origin,
                    "segment_to_first_pcm_seconds": meta.first_pcm_at - meta.tts_started_at,
                    "contiguous_sample_offsets": True,
                })
                if meta.sample_offset != item["sample_frames"]:
                    item["contiguous_sample_offsets"] = False
                item["sample_frames"] += len(chunk.pcm_data) // 2
            yield chunk
            if sample["cancel_after_first_pcm"]:
                raise asyncio.CancelledError

    try:
        if mode == "complete":
            parts = [part async for part in source]
            audio = streamer.stream_response("".join(parts))
        elif mode == "incremental":
            audio = streamer.stream_text(source, segmenter=StreamingTextSegmenter(
                160, 512, protected_phrases=tuple(processor.pronunciations),
            ))
        else:
            raise ValueError("Mode must be complete or incremental")
        collector = collect()
        await playback.play(collector)
        playback_end = perf_counter() - origin
    except asyncio.CancelledError as error:
        primary = error
        status = "cancelled"
        error_type = type(error).__name__
        if not sample["cancel_after_first_pcm"]:
            raise
    except Exception as error:
        primary = error
        status, error_type = "failed", type(error).__name__
    finally:
        cleanup_started = perf_counter()
        for resource in (collector, audio, source):
            if resource is not None:
                try:
                    await resource.aclose()
                except BaseException as error:
                    cleanup_errors.append(type(error).__name__)
        try:
            await streamer.shutdown()
            await playback.close()
        except BaseException as error:
            cleanup_errors.append(type(error).__name__)
        await asyncio.sleep(0)  # Flush deferred segment callback logs.
        log.removeHandler(capture)
        log.setLevel(previous_level)
        log.propagate = previous_propagate
        cleanup_seconds = perf_counter() - cleanup_started
    cleanup_errors.extend(telemetry.get("cleanup_error_types", []))
    if cleanup_errors and primary is None:
        status, error_type = "failed", cleanup_errors[0]
    elapsed = perf_counter() - origin
    audio_info = audio_summary(bytes(payload), metadata)
    duration = audio_info["duration_seconds"]
    synthesis = sum(
        call["end_seconds"] - call["start_seconds"] for call in measured.calls
    ) if measured.calls else 0.0
    events = capture.events
    for event in events:
        segment_id = event.get("segment_id")
        if segment_id in segments:
            if event["stage"] == "segment_enqueue":
                segments[segment_id]["playback_enqueue_seconds"] = event["seconds"]
            elif event["stage"] == "segment_playback_start":
                segments[segment_id]["playback_callback_start_seconds"] = event["seconds"]
            elif event["stage"] == "segment_end":
                segments[segment_id]["tts_end_seconds"] = event["seconds"]
    nonblank_source = sum(not char.isspace() for char in received_text)
    covered_characters = sum(
        sum(not char.isspace() for char in received_text[item["text_start"]:item["text_end"]])
        for item in segments.values()
    )
    first_segment = next((e["seconds"] for e in events if e["stage"] == "text_first_segment"), None)
    gaps = [
        measured.calls[index]["first_pcm_seconds"] - measured.calls[index - 1]["end_seconds"]
        for index in range(1, len(measured.calls))
        if measured.calls[index]["first_pcm_seconds"] is not None
    ]
    name = f"{provider_id}-{sample['id']}-{mode}-{repetition}"
    wav_path = None
    if payload:
        (output / "audio").mkdir(exist_ok=True)
        wav_path = f"audio/{name}.wav"
        with wave.open(str(output / wav_path), "wb") as file:
            file.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            file.writeframes(bytes(payload))
    result = {
        "provider": provider_id, "sample_id": sample["id"], "mode": mode,
        "repetition": repetition, "model": model, "locale": sample["locale"],
        "expected_normalized_text": sample["expected_normalized_text"],
        "pronunciation_targets": sample["pronunciation_targets"],
        "scoring_notes": sample["scoring_notes"],
        "status": status, "error_type": error_type, "wav_path": wav_path,
        "clock": "time.perf_counter (monotonic); zero before text consumption/provider setup",
        "clock_resolution_seconds": time.get_clock_info("perf_counter").resolution,
        "production_alignment_clock_resolution_seconds": time.get_clock_info("monotonic").resolution,
        "production_alignment_clock": "time.monotonic; separate origin sampled at request entry; coarse on Windows",
        "text_source": source_kind,
        "source_text_matches_corpus": received_text == sample["text"],
        "comparison_eligible": (
            received_text == sample["text"] and not sample["cancel_after_first_pcm"]
            and bool(sample["text"].strip()) and status == "completed"
        ),
        "ttfa_seconds": measured.first_pcm,
        "ttfa_definition": "first provider PCM delivered to caller, not raw HTTP byte or Azure internal callback",
        "request_first_network_audio_byte_seconds": None,
        "request_first_pcm_event_seconds": next((
            event["seconds"] for event in events if event["stage"] == "synthesis_first_audio"
        ), None),
        "first_playable_pcm_seconds": playback.first_playable,
        "device_start_seconds": playback.device_start,
        "first_callback_seconds": playback.first_callback,
        "device_reported_latency_seconds": playback.device_latency,
        "approximate_audible_onset_seconds": (
            playback.first_callback + playback.device_latency + audio_info["signal_onset_offset_seconds"]
            if playback.first_callback is not None and playback.device_latency is not None
            and audio_info.get("signal_onset_offset_seconds") is not None else None
        ),
        "acoustic_onset_measured": False,
        "audible_estimate_limitation": "callback + reported latency + -40dBFS signal offset; excludes unknown hardware delay and later underruns; not microphone measured",
        "first_text_delta_seconds": telemetry["first_delta_seconds"],
        "first_llm_delta_seconds": telemetry.get("first_llm_delta_seconds"),
        "client_llm_complete_seconds": telemetry.get("client_llm_complete_seconds"),
        "text_complete_seconds": telemetry.get("text_complete_seconds"),
        "first_speakable_segment_seconds": first_segment,
        "synthesis_seconds": synthesis,
        "synthesis_definition": "sum provider-stream envelopes incl queue backpressure; not isolated server compute",
        "playback_completed_seconds": playback_end,
        "end_to_end_seconds": elapsed, "rtf": synthesis / duration if duration else None,
        "cleanup_seconds": cleanup_seconds,
        "cleanup_error_types": cleanup_errors, "source_closed": telemetry["source_closed"],
        "llm_client_closed": telemetry.get("llm_client_closed"),
        "device_closed": playback.closed, "device_aborted": playback.aborted,
        "audio": audio_info, "chunks_delivered": chunks,
        "provider_chunks": measured.chunk_count,
        "adjacent_identical_chunk_candidates": measured.adjacent_equal_chunks,
        "missing_or_duplicate_transport_chunks": None,
        "transport_integrity_limitation": "No provider sequence/checksum; silent valid-frame truncation/duplication cannot be proven from PCM",
        "underrun_callbacks": playback.underrun_callbacks,
        "underrun_frames": playback.underrun_frames,
        "device_status_callbacks": playback.device_status_callbacks,
        "perceived_glitches": None,
        "enqueued_bytes": playback.enqueued_bytes, "consumed_bytes": playback.consumed_bytes,
        "segments": list(segments.values()), "events": events,
        "alignment_frame_coverage": (
            sum(s["sample_frames"] for s in segments.values()) / audio_info["sample_frames"]
            if segments and audio_info.get("sample_frames") else None
        ),
        "alignment_timing_resolution_seconds": playback.callback_frames / 24000 if playback.callback_frames else None,
        "alignment_accuracy_measured_against_acoustic_ground_truth": False,
        "alignment_source_nonblank_coverage": (
            covered_characters / nonblank_source if segments and nonblank_source else None
        ),
        "inter_segment_delivery_wait_seconds": gaps,
        "gap_limitation": "wait from previous provider EOS to next first PCM, not acoustic silence",
        "calls": measured.calls,
        "submitted_characters": sum(call["submitted_characters"] for call in measured.calls),
        "application_retries": 0, "sdk_retries": "not instrumented; SDK default policy may retry",
        "recording": "provider PCM before device; no loudness processing during objective measurement",
        "loudness_normalization_applied": False,
        "evidence_kind": "live" if live else "offline_fake",
    }
    result["cost"] = cost_estimate(result, pricing)
    return result


def load_settings() -> dict:
    # Never serialize this dictionary: it contains unrelated credentials.
    return dict(dotenv_values(ROOT / ".env", interpolate=False))


def live_providers(values: dict, provider_id: str = "both") -> dict[str, TTSProvider]:
    if values.get("VOICEFORGE_RUN_TTS_BENCHMARK_LIVE") != "1":
        raise ValueError("Live benchmark requires root .env VOICEFORGE_RUN_TTS_BENCHMARK_LIVE=1")
    # Validate selected providers before making the first request.
    azure = AzureSpeechTTSProvider(replace(
        AzureSpeechTTSConfig.from_env(),
        output_format="Raw24Khz16BitMonoPcm", use_ssml=False,
    ))
    if provider_id == "azure":
        return {"azure": azure}
    from voiceforge.tts.openai_speech_adapter import OpenAISpeechTTSProvider
    openai = OpenAISpeechTTSProvider()
    return {"azure": azure, "openai": openai}


async def benchmark(
    *, live: bool, output: Path | None = None, provider_id: str = "both",
    mode_selection: str = "both", sample_selection: str | None = None,
) -> Path:
    values = load_settings()
    corpus, samples, processor = load_corpus()
    selection = sample_selection or values.get("VOICEFORGE_TTS_BENCHMARK_SAMPLES")
    if selection:
        selected = {name.strip() for name in selection.split(",")}
        if not selected <= {sample["id"] for sample in samples}:
            raise ValueError("Unknown benchmark sample selection")
        samples = [sample for sample in samples if sample["id"] in selected]
    repetitions = int(values.get("VOICEFORGE_TTS_BENCHMARK_REPETITIONS") or "1")
    seed = int(values.get("VOICEFORGE_TTS_BENCHMARK_SEED") or "41")
    if repetitions < 1 or repetitions > 100:
        raise ValueError("Benchmark repetitions must be between 1 and 100")
    if provider_id not in {"both", "azure"} or mode_selection not in {"both", "complete", "incremental"}:
        raise ValueError("Invalid benchmark provider or mode selection")
    if live:
        providers = live_providers(values, provider_id)
    else:
        providers = {"azure": FakeProvider(), "openai": FakeProvider()}
    if provider_id == "azure":
        providers = {"azure": providers["azure"]}
    device = values.get("VOICEFORGE_TTS_BENCHMARK_PLAYBACK") or "0"
    llm_mode = values.get("VOICEFORGE_TTS_BENCHMARK_LLM") or "0"
    if llm_mode not in {"0", "1"}:
        raise ValueError("Benchmark LLM setting must be 0 or 1")
    if llm_mode == "1" and not live:
        raise ValueError("LLM calls require --live and the live benchmark gate")
    if device not in {"0", "1"}:
        raise ValueError("Benchmark playback must be 0 or 1")
    if live and device != "1":
        raise ValueError("Live device benchmark requires root .env VOICEFORGE_TTS_BENCHMARK_PLAYBACK=1")
    directory = output or ROOT / "evaluations" / "tts" / "runs" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ("-live" if live else "-offline")
    )
    directory.mkdir(parents=True, exist_ok=False)
    pricing_path = ROOT / (values.get("VOICEFORGE_TTS_BENCHMARK_PRICING_FILE") or str(PRICING))
    pricing = json.loads(pricing_path.read_text(encoding="utf-8"))
    runs = []
    modes = ("complete", "incremental") if mode_selection == "both" else (mode_selection,)
    order = [(sample, mode, rep) for sample in samples for mode in modes
             for rep in range(repetitions)]
    random.Random(seed).shuffle(order)
    for index, (sample, mode, rep) in enumerate(order):
        names = ["azure", "openai"] if index % 2 == 0 else ["openai", "azure"]
        names = [name for name in names if name in providers]
        for name in names:
            provider = providers[name]
            config = getattr(provider, "config", None)
            model = (
                config.voice if name == "azure" else config.model
            ) if config else "offline-fake"
            source_factory = None
            if llm_mode == "1" and sample["text"].strip():
                from .llm_source import live_script

                def source_factory(telemetry, origin):
                    return live_script(sample["text"], values, telemetry, origin)

            runs.append(await run_case(
                sample, name, provider, processor, mode=mode, repetition=rep,
                output=directory, pricing=pricing, live=live,
                device_factory=sd.RawOutputStream if live else FakeDevice, model=model,
                source_factory=source_factory,
                source_kind="live_llm" if source_factory else "fixed_script_replay_not_llm",
            ))
            document = {
                "schema_version": 1, "evidence_kind": "live" if live else "offline_fake",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "python": sys.version.split()[0],
                "platform": sys.platform,
                "lockfile_sha256": hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
                "corpus_version": corpus["corpus_version"], "corpus_sha256": corpus["sha256"],
                "pronunciation_sha256": corpus["pronunciation_sha256"],
                "seed": seed, "repetitions": repetitions,
                "selected_samples": [sample["id"] for sample in samples],
                "provider_selection": provider_id, "mode_selection": mode_selection,
                "packages": {name: version(name) for name in (
                    "openai", "azure-cognitiveservices-speech", "sounddevice", "numpy",
                )},
                "comparison": "same fixed text; complete text vs pull-segmented text; PCM streamed in both; LLM mismatches ineligible",
                "normalization": corpus["normalization"], "ssml": False,
                "provider_settings": {
                    name: {
                        "voice": getattr(getattr(provider, "config", None), "voice", "fake-tone"),
                        "model": getattr(getattr(provider, "config", None), "model", "azure-neural" if live else "fake"),
                        "output_format": "24000Hz-mono-int16",
                    }
                    for name, provider in providers.items()
                },
                "loudness": "unaltered objective PCM; blinded copies RMS matched separately",
                "pricing": pricing, "runs": runs, "summary": summarize(runs),
            }
            write_report(directory, document)
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Paid calls AND speakers; requires root .env consent")
    parser.add_argument("--provider", choices=("both", "azure"), default="both")
    parser.add_argument("--mode", choices=("both", "complete", "incremental"), default="both")
    parser.add_argument("--samples", help="Comma-separated existing synthetic corpus IDs")
    args = parser.parse_args()
    try:
        directory = asyncio.run(benchmark(
            live=args.live, provider_id=args.provider,
            mode_selection=args.mode, sample_selection=args.samples,
        ))
    except (ValueError, KeyError) as error:
        # Config errors here are generated locally; do not dump provider objects.
        print(f"Benchmark blocked: {type(error).__name__}; check documented configuration.", file=sys.stderr)
        raise SystemExit(2) from None
    print(f"Results: {directory}")
    document = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    failures = [
        run for run in document["runs"] if run["status"] == "failed"
        or (run["sample_id"] == "cancel" and run["status"] != "cancelled")
    ]
    if failures:
        print(f"Benchmark recorded {len(failures)} failed/unexpected outcomes.", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
