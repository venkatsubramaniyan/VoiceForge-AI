import asyncio
import json
import logging
import math
import wave

import numpy as np
import pytest

from evaluations.tts import benchmark as module
from evaluations.tts.corpus import DEFAULT_CORPUS, load_corpus
from evaluations.tts.metrics import audio_summary, cost_estimate, distribution, summarize, write_report
from voiceforge.tts.contracts import AudioChunk, TTSSynthesisError


@pytest.fixture
def corpus():
    return load_corpus()


def test_fixed_corpus_version_hashes_and_normalization(corpus):
    data, samples, processor = corpus
    assert data["corpus_version"] == "module11-tts-v1"
    assert len(data["sha256"]) == len(data["pronunciation_sha256"]) == 64
    assert len(samples) >= 12
    for sample in samples:
        assert processor.normalize(sample["text"]) == sample["expected_normalized_text"]
        assert sample["locale"] and sample["scoring_notes"]
    assert {"empty", "cancel", "identifiers", "code-switch", "long-answer"} <= {
        sample["id"] for sample in samples
    }


def test_changed_expectation_fails_corpus_validation(tmp_path):
    data = json.loads(DEFAULT_CORPUS.read_text(encoding="utf-8"))
    data["samples"][0]["expected_normalized_text"] = "wrong"
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="expectation mismatch"):
        load_corpus(path)


def test_distributions_withhold_small_p95():
    assert distribution([])["count"] == 0
    assert distribution([1, 2, 3])["p50"] == 2
    assert distribution([1, 2, 3])["p95"] is None
    assert distribution(list(range(20)))["p95"] == pytest.approx(18.05)
    with pytest.raises(ValueError):
        distribution([math.nan])


def test_pcm_sample_counts_onset_levels_clipping_and_frame_validation():
    payload = np.array([0, 0, 1000, -32768, 32767], dtype="<i2").tobytes()
    result = audio_summary(payload, (24000, 1, 2))
    assert result["sample_frames"] == 5 and result["bytes"] == 10
    assert result["duration_seconds"] == 5 / 24000
    assert result["signal_onset_offset_seconds"] == 2 / 24000
    assert result["clipped_samples"] == 2
    with pytest.raises(ValueError, match="frame-aligned"):
        audio_summary(b"\x01", (24000, 1, 2))
    with pytest.raises(ValueError):
        audio_summary(payload, (16000, 1, 2))


def test_dated_cost_estimates_and_missing_rate_blocker():
    record = {
        "provider": "azure", "model": "neural", "submitted_characters": 1000,
        "audio": {"duration_seconds": 30},
    }
    assert cost_estimate(record, {})["status"] == "BLOCKED"
    pricing = {
        "assumptions_as_of": "2026-11-10", "currency": "USD",
        "rates": {"azure": {"model": "neural", "unit": "million_characters",
                            "price_per_unit": 10, "source": "synthetic-test-assumption"}},
    }
    estimate = cost_estimate(record, pricing)
    assert estimate["estimated_request_cost"] == pytest.approx(0.01)
    assert estimate["estimated_cost_per_audio_minute"] == pytest.approx(0.02)
    pricing["rates"]["azure"]["unit"] = "audio_minute_estimate"
    assert cost_estimate(record, pricing)["estimated_request_cost"] == 5
    pricing["rates"]["azure"]["model"] = "other"
    assert cost_estimate(record, pricing)["status"] == "BLOCKED"
    pricing["rates"]["azure"]["price_per_unit"] = -1
    with pytest.raises(ValueError):
        cost_estimate(record, pricing)


@pytest.mark.parametrize("mode", ["complete", "incremental"])
async def test_real_pipeline_reused_with_fake_provider_and_device(corpus, tmp_path, mode):
    _, samples, processor = corpus
    sample = samples[0]
    before = asyncio.all_tasks()
    result = await module.run_case(
        sample, "azure", module.FakeProvider(), processor, mode=mode,
        repetition=0, output=tmp_path, pricing={},
    )
    await asyncio.sleep(0)
    assert result["status"] == "completed"
    assert result["evidence_kind"] == "offline_fake"
    assert result["device_closed"] and not result["device_aborted"]
    assert result["source_closed"] and result["cleanup_error_types"] == []
    assert result["ttfa_seconds"] <= result["first_playable_pcm_seconds"]
    assert result["first_callback_seconds"] is not None
    assert result["device_start_seconds"] is not None
    assert result["client_llm_complete_seconds"] is None
    assert result["audio"]["bytes"] == result["enqueued_bytes"] == result["consumed_bytes"]
    assert result["cost"]["status"] == "BLOCKED"
    assert result["acoustic_onset_measured"] is False
    assert result["comparison_eligible"]
    if mode == "incremental":
        assert result["alignment_frame_coverage"] == 1
        assert all(item["contiguous_sample_offsets"] for item in result["segments"])
        assert result["first_speakable_segment_seconds"] is not None
    else:
        assert result["alignment_frame_coverage"] is None
    with wave.open(str(tmp_path / result["wav_path"]), "rb") as wav:
        assert wav.getframerate() == 24000 and wav.getsampwidth() == 2
    assert not (asyncio.all_tasks() - before)


async def test_first_audio_before_event_blocked_text_completion(corpus, tmp_path):
    _, samples, processor = corpus
    release = asyncio.Event()
    audio_started = asyncio.Event()

    class Device(module.FakeDevice):
        def _pump(self):
            super()._pump()
            audio_started.set()

    def factory(telemetry, origin):
        async def source():
            try:
                yield "First. "
                await release.wait()
                yield "Second."
            finally:
                telemetry["source_closed"] = True
        return source()

    task = asyncio.create_task(module.run_case(
        samples[0], "azure", module.FakeProvider(), processor, mode="incremental",
        repetition=0, output=tmp_path, pricing={}, device_factory=Device,
        source_factory=factory, source_kind="fake_event_gated_text",
    ))
    try:
        await asyncio.wait_for(audio_started.wait(), 1)
        assert not task.done() and not release.is_set()
        release.set()
        result = await asyncio.wait_for(task, 2)
        assert result["first_callback_seconds"] < result["text_complete_seconds"]
        assert not result["comparison_eligible"]  # Injected text is not the fixed corpus.
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("mode", ["complete", "incremental"])
async def test_empty_no_provider_or_device_and_cancel_cleanup(corpus, tmp_path, mode):
    _, samples, processor = corpus
    empty = next(item for item in samples if item["id"] == "empty")

    class NoProvider:
        def stream(self, _text):
            pytest.fail("Empty text must not open provider")

    def no_device(**_kwargs):
        pytest.fail("Empty text must not open device")

    result = await module.run_case(
        empty, "azure", NoProvider(), processor, mode=mode, repetition=0,
        output=tmp_path, pricing={}, device_factory=no_device,
    )
    assert result["status"] == "completed" and result["wav_path"] is None
    assert result["provider_chunks"] == 0
    cancel = next(item for item in samples if item["id"] == "cancel")
    result = await module.run_case(
        cancel, "azure", module.FakeProvider(), processor, mode=mode,
        repetition=0, output=tmp_path, pricing={},
    )
    assert result["status"] == "cancelled"
    assert result["device_aborted"] and result["device_closed"] and result["source_closed"]
    assert not result["comparison_eligible"]


async def test_provider_failure_partial_audio_and_cleanup_are_recorded_without_secrets(corpus, tmp_path):
    _, samples, processor = corpus

    class Broken:
        async def stream(self, _text):
            yield AudioChunk(pcm_data=b"\x01\x00", sample_rate_hz=24000, channel_count=1)
            raise TTSSynthesisError("DO-NOT-LOG-PRIVATE-REQUEST")

    result = await module.run_case(
        samples[0], "openai", Broken(), processor, mode="incremental",
        repetition=0, output=tmp_path, pricing={},
    )
    assert result["status"] == "failed" and result["error_type"] == "TTSSynthesisError"
    assert "DO-NOT-LOG" not in json.dumps(result)
    assert result["device_closed"] and result["source_closed"]


async def test_synchronous_provider_failure_and_timeout_category(corpus, tmp_path):
    _, samples, processor = corpus

    class Broken:
        def stream(self, _text):
            raise TTSSynthesisError("provider deadline exceeded")

    result = await module.run_case(
        samples[0], "azure", Broken(), processor, mode="complete",
        repetition=0, output=tmp_path, pricing={},
    )
    assert result["status"] == "failed"
    assert result["calls"][0]["failure_category"] == "timeout"
    assert result["calls"][0]["end_seconds"] is not None
    assert result["wav_path"] is None


async def test_optional_live_llm_source_uses_injected_sdk_events_and_closes(monkeypatch):
    from evaluations.tts import llm_source
    from test_llm_text_source import FakeClient, FakeOpenAIStream, completed, event
    stream = FakeOpenAIStream([
        event("response.output_text.delta", delta="Synthetic script."), completed(),
    ])
    client = FakeClient(stream)
    monkeypatch.setattr(llm_source, "AsyncOpenAI", lambda **_kwargs: client)
    telemetry = {}
    values = {"AZURE_OPENAI_API_KEY": "fake", "AZURE_OPENAI_ENDPOINT": "fake",
              "AZURE_OPENAI_DEPLOYMENT": "fake"}
    from time import perf_counter
    source = llm_source.live_script("Synthetic script.", values, telemetry, perf_counter())
    assert "".join([part async for part in source]) == "Synthetic script."
    assert telemetry["first_llm_delta_seconds"] <= telemetry["client_llm_complete_seconds"]
    assert stream.closed and client.closed


async def test_source_error_not_replaced_by_cleanup_error(corpus, tmp_path):
    _, samples, processor = corpus

    class Source:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise ValueError("primary")

        async def aclose(self):
            raise OSError("secondary")

    result = await module.run_case(
        samples[0], "azure", module.FakeProvider(), processor, mode="incremental",
        repetition=0, output=tmp_path, pricing={},
        source_factory=lambda _telemetry, _origin: Source(),
    )
    assert result["error_type"] == "ValueError"
    assert "OSError" in result["cleanup_error_types"]
    assert not result["source_closed"]


async def test_event_capture_drops_messages_and_private_text():
    capture = module.EventCapture(0)
    record = logging.LogRecord(
        "voiceforge.tts", logging.INFO, "", 1,
        "private transcript stage=segment_end segment_id=1 sample_count=10", (), None,
    )
    capture.emit(record)
    assert capture.events[0]["sample_count"] == 10
    assert "private" not in json.dumps(capture.events)


def test_live_gate_checked_before_constructing_providers(monkeypatch):
    monkeypatch.setattr(module, "AzureSpeechTTSProvider", lambda *_args: pytest.fail("No paid initialization"))
    with pytest.raises(ValueError, match="BENCHMARK_LIVE"):
        module.live_providers({})


async def test_minimum_azure_only_selection_and_no_openai_initialization(corpus, tmp_path, monkeypatch):
    data, samples, processor = corpus
    monkeypatch.setattr(module, "load_corpus", lambda: (data, samples, processor))
    monkeypatch.setattr(module, "load_settings", lambda: {})
    output = await module.benchmark(
        live=False, output=tmp_path / "minimum", provider_id="azure",
        mode_selection="incremental", sample_selection="conversation,amounts,names-acronyms",
    )
    document = json.loads((output / "results.json").read_text(encoding="utf-8"))
    assert len(document["runs"]) == 3
    assert {run["provider"] for run in document["runs"]} == {"azure"}
    assert {run["mode"] for run in document["runs"]} == {"incremental"}
    monkeypatch.setattr(module.AzureSpeechTTSConfig, "from_env", lambda: module.AzureSpeechTTSConfig(
        subscription_key="fake", region="fake",
    ))
    import voiceforge.tts.openai_speech_adapter as openai_module
    monkeypatch.setattr(openai_module, "OpenAISpeechTTSProvider", lambda: pytest.fail("Azure-only must not require OpenAI"))
    providers = module.live_providers({"VOICEFORGE_RUN_TTS_BENCHMARK_LIVE": "1"}, "azure")
    assert set(providers) == {"azure"}  # Construction only; no synthesis/cloud call.


async def test_entire_offline_benchmark_ignores_live_flags_without_action(corpus, tmp_path, monkeypatch):
    data, samples, processor = corpus
    monkeypatch.setattr(module, "load_corpus", lambda: (data, samples[:1], processor))
    monkeypatch.setattr(module, "load_settings", lambda: {
        "VOICEFORGE_RUN_TTS_BENCHMARK_LIVE": "1",
        "VOICEFORGE_TTS_BENCHMARK_PLAYBACK": "1",
    })
    monkeypatch.setattr(module, "live_providers", lambda _values: pytest.fail("Offline must never construct live provider"))
    path = await module.benchmark(live=False, output=tmp_path / "run")
    doc = json.loads((path / "results.json").read_text(encoding="utf-8"))
    assert doc["evidence_kind"] == "offline_fake" and len(doc["runs"]) == 4
    assert (path / "report.md").exists()
    assert {item["status"] for item in doc["runs"]} == {"completed"}


def test_summary_groups_equivalent_scripts_and_modes_not_unrelated_latencies(tmp_path):
    runs = [
        {"provider": "azure", "sample_id": "one", "mode": "complete",
         "status": "completed", "ttfa_seconds": 1.0, "rtf": 0.1},
        {"provider": "azure", "sample_id": "two", "mode": "complete",
         "status": "failed", "ttfa_seconds": 99.0},
    ]
    summary = summarize(runs)
    assert summary[0]["metrics"]["ttfa_seconds"]["count"] == 1
    assert summary[1]["metrics"]["ttfa_seconds"]["count"] == 0
    write_report(tmp_path, {"evidence_kind": "offline_fake", "summary": summary})
    assert "unavailable" in (tmp_path / "report.md").read_text(encoding="utf-8")
