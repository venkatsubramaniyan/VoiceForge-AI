from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import struct
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from voiceforge.realtime.app import _cancel_task_and_wait
from voiceforge.realtime.voice_activity import RmsVoiceActivityGate


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path(__file__).with_name("results.json")


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percentile * len(ordered)) - 1)]


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "median_ms": round(statistics.median(values), 3),
        "p95_ms": round(_percentile(values, 0.95), 3),
    }


def _pcm_frame() -> bytes:
    return struct.pack("<320h", *([5000] * 320))


def _measure_detection(runs: int, threshold: float, minimum_frames: int) -> list[float]:
    durations_ms = []
    frame = _pcm_frame()
    for _ in range(runs):
        gate = RmsVoiceActivityGate(
            threshold=threshold,
            minimum_speech_frames=minimum_frames,
        )
        started = time.perf_counter_ns()
        detected = False
        for _frame_index in range(minimum_frames):
            detected = gate.process(frame).speech_started or detected
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
        if not detected:
            raise RuntimeError("The configured synthetic speech was not detected")
        durations_ms.append(elapsed_ms)
    return durations_ms


async def _measure_cancellation(runs: int) -> list[float]:
    durations_ms = []
    for _ in range(runs):
        async def pending_operation() -> None:
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)

        task = asyncio.create_task(pending_operation())
        await asyncio.sleep(0)
        started = time.perf_counter_ns()
        await _cancel_task_and_wait(task)
        durations_ms.append((time.perf_counter_ns() - started) / 1_000_000)
    return durations_ms


async def run_benchmark(
    *,
    runs: int = 100,
    rms_threshold: float = 0.035,
    minimum_speech_ms: int = 300,
    frame_ms: int = 20,
) -> dict[str, Any]:
    if runs < 20:
        raise ValueError("Use at least 20 runs to report a p95 distribution")
    if minimum_speech_ms < 1 or frame_ms < 1:
        raise ValueError("Speech and frame durations must be positive")

    required_frames = math.ceil(minimum_speech_ms / frame_ms)
    detection_processing = _measure_detection(runs, rms_threshold, required_frames)
    cancellation_cleanup = await _measure_cancellation(runs)
    detection_summary = _summary(detection_processing)
    cancel_summary = _summary(cancellation_cleanup)
    expected_detection_ms = required_frames * frame_ms
    estimated_backend_ms = (
        expected_detection_ms
        + detection_summary["p95_ms"]
        + cancel_summary["p95_ms"]
    )

    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "offline_synthetic_component_benchmark",
        "runs": runs,
        "configuration": {
            "rms_threshold": rms_threshold,
            "minimum_speech_ms": minimum_speech_ms,
            "input_frame_ms": frame_ms,
            "minimum_speech_frames": required_frames,
            "synthetic_pcm": "16 kHz mono signed int16, constant amplitude 5000",
        },
        "results": {
            "detection_processing_wall_time": detection_summary,
            "minimum_media_onset_to_detection_ms": expected_detection_ms,
            "task_cancellation_and_cleanup": cancel_summary,
            "estimated_backend_onset_to_cancel_p95_ms": round(estimated_backend_ms, 3),
            "target_ms": 400,
            "target_met_in_component_model": estimated_backend_ms <= 400,
        },
        "limitations": [
            "The 300 ms media onset estimate assumes frames arrive every 20 ms.",
            "Processing and cancellation timings are backend component measurements, not end-to-end microphone-to-speaker latency.",
            "No browser, acoustic echo cancellation, WebSocket network, Azure STT, LLM, TTS, or human listening is included.",
            "Synthetic constant-amplitude PCM does not establish real-world speech accuracy or false-trigger rates.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure local synthetic VAD and task-cancellation components; no cloud calls."
    )
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = asyncio.run(run_benchmark(runs=args.runs))
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved component benchmark: {output}")


if __name__ == "__main__":
    main()
