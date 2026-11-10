import hashlib
import json
import math
import statistics
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np


def distribution(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "median": None, "p50": None, "p95": None}
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Distribution inputs must be finite")
    return {
        "count": len(values),
        "median": statistics.median(values),
        "p50": statistics.median(values),
        "p95": float(np.percentile(values, 95)) if len(values) >= 20 else None,
        "limitation": "P95 withheld below 20 runs; repetitions are not independent population samples",
    }


def audio_summary(payload: bytes, metadata: tuple[int, int, int] | None) -> dict:
    if metadata is None:
        return {"bytes": 0, "duration_seconds": 0.0, "pcm_integrity": "no_audio"}
    rate, channels, width = metadata
    if (rate, channels, width) != (24000, 1, 2) or len(payload) % 2:
        raise ValueError("Benchmark requires frame-aligned 24 kHz mono signed int16 PCM")
    signal = np.frombuffer(payload, dtype="<i2").astype(np.float64) / 32768
    peak = float(np.max(np.abs(signal))) if len(signal) else 0
    rms = float(np.sqrt(np.mean(signal ** 2))) if len(signal) else 0
    onset = np.flatnonzero(np.abs(signal) >= 0.01)
    return {
        "bytes": len(payload), "sample_rate_hz": rate, "channels": channels,
        "sample_width_bytes": width, "sample_frames": len(signal),
        "duration_seconds": len(signal) / rate,
        "pcm_integrity": "frame_aligned",
        "sha256": hashlib.sha256(payload).hexdigest(),
        "peak_dbfs": 20 * math.log10(peak) if peak else None,
        "rms_dbfs": 20 * math.log10(rms) if rms else None,
        "clipped_samples": int(np.count_nonzero(np.abs(signal) >= 32767 / 32768)),
        "signal_onset_offset_seconds": int(onset[0]) / rate if len(onset) else None,
        "onset_definition": "first absolute int16 sample >= -40 dBFS; not a speech detector",
    }


def cost_estimate(record: dict, pricing: dict) -> dict:
    assumption = pricing.get("rates", {}).get(record["provider"], {})
    rate = assumption.get("price_per_unit")
    stamp = pricing.get("assumptions_as_of")
    if stamp:
        date.fromisoformat(stamp)
    if rate is None:
        return {"status": "BLOCKED", "estimated_request_cost": None,
                "reason": "Applicable dated pricing assumption not supplied"}
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate < 0:
        raise ValueError("Pricing rate must be finite and nonnegative")
    if not stamp or not assumption.get("source") or not assumption.get("model"):
        raise ValueError("Pricing requires dated source and applicable model/tier")
    if assumption["model"] != record.get("model"):
        return {"status": "BLOCKED", "estimated_request_cost": None,
                "reason": "Pricing model does not match configured provider model/tier"}
    duration = record["audio"]["duration_seconds"]
    unit = assumption.get("unit")
    if unit == "million_characters":
        quantity = record["submitted_characters"] / 1_000_000
    elif unit == "audio_minute_estimate":
        quantity = duration / 60
    else:
        raise ValueError("Supported pricing units: million_characters, audio_minute_estimate")
    estimate = quantity * rate
    return {
        "status": "estimate_not_invoice", "currency": pricing["currency"],
        "assumptions_as_of": stamp, "source": assumption["source"],
        "model": assumption["model"], "unit": unit, "price_per_unit": rate,
        "estimated_request_cost": estimate,
        "estimated_cost_per_audio_minute": estimate * 60 / duration if duration else None,
        "usage_basis": "normalized submitted characters or returned PCM duration",
        "limitation": "No token billing, free grants, SSML billing rules, retries, tax or invoice reconciliation; failed/cancelled calls may incur unobserved charges",
    }


def summarize(runs: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for run in runs:
        groups[(run["provider"], run["sample_id"], run["mode"])].append(run)
    metrics = ("ttfa_seconds", "first_playable_pcm_seconds", "device_start_seconds",
               "synthesis_seconds", "playback_completed_seconds", "rtf")
    return [
        {
            "provider": key[0], "sample_id": key[1], "mode": key[2],
            "attempts": len(records),
            "outcomes": {status: sum(item["status"] == status for item in records)
                         for status in sorted({item["status"] for item in records})},
            "metrics": {
                name: distribution([item[name] for item in records
                                    if item["status"] == "completed" and item.get(name) is not None])
                for name in metrics
            },
        }
        for key, records in sorted(groups.items())
    ]


def write_report(directory: Path, document: dict) -> None:
    temporary = directory / "results.pending.json"
    temporary.write_text(
        json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8",
    )
    temporary.replace(directory / "results.json")
    rows = [
        "# Reproducible TTS benchmark", "",
        f"Evidence: **{document['evidence_kind']}**. Status: **BLOCKED** pending live paired evidence and human listening.",
        "Times are local monotonic deltas, not microphone measurements. Fake metrics do not measure provider quality or latency.",
        "", "| Provider | Sample | Mode | Completed/attempts | Median TTFA (s) | Median RTF |",
        "|---|---|---|---:|---:|---:|",
    ]
    for group in document["summary"]:
        ttfa = group["metrics"]["ttfa_seconds"]["median"]
        rtf = group["metrics"]["rtf"]["median"]
        rows.append(
            f"| {group['provider']} | {group['sample_id']} | {group['mode']} | "
            f"{group['outcomes'].get('completed', 0)}/{group['attempts']} | "
            f"{ttfa:.6f}" if ttfa is not None else
            f"| {group['provider']} | {group['sample_id']} | {group['mode']} | "
            f"{group['outcomes'].get('completed', 0)}/{group['attempts']} | unavailable"
        )
        rows[-1] += f" | {rtf:.6f} |" if rtf is not None else " | unavailable |"
    rows.extend([
        "", "P50 equals median. P95 withheld unless >=20 completed repeated runs for the same provider/sample/mode.",
        "No MOS scores exist in this report. Use the separate blinded listening workflow.",
        "Cost rates may be null/BLOCKED. Estimated costs are not measured charges.",
        "Chunk equality is not proof of duplication: silence and repeated waveforms are legitimate.",
        "No transport sequence numbers/checksums exist: upstream lost/duplicated whole PCM chunks remain unobservable.",
        "See results.json for exact timestamps, segment records, failures, cleanup and format checks.",
    ])
    (directory / "report.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
