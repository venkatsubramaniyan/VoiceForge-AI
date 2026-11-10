"""Local, blinded listening evaluation; no network, SDK, or playback by default.

The ``live`` evidence label is an assertion by the benchmark, not authentication.
Keep ``private`` away from listeners. Self-administration is not cryptographic
blinding: the administrator can inspect the mapping. Never collect personal IDs.

CLI: ``prepare RUN_DIR --seed 41 [--output BUNDLE_DIR]``,
``score BUNDLE_DIR --listener listener01 [--play]``, ``aggregate BUNDLE_DIR``.
The module is runnable with ``uv run python -m evaluations.tts.listening``.
``prepare --azure-only`` accepts single Azure clips instead of paired recordings;
this is single-provider scoring, not a blinded provider comparison.

Input is results.json schema_version=1, evidence_kind="live", runs=[...].
Successful paired records require provider, sample_id, mode, repetition, status,
wav_path, locale, expected_normalized_text and pronunciation_targets. scoring_notes
defaults to "". comparison_eligible and source_text_matches_corpus default to
True; False excludes a record. Incomplete/failed/empty/cancelled runs are omitted.

Output defaults to RUN_DIR/listening and must not already exist. manifest.json
contains schema_version, seed, trials[{trial_id,locale,clips:{A,B}}], format and
rubric notices; each clip has wav_path and sha256. private/mapping.json holds
the source identity, references, targets and gain/level statistics. listeners/
listenerNN.json registers conditions and deterministic assignments. scores/
listenerNN contains exclusive per-trial A/B transcription.json and rating.json
records plus completion.json. Every record carries schema_version, listener,
trial_id, clip and completed_at; transcription adds response, rating adds all six
integer ratings and six text annotations. Completion has listener/completed_at.
Aggregate returns a report and saves an immutable private/aggregate-UUID.json
snapshot; provider/locale groups contain means, medians, counts and pooled
edit-count WER/CER, not confidence intervals or a population MOS claim.

All free transcriptions are committed before any targets are displayed, including
across repeated scripts. Expected reference text and scoring notes are never
displayed by score. --play is synchronous local Windows WAV playback; without
it, open the printed WAV paths in a local player. No network or provider SDK is
used. Declared live provenance is trusted, not verified; WER/CER normalization
is English-oriented, and WAVs cannot measure device underrun zeros. Register
the intended listener cohort before revealing results: a past reveal cannot be
undone when another listener is subsequently registered.
"""

from __future__ import annotations

import argparse
from array import array
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
from typing import Any, Generator, Sequence
import unicodedata
import uuid
import wave


DIMENSIONS = (
    "naturalness", "intelligibility", "pronunciation", "prosody", "consistency",
    "glitches",
)
ANNOTATIONS = (
    "pronunciation_errors", "interruptions", "missing_syllables", "clipping",
    "pauses", "voice_consistency",
)
TARGET_DBFS = -23.0
CEILING_DBFS = -1.0
NOTICE = (
    "Keep private/ separate from listeners; self-administration is not "
    "cryptographically blind. Use synthetic listenerNN IDs only; do not enter "
    "names, contact details, or other personal identifiers."
)
NORMALIZATION_NOTE = (
    "WER/CER use Unicode NFKC, casefold, punctuation/symbol-to-space and whitespace "
    "collapse; CER includes spaces. No number expansion or language-specific "
    "tokenization. English-oriented normalization can misrepresent mixed-script "
    "speech, code-switching, abbreviations, and Indian-language word boundaries."
)
AUDIO_SCOPE_NOTE = (
    "These WAVs contain provider PCM before device playback. They do not capture "
    "device underrun zeros or the listener's sound-device behavior. Glitch, "
    "interruption, and clipping ratings describe artifacts audible in these "
    "recordings; actual device underruns must be assessed separately in objective "
    "benchmark JSON, not inferred from listening ratings."
)


def _read(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle, parse_constant=lambda value: _invalid(value))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path.name}")
    return value


def _invalid(value: str) -> Any:
    raise ValueError(f"Nonfinite JSON number: {value}")


def _exclusive_json(path: Path, value: dict[str, Any]) -> None:
    """Publish a complete file atomically, never replacing an existing record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f".{path.name}.{uuid.uuid4().hex}.pending")
    try:
        with staged.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(staged, path)
    finally:
        staged.unlink(missing_ok=True)


@contextmanager
def _lock(bundle: Path) -> Generator[None, None, None]:
    path = bundle / ".listening.lock"
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise ValueError("Bundle is in use; do not run concurrent score/reveal commands.") from exc
    try:
        os.close(descriptor)
        yield
    finally:
        path.unlink()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _timestamp(value: Any) -> None:
    if not isinstance(value, str):
        raise ValueError("Missing completion timestamp")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("Timestamp must include a timezone")


def _text(value: Any, field: str, *, empty: bool = False) -> str:
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise ValueError(f"Invalid {field}")
    return value


def normalize_text(text: str) -> str:
    """Conservative English-oriented normalization, not linguistic equivalence."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(
        " " if unicodedata.category(char)[0] in "PS" else char for char in text
    )
    return " ".join(text.split())


def _distance(reference: Sequence[Any], response: Sequence[Any]) -> int:
    previous = list(range(len(response) + 1))
    for row, left in enumerate(reference, 1):
        current = [row]
        for column, right in enumerate(response, 1):
            current.append(min(
                previous[column] + 1, current[-1] + 1,
                previous[column - 1] + (left != right),
            ))
        previous = current
    return previous[-1]


def transcription_errors(reference: str, response: str) -> dict[str, Any]:
    """Return edit counts and denominators; rates can exceed one for insertions."""
    reference, response = normalize_text(reference), normalize_text(response)
    words, heard = reference.split(), response.split()
    if not words:
        raise ValueError("Reference must contain normalized words")
    word_edits = _distance(words, heard)
    char_edits = _distance(reference, response)
    return {
        "word_edits": word_edits, "reference_words": len(words),
        "character_edits": char_edits, "reference_characters": len(reference),
        "wer": word_edits / len(words), "cer": char_edits / len(reference),
    }


def _inside(root: Path, relative: Any) -> Path:
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError("Audio path must be relative")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError("Audio path escapes its directory")
    return path


def _pcm(path: Path) -> array:
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth(),
                source.getcomptype()) != (24000, 1, 2, "NONE"):
            raise ValueError("Listening clips must be 24 kHz mono signed int16 PCM WAV")
        count = source.getnframes()
        raw = source.readframes(count)
        if not count or len(raw) != count * 2:
            raise ValueError("Empty or truncated WAV")
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def _levels(samples: array) -> tuple[float, float]:
    return (
        math.sqrt(sum(float(value) ** 2 for value in samples) / len(samples)) / 32768,
        max(abs(value) for value in samples) / 32768,
    )


def _db(value: float) -> float | None:
    return 20 * math.log10(value) if value else None


def _matched_wav(source: Path, destination: Path) -> dict[str, Any]:
    samples = _pcm(source)
    rms, peak = _levels(samples)
    target, ceiling = 10 ** (TARGET_DBFS / 20), 10 ** (CEILING_DBFS / 20)
    ceiling_integer = math.floor(32768 * ceiling)
    desired = target / rms if rms else 1.0
    gain = min(desired, ceiling_integer / (peak * 32768)) if peak else 1.0
    clipped = sum(value in (-32768, 32767) for value in samples)
    matched = array("h", (
        max(-ceiling_integer, min(ceiling_integer, round(value * gain)))
        for value in samples
    ))
    achieved_rms, achieved_peak = _levels(matched)
    limitations = []
    if not rms:
        limitations.append("zero_signal")
    if gain < desired:
        limitations.append("peak_limited")
    if clipped:
        limitations.append("source_clipping")
    if sys.byteorder != "little":
        matched.byteswap()
    with wave.open(str(destination), "wb") as output:
        output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        output.writeframes(matched.tobytes())
    return {
        "target_rms_dbfs": TARGET_DBFS, "ceiling_dbfs": CEILING_DBFS,
        "input_rms": rms, "input_peak": peak,
        "input_rms_dbfs": _db(rms), "input_peak_dbfs": _db(peak),
        "applied_gain": gain, "applied_gain_db": _db(gain),
        "achieved_rms": achieved_rms, "achieved_peak": achieved_peak,
        "achieved_rms_dbfs": _db(achieved_rms),
        "achieved_peak_dbfs": _db(achieved_peak),
        "source_clipped_samples": clipped, "output_clipped_samples": 0,
        "limitations": limitations,
    }


def _balanced(count: int, rng: random.Random) -> list[bool]:
    order = [False] * (count // 2) + [True] * (count // 2)
    if count % 2:
        order.append(bool(rng.getrandbits(1)))
    rng.shuffle(order)
    return order


def _pairs(run_dir: Path, *, azure_only: bool = False) -> list[tuple[dict[str, Any], ...]]:
    results = _read(run_dir / "results.json")
    if type(results.get("schema_version")) is not int or results["schema_version"] != 1:
        raise ValueError("Unsupported results schema_version")
    if results.get("evidence_kind") != "live":
        raise ValueError("Only live evidence is eligible; offline_fake cannot be scored")
    if not isinstance(results.get("runs"), list):
        raise ValueError("Missing runs")
    grouped: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {}
    for run in results["runs"]:
        if not isinstance(run, dict):
            raise ValueError("Invalid run")
        if run.get("evidence_kind", "live") != "live":
            raise ValueError("A run is marked as fake/non-live evidence")
        if run.get("status") != "completed":
            continue
        flags = ("comparison_eligible", "source_text_matches_corpus")
        if any(field in run and type(run[field]) is not bool for field in flags):
            raise ValueError("Comparison eligibility flags must be booleans")
        if any(run.get(field, True) is False for field in flags):
            continue
        provider = run.get("provider")
        if provider not in ("azure", "openai"):
            raise ValueError("Successful run has an unsupported provider")
        sample = _text(run.get("sample_id"), "sample_id")
        mode, repetition = run.get("mode"), run.get("repetition")
        if mode not in ("incremental", "complete") or type(repetition) is not int or repetition < 0:
            raise ValueError("Invalid mode/repetition")
        group = grouped.setdefault((sample, mode, repetition), {})
        if provider in group:
            raise ValueError("Duplicate successful provider/sample/mode/repetition")
        group[provider] = run
    pairs = []
    for key in sorted(grouped):
        group = grouped[key]
        if azure_only:
            if set(group) != {"azure"}:
                raise ValueError("Azure-only listening requires exclusively Azure recordings")
        elif set(group) != {"azure", "openai"}:
            continue
        recordings = (group["azure"],) if azure_only else (group["azure"], group["openai"])
        for run in recordings:
            _text(run.get("locale"), "locale")
            reference = _text(run.get("expected_normalized_text"), "expected_normalized_text")
            if not normalize_text(reference):
                raise ValueError("Empty normalized reference")
            targets = run.get("pronunciation_targets")
            if not isinstance(targets, list) or not all(isinstance(item, str) for item in targets):
                raise ValueError("pronunciation_targets must be a list of strings")
            _text(run.get("scoring_notes", ""), "scoring_notes", empty=True)
            _inside(run_dir, run.get("wav_path"))
        if azure_only:
            pairs.append(recordings)
            continue
        left, right = recordings
        # Require identical scripts, not merely similar WER-normalized sentences.
        if any(left.get(field) != right.get(field) for field in (
            "locale", "expected_normalized_text", "pronunciation_targets", "scoring_notes",
        )):
            raise ValueError("Paired recordings have mismatched expectations")
        pairs.append((left, right))
    if not pairs:
        raise ValueError("No complete successful Azure recordings" if azure_only
                         else "No complete successful Azure/OpenAI pairs")
    return pairs


def prepare(
    run_dir: Path, *, seed: int = 41, output: Path | None = None,
    azure_only: bool = False,
) -> Path:
    """Build ``run_dir/listening`` (or output); refuse to overwrite any bundle."""
    run_dir = Path(run_dir).resolve()
    pairs = _pairs(run_dir, azure_only=azure_only)
    # Validate all inputs before creating a publishable manifest.
    for pair in pairs:
        for run in pair:
            _pcm(_inside(run_dir, run["wav_path"]))
    bundle = Path(output) if output is not None else run_dir / "listening"
    bundle.mkdir(parents=True, exist_ok=False)
    (bundle / "audio").mkdir()
    (bundle / "private").mkdir()
    rng = random.Random(seed)
    rng.shuffle(pairs)
    order = _balanced(len(pairs), rng)
    trials, mapping = [], {}
    for index, (pair, swapped) in enumerate(zip(pairs, order), 1):
        trial_id = f"trial{index:04d}"
        clips, private_clips = {}, {}
        for label, run in zip(("A", "B"), reversed(pair) if swapped else pair):
            relative = f"audio/{trial_id}_{label}.wav"
            destination = bundle / relative
            levels = _matched_wav(_inside(run_dir, run["wav_path"]), destination)
            clips[label] = {
                "wav_path": relative,
                "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            }
            private_clips[label] = {
                "provider": run["provider"], "original_wav_path": run["wav_path"],
                "level_matching": levels,
            }
        source = pair[0]
        trials.append({"trial_id": trial_id, "locale": source["locale"], "clips": clips})
        mapping[trial_id] = {
            "sample_id": source["sample_id"], "mode": source["mode"],
            "repetition": source["repetition"],
            "expected_normalized_text": source["expected_normalized_text"],
            "pronunciation_targets": source["pronunciation_targets"],
            "scoring_notes": source.get("scoring_notes", ""),
            "clips": private_clips,
        }
    _exclusive_json(bundle / "private" / "mapping.json", {
        "schema_version": 1, "evidence_kind": "live", "seed": seed, "trials": mapping,
        "notice": NOTICE,
    })
    _exclusive_json(bundle / "manifest.json", {
        "schema_version": 1, "seed": seed, "trials": trials,
        "evaluation_mode": "azure_only" if azure_only else "paired",
        "audio_format": {"sample_rate_hz": 24000, "channels": 1, "sample_width": 2},
        "notice": NOTICE, "normalization": NORMALIZATION_NOTE,
        "audio_scope": AUDIO_SCOPE_NOTE,
    })
    return bundle


def _bundle(bundle: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = _read(bundle / "manifest.json")
    private = _read(bundle / "private" / "mapping.json")
    if manifest.get("schema_version") != 1 or private.get("schema_version") != 1:
        raise ValueError("Unsupported bundle schema")
    trials = manifest.get("trials")
    if not isinstance(trials, list) or not trials:
        raise ValueError("Empty trials")
    ids = [trial["trial_id"] for trial in trials]
    if len(set(ids)) != len(ids) or set(ids) != set(private.get("trials", {})):
        raise ValueError("Duplicate or mismatched trial mapping")
    for trial in trials:
        expected = {"A"} if manifest.get("evaluation_mode") == "azure_only" else {"A", "B"}
        if set(trial["clips"]) != expected:
            raise ValueError("A trial must contain exactly A/B")
        for clip in trial["clips"].values():
            path = _inside(bundle, clip["wav_path"])
            if hashlib.sha256(path.read_bytes()).hexdigest() != clip["sha256"]:
                raise ValueError("Audio changed since preparation")
    return manifest, private


def _listener_id(listener: str) -> None:
    if not re.fullmatch(r"listener[0-9]{2,6}", listener):
        raise ValueError("Use a synthetic local ID: listener01, listener02, ...")


def _assignments(manifest: dict[str, Any], listener: str) -> list[dict[str, Any]]:
    digest = hashlib.sha256(f"{manifest['seed']}:{listener}".encode()).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    trials = list(manifest["trials"])
    rng.shuffle(trials)
    # Balance provider-first presentation, not merely swaps of public A/B.
    # Public A/B is already balanced; retain its orientation, shuffle trial order.
    # An optional reversal is applied globally (not independently per trial).
    reverse = bool(rng.getrandbits(1))
    return [
        {"trial_id": trial["trial_id"], "order": (
            ["A"] if manifest.get("evaluation_mode") == "azure_only"
            else ["B", "A"] if reverse else ["A", "B"]
        )}
        for trial in trials
    ]


def _registration(bundle: Path, manifest: dict[str, Any], listener: str) -> dict[str, Any]:
    path = bundle / "listeners" / f"{listener}.json"
    if path.exists():
        registration = _read(path)
    else:
        print("Use only generic conditions; never enter personal identifiers.")
        headphones = _choice("Headphones [yes/no]: ", ("yes", "no"))
        environment = _choice("Listening conditions [quiet/noisy/other]: ", ("quiet", "noisy", "other"))
        locale = input("Listening locale (e.g. en-IN): ").strip()
        if not re.fullmatch(r"[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*", locale):
            raise ValueError("Invalid listening locale")
        registration = {
            "schema_version": 1, "listener": listener, "registered_at": _now(),
            "conditions": {"headphones": headphones == "yes", "environment": environment, "locale": locale},
            "assignments": _assignments(manifest, listener),
        }
        _exclusive_json(path, registration)
    _validate_registration(registration, manifest, listener)
    return registration


def _validate_registration(registration: dict[str, Any], manifest: dict[str, Any], listener: str) -> None:
    if registration.get("schema_version") != 1 or registration.get("listener") != listener:
        raise ValueError("Invalid listener registration")
    _timestamp(registration.get("registered_at"))
    if registration.get("assignments") != _assignments(manifest, listener):
        raise ValueError("Invalid or changed listener assignments")
    conditions = registration.get("conditions", {})
    if (type(conditions.get("headphones")) is not bool
            or conditions.get("environment") not in ("quiet", "noisy", "other")
            or not isinstance(conditions.get("locale"), str)):
        raise ValueError("Invalid listener conditions")


def _choice(prompt: str, choices: tuple[str, ...]) -> str:
    while True:
        value = input(prompt).strip().lower()
        if value in choices:
            return value
        print(f"Choose one of: {', '.join(choices)}")


def validate_ratings(ratings: Any) -> None:
    """Require all six discrete 1–5 ratings; reject bools, fractions and NaN."""
    if not isinstance(ratings, dict) or set(ratings) != set(DIMENSIONS):
        raise ValueError("All six rating dimensions are required")
    if any(type(value) is not int or not 1 <= value <= 5 for value in ratings.values()):
        raise ValueError("Ratings must be integers from 1 to 5 (not bool/nonfinite)")


def _record(path: Path, listener: str, trial_id: str, label: str, kind: str) -> dict[str, Any]:
    record = _read(path)
    if (record.get("schema_version") != 1 or record.get("listener") != listener
            or record.get("trial_id") != trial_id or record.get("clip") != label):
        raise ValueError("Score record identity does not match its file")
    _timestamp(record.get("completed_at"))
    if kind == "transcription":
        _text(record.get("response"), "transcription", empty=True)
    else:
        validate_ratings(record.get("ratings"))
        annotations = record.get("annotations")
        if not isinstance(annotations, dict) or set(annotations) != set(ANNOTATIONS):
            raise ValueError("Missing annotations")
        for value in annotations.values():
            _text(value, "annotation", empty=True)
    return record


def _play(path: Path) -> None:
    if sys.platform != "win32":
        raise ValueError("--play is only supported on Windows; open the WAV locally instead")
    import winsound
    winsound.PlaySound(str(path.resolve()), winsound.SND_FILENAME)


def score(bundle_dir: Path, *, listener: str, play: bool = False) -> None:
    """Register/resume; all free transcriptions precede any targets or ratings."""
    _listener_id(listener)
    bundle = Path(bundle_dir)
    print(NOTICE)
    print(AUDIO_SCOPE_NOTE)
    with _lock(bundle):
        manifest, private = _bundle(bundle)
        registration = _registration(bundle, manifest, listener)
        trials = {trial["trial_id"]: trial for trial in manifest["trials"]}
        folder = bundle / "scores" / listener
        folder.mkdir(parents=True, exist_ok=True)
        for assignment in registration["assignments"]:
            trial_id, order = assignment["trial_id"], assignment["order"]
            trial = trials[trial_id]
            print(f"\n{trial_id} | locale {trial['locale']}")
            # Commit ALL trials before disclosing targets: repeated scripts in
            # later trials must not be primed by earlier pronunciation targets.
            for label in order:
                path = folder / f"{trial_id}_{label}.transcription.json"
                if path.exists():
                    _record(path, listener, trial_id, label, "transcription")
                    continue
                audio = _inside(bundle, trial["clips"][label]["wav_path"])
                print(f"Clip {label}: {audio}")
                if play:
                    _play(audio)
                response = input("Free transcription (empty if nothing understood): ")
                _exclusive_json(path, {
                    "schema_version": 1, "listener": listener, "trial_id": trial_id,
                    "clip": label, "response": response, "completed_at": _now(),
                })
        for assignment in registration["assignments"]:
            trial_id, order = assignment["trial_id"], assignment["order"]
            trial = trials[trial_id]
            print(f"\n{trial_id} | locale {trial['locale']}")
            targets = private["trials"][trial_id]["pronunciation_targets"]
            print(f"Pronunciation targets (transcriptions now committed): {', '.join(targets)}")
            print("Rate 1=worst to 5=best; glitches: 5=none, 1=severe/frequent.")
            for label in order:
                path = folder / f"{trial_id}_{label}.rating.json"
                if path.exists():
                    _record(path, listener, trial_id, label, "rating")
                    continue
                print(f"Rate clip {label}; replay locally if needed.")
                if play:
                    _play(_inside(bundle, trial["clips"][label]["wav_path"]))
                ratings = {}
                for dimension in DIMENSIONS:
                    ratings[dimension] = int(_choice(f"{dimension} [1-5]: ", ("1", "2", "3", "4", "5")))
                annotations = {key: input(f"{key} (optional, no personal details): ") for key in ANNOTATIONS}
                validate_ratings(ratings)
                _exclusive_json(path, {
                    "schema_version": 1, "listener": listener, "trial_id": trial_id,
                    "clip": label, "ratings": ratings, "annotations": annotations,
                    "completed_at": _now(),
                })
        complete = folder / "completion.json"
        if not complete.exists():
            _exclusive_json(complete, {
                "schema_version": 1, "listener": listener, "completed_at": _now(),
            })
        print(f"Completed {listener}. No reference transcript or provider mapping was displayed.")


def _summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    dimensions = {}
    for dimension in DIMENSIONS:
        values = [record["ratings"][dimension] for record in records]
        dimensions[dimension] = {
            "mean": statistics.mean(values), "median": statistics.median(values),
            "count": len(values),
        }
    word_total = sum(record["errors"]["reference_words"] for record in records)
    char_total = sum(record["errors"]["reference_characters"] for record in records)
    return {
        "rating_count": len(records),
        "listener_count": len({record["listener"] for record in records}),
        "sample_count": len({record["sample_id"] for record in records}),
        "trial_count": len({record["trial_id"] for record in records}),
        "dimensions": dimensions,
        "wer": sum(record["errors"]["word_edits"] for record in records) / word_total,
        "cer": sum(record["errors"]["character_edits"] for record in records) / char_total,
        "reference_words": word_total, "reference_characters": char_total,
    }


def aggregate(bundle_dir: Path) -> dict[str, Any]:
    """Reveal only when every registered listener has every committed score."""
    bundle = Path(bundle_dir)
    with _lock(bundle):
        manifest, private = _bundle(bundle)
        registrations = sorted((bundle / "listeners").glob("*.json"))
        if not registrations:
            raise ValueError("No registered listeners; cannot fabricate scores")
        records = []
        for path in registrations:
            listener = path.stem
            _listener_id(listener)
            registration = _read(path)
            _validate_registration(registration, manifest, listener)
            folder = bundle / "scores" / listener
            expected_files = {"completion.json"}
            for trial in manifest["trials"]:
                trial_id = trial["trial_id"]
                truth = private["trials"][trial_id]
                for label in trial["clips"]:
                    response_path = folder / f"{trial_id}_{label}.transcription.json"
                    rating_path = folder / f"{trial_id}_{label}.rating.json"
                    expected_files.update((response_path.name, rating_path.name))
                    if not response_path.exists() or not rating_path.exists():
                        raise ValueError("All trials for ALL registered listeners must be complete before reveal")
                    response = _record(response_path, listener, trial_id, label, "transcription")
                    rating = _record(rating_path, listener, trial_id, label, "rating")
                    records.append({
                        "listener": listener, "trial_id": trial_id,
                        "sample_id": truth["sample_id"], "locale": trial["locale"],
                        "provider": truth["clips"][label]["provider"],
                        "ratings": rating["ratings"],
                        "errors": transcription_errors(truth["expected_normalized_text"], response["response"]),
                    })
            if {item.name for item in folder.glob("*.json")} != expected_files:
                raise ValueError("Incomplete completion marker or duplicate/unexpected score files")
            complete = _read(folder / "completion.json")
            if complete.get("listener") != listener or complete.get("schema_version") != 1:
                raise ValueError("Invalid completion marker")
            _timestamp(complete.get("completed_at"))
        by_provider: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_locale: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for record in records:
            by_provider[record["provider"]].append(record)
            by_locale[record["locale"]][record["provider"]].append(record)
        report = {
            "schema_version": 1, "evidence_kind": "live", "completed_at": _now(),
            "evaluation_mode": manifest.get("evaluation_mode", "paired"),
            "listener_count": len(registrations),
            "sample_count": len({record["sample_id"] for record in records}),
            "trial_count": len(manifest["trials"]),
            "interpretation": (
                "Descriptive ratings, not a population MOS estimate. "
                "Single-listener results cannot support population inference. "
                "No confidence intervals: listeners, not clips/repetitions, are the independent unit."
            ),
            "normalization": NORMALIZATION_NOTE,
            "audio_scope": AUDIO_SCOPE_NOTE,
            "providers": {provider: _summary(rows) for provider, rows in sorted(by_provider.items())},
            "locales": {
                locale: {provider: _summary(rows) for provider, rows in sorted(groups.items())}
                for locale, groups in sorted(by_locale.items())
            },
        }
        # Revealed reports stay private and are immutable snapshots. A later listener
        # may be registered, but no new report is published until all are complete.
        filename = f"aggregate-{uuid.uuid4().hex}.json"
        _exclusive_json(bundle / "private" / filename, report)
        return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparing = commands.add_parser("prepare", help="Prepare successful real live pairs only")
    preparing.add_argument("run_dir", type=Path)
    preparing.add_argument("--seed", type=int, default=41)
    preparing.add_argument("--output", type=Path)
    preparing.add_argument("--azure-only", action="store_true", help="Single-provider listening; not a blinded provider comparison")
    scoring = commands.add_parser("score", help="Register/resume a local pseudonymous listener")
    scoring.add_argument("bundle_dir", type=Path)
    scoring.add_argument("--listener", required=True)
    scoring.add_argument("--play", action="store_true", help="Opt-in synchronous Windows WAV playback")
    aggregating = commands.add_parser("aggregate", help="Reveal only after every listener finishes")
    aggregating.add_argument("bundle_dir", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            bundle = prepare(
                args.run_dir, seed=args.seed, output=args.output,
                azure_only=args.azure_only,
            )
            print(f"Prepared {bundle}\n{NOTICE}\nLive label is trusted metadata, not proof of provenance.")
        elif args.command == "score":
            score(args.bundle_dir, listener=args.listener, play=args.play)
        else:
            print(json.dumps(aggregate(args.bundle_dir), ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, OSError, EOFError, KeyboardInterrupt, wave.Error, KeyError, TypeError) as exc:
        print(f"Listening evaluation stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
