"""Entirely fabricated offline WAV fixtures; never contact providers or play audio."""

from array import array
import builtins
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import uuid
import wave

import pytest

from evaluations.tts import listening


def test_windows_playback_uses_filename_without_async_flag(monkeypatch, tmp_path):
    calls = []
    filename_flag = 0x00020000
    async_flag = 0x0001
    monkeypatch.setattr(listening.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "winsound", SimpleNamespace(
        SND_FILENAME=filename_flag,
        SND_ASYNC=async_flag,
        PlaySound=lambda path, flags: calls.append((path, flags)),
    ))
    path = tmp_path / "clip.wav"
    listening._play(path)
    assert calls == [(str(path.resolve()), filename_flag)]
    assert calls[0][1] & async_flag == 0


@pytest.fixture
def workspace():
    # Keep all generated data inside the repository, not OS temporary folders.
    root = Path.cwd() / f".listening-test-{uuid.uuid4().hex}"
    root.mkdir()
    try:
        yield root
    finally:
        shutil.rmtree(root)


def _json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _wav(path: Path, samples=None, *, rate=24000, channels=1, width=2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if samples is None:
        samples = [round(3000 * math.sin(index * 0.1)) for index in range(2400)]
    pcm = array("h", samples)
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(str(path), "wb") as handle:
        handle.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        handle.writeframes(pcm.tobytes())


def _fabricated_live_label_fixture(root: Path, count=4) -> Path:
    """Deliberately fabricated 'live' metadata ONLY to test the input contract."""
    run_dir = root / "fabricated-test-run"
    records = []
    for index in range(count):
        for provider in ("azure", "openai"):
            relative = f"audio/{provider}-{index}.wav"
            _wav(run_dir / relative)
            records.append({
                "provider": provider, "sample_id": f"SECRET-SAMPLE-{index}",
                "mode": "incremental", "repetition": 0, "status": "completed",
                "wav_path": relative, "locale": "en-IN",
                "expected_normalized_text": "The parcel reaches Bengaluru tomorrow",
                "pronunciation_targets": ["Bengaluru"],
                "scoring_notes": "SECRET answer guidance",
            })
    _json(run_dir / "results.json", {
        "schema_version": 1, "evidence_kind": "live", "runs": records,
        "fixture_notice": "Fabricated offline test data; NOT real live evidence.",
    })
    return run_dir


def _bundle(workspace: Path, count=4) -> Path:
    return listening.prepare(_fabricated_live_label_fixture(workspace, count))


def test_azure_only_three_clips_score_and_aggregate(workspace, monkeypatch):
    source = _fabricated_live_label_fixture(workspace, count=3)
    document = _read(source / "results.json")
    document["runs"] = [run for run in document["runs"] if run["provider"] == "azure"]
    _json(source / "results.json", document)
    bundle = listening.prepare(source, azure_only=True)
    manifest = _read(bundle / "manifest.json")
    assert manifest["evaluation_mode"] == "azure_only"
    assert len(manifest["trials"]) == 3
    assert all(set(trial["clips"]) == {"A"} for trial in manifest["trials"])
    _answers(monkeypatch)
    listening.score(bundle, listener="listener01")
    report = listening.aggregate(bundle)
    assert report["evaluation_mode"] == "azure_only"
    assert report["sample_count"] == 3 and set(report["providers"]) == {"azure"}


def _answers(monkeypatch, *, transcript="The parcel reaches Bengaluru tomorrow", fail_after=None):
    calls = []

    def answer(prompt):
        calls.append(prompt)
        if fail_after is not None and len(calls) > fail_after:
            raise EOFError("Interrupted synthetic fixture")
        if prompt.startswith("Headphones"):
            return "yes"
        if prompt.startswith("Listening conditions"):
            return "quiet"
        if prompt.startswith("Listening locale"):
            return "en-IN"
        if prompt.startswith("Free transcription"):
            return transcript
        if "[1-5]" in prompt:
            return "4"
        return ""

    monkeypatch.setattr(builtins, "input", answer)
    return calls


def test_prepare_reproducible_balanced_anonymous_and_no_input_modification(workspace):
    source = _fabricated_live_label_fixture(workspace, count=7)
    original = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (source / "audio").glob("*.wav")
    }
    left = listening.prepare(source, seed=41, output=workspace / "first")
    right = listening.prepare(source, seed=41, output=workspace / "second")
    assert (left / "manifest.json").read_bytes() == (right / "manifest.json").read_bytes()
    assert (left / "private" / "mapping.json").read_bytes() == (right / "private" / "mapping.json").read_bytes()
    for path in (left / "audio").glob("*.wav"):
        assert path.read_bytes() == (right / "audio" / path.name).read_bytes()
    manifest = _read(left / "manifest.json")
    private = _read(left / "private" / "mapping.json")
    public = json.dumps(manifest)
    for secret in ("azure", "openai", "SECRET", "Bengaluru", "expected_normalized_text", "pronunciation_targets"):
        assert secret not in public
    providers = [item["clips"]["A"]["provider"] for item in private["trials"].values()]
    assert abs(providers.count("azure") - providers.count("openai")) == 1
    assert {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (source / "audio").glob("*.wav")
    } == original
    for listener in ("listener01", "listener02", "listener03"):
        assignments = listening._assignments(manifest, listener)
        assert assignments == listening._assignments(manifest, listener)
        first = [
            private["trials"][item["trial_id"]]["clips"][item["order"][0]]["provider"]
            for item in assignments
        ]
        assert abs(first.count("azure") - first.count("openai")) <= 1


def test_different_seeds_shuffle_trials(workspace):
    source = _fabricated_live_label_fixture(workspace, count=8)
    left = listening.prepare(source, seed=41, output=workspace / "first")
    right = listening.prepare(source, seed=42, output=workspace / "second")
    def samples(bundle):
        return [
            item["sample_id"]
            for item in _read(bundle / "private" / "mapping.json")["trials"].values()
        ]
    assert samples(left) != samples(right)


@pytest.mark.parametrize("kind", ["offline_fake", "unknown", None])
def test_rejects_non_live_evidence(workspace, kind):
    source = _fabricated_live_label_fixture(workspace)
    results = _read(source / "results.json")
    results["evidence_kind"] = kind
    _json(source / "results.json", results)
    with pytest.raises(ValueError, match="Only live evidence"):
        listening.prepare(source)
    assert not (source / "listening").exists()


def test_rejects_per_record_fake_flag(workspace):
    source = _fabricated_live_label_fixture(workspace)
    results = _read(source / "results.json")
    results["runs"][0]["evidence_kind"] = "offline_fake"
    _json(source / "results.json", results)
    with pytest.raises(ValueError, match="fake/non-live"):
        listening.prepare(source)


@pytest.mark.parametrize("field,value", [
    ("expected_normalized_text", "Different actual script"),
    ("locale", "hi-IN"),
    ("pronunciation_targets", ["different"]),
    ("scoring_notes", "different guidance"),
])
def test_rejects_mismatched_expectations(workspace, field, value):
    source = _fabricated_live_label_fixture(workspace)
    results = _read(source / "results.json")
    results["runs"][0][field] = value
    _json(source / "results.json", results)
    with pytest.raises(ValueError, match="mismatched expectations"):
        listening.prepare(source)


def test_selects_only_successful_same_sample_mode_repetition_pairs(workspace):
    source = _fabricated_live_label_fixture(workspace)
    results = _read(source / "results.json")
    results["runs"][1]["status"] = "failed"
    results["runs"][3]["mode"] = "complete"
    results["runs"][5]["repetition"] = 1
    _json(source / "results.json", results)
    bundle = listening.prepare(source)
    assert len(_read(bundle / "manifest.json")["trials"]) == 1
    mapping = _read(bundle / "private" / "mapping.json")["trials"]
    assert next(iter(mapping.values()))["sample_id"] == "SECRET-SAMPLE-3"


@pytest.mark.parametrize("flag", ["comparison_eligible", "source_text_matches_corpus"])
def test_excludes_ineligible_or_non_corpus_scripts_before_wav_validation(workspace, flag):
    source = _fabricated_live_label_fixture(workspace, count=2)
    results = _read(source / "results.json")
    results["runs"][0][flag] = False
    results["runs"][0]["expected_normalized_text"] = "Unrelated dynamic LLM script"
    results["runs"][0]["wav_path"] = None
    _json(source / "results.json", results)
    bundle = listening.prepare(source)
    assert len(_read(bundle / "manifest.json")["trials"]) == 1
    mapping = _read(bundle / "private" / "mapping.json")["trials"]
    assert next(iter(mapping.values()))["sample_id"] == "SECRET-SAMPLE-1"
    assert "device underrun zeros" in _read(bundle / "manifest.json")["audio_scope"]


def test_all_ineligible_and_empty_cancelled_runs_cannot_create_pairs(workspace):
    source = _fabricated_live_label_fixture(workspace, count=1)
    results = _read(source / "results.json")
    results["runs"][0]["comparison_eligible"] = False
    results["runs"].extend([{"status": "empty"}, {"status": "cancelled"}, {"status": "failed"}])
    _json(source / "results.json", results)
    with pytest.raises(ValueError, match="No complete"):
        listening.prepare(source)


def test_rejects_no_pairs_and_duplicate_successes(workspace):
    source = _fabricated_live_label_fixture(workspace, count=1)
    results = _read(source / "results.json")
    results["runs"].append(results["runs"][0])
    _json(source / "results.json", results)
    with pytest.raises(ValueError, match="Duplicate"):
        listening.prepare(source)
    results["runs"] = results["runs"][:1]
    _json(source / "results.json", results)
    with pytest.raises(ValueError, match="No complete"):
        listening.prepare(source)


@pytest.mark.parametrize("overrides", [{"rate": 16000}, {"channels": 2}, {"width": 1}])
def test_rejects_wrong_wav_format_without_resampling(workspace, overrides):
    source = _fabricated_live_label_fixture(workspace, count=1)
    _wav(source / "audio" / "azure-0.wav", **overrides)
    with pytest.raises(ValueError, match="24 kHz mono signed int16"):
        listening.prepare(source)
    assert not (source / "listening").exists()


@pytest.mark.parametrize("payload", [b"", b"not a wav"])
def test_rejects_empty_or_invalid_wav(workspace, payload):
    source = _fabricated_live_label_fixture(workspace, count=1)
    (source / "audio" / "azure-0.wav").write_bytes(payload)
    with pytest.raises((EOFError, wave.Error, ValueError)):
        listening.prepare(source)


def test_rejects_empty_pcm_and_truncated_wav(workspace):
    source = _fabricated_live_label_fixture(workspace, count=1)
    path = source / "audio" / "azure-0.wav"
    _wav(path, [])
    with pytest.raises(ValueError, match="Empty or truncated"):
        listening.prepare(source)
    _wav(path)
    path.write_bytes(path.read_bytes()[:-20])
    with pytest.raises(ValueError, match="Empty or truncated"):
        listening.prepare(source)


@pytest.mark.parametrize("relative", ["../outside.wav", "C:\\outside.wav"])
def test_rejects_path_escape(workspace, relative):
    source = _fabricated_live_label_fixture(workspace, count=1)
    results = _read(source / "results.json")
    results["runs"][0]["wav_path"] = relative
    _json(source / "results.json", results)
    with pytest.raises(ValueError, match="path"):
        listening.prepare(source)


def test_rms_matching_target_ceiling_and_limitations(workspace):
    source, output = workspace / "input.wav", workspace / "output.wav"
    _wav(source)
    levels = listening._matched_wav(source, output)
    assert levels["achieved_rms_dbfs"] == pytest.approx(-23, abs=0.01)
    assert levels["achieved_peak_dbfs"] <= -1
    assert levels["limitations"] == []
    assert len(listening._pcm(source)) == len(listening._pcm(output))
    _wav(source, [0] * 2399 + [32767])
    levels = listening._matched_wav(source, output)
    assert levels["achieved_peak_dbfs"] <= -1
    assert levels["achieved_rms_dbfs"] < -23
    assert set(levels["limitations"]) == {"peak_limited", "source_clipping"}
    assert levels["source_clipped_samples"] == 1
    assert levels["output_clipped_samples"] == 0
    _wav(source, [0] * 2400)
    levels = listening._matched_wav(source, output)
    assert levels["limitations"] == ["zero_signal"]
    assert levels["achieved_rms_dbfs"] is None
    assert levels["applied_gain"] == 1
    assert not any(listening._pcm(output))


def test_atomic_exclusive_json_does_not_replace_or_leave_staging(workspace):
    path = workspace / "record.json"
    listening._exclusive_json(path, {"original": 1})
    with pytest.raises(FileExistsError):
        listening._exclusive_json(path, {"replacement": 2})
    assert _read(path) == {"original": 1}
    assert not list(workspace.glob("*.pending"))
    with pytest.raises(ValueError):
        listening._exclusive_json(workspace / "nonfinite.json", {"value": math.nan})
    assert not (workspace / "nonfinite.json").exists()


@pytest.mark.parametrize("bad", [True, False, 0, 6, -1, 1.5, 2.0, math.nan, math.inf, "3", None])
def test_invalid_ratings_rejected(bad):
    ratings = dict.fromkeys(listening.DIMENSIONS, 4)
    ratings["naturalness"] = bad
    with pytest.raises(ValueError, match="integers"):
        listening.validate_ratings(ratings)


@pytest.mark.parametrize("ratings", [None, {}, {"naturalness": 4}, dict.fromkeys((*listening.DIMENSIONS, "extra"), 4)])
def test_partial_or_extra_rating_dimensions_rejected(ratings):
    with pytest.raises(ValueError, match="six rating"):
        listening.validate_ratings(ratings)


def test_transcription_errors_normalization_and_empty_response():
    assert listening.transcription_errors("Hello, WORLD!", "hello world")["wer"] == 0
    assert listening.transcription_errors("one two", "one")["wer"] == 0.5
    assert listening.transcription_errors("one two", "")["wer"] == 1
    assert listening.transcription_errors("one", "one two three")["wer"] == 2
    assert listening.transcription_errors("नमस्ते Bengaluru", "नमस्ते Bengaluru")["cer"] == 0
    with pytest.raises(ValueError, match="Reference"):
        listening.transcription_errors("!!!", "nothing")
    assert "mixed-script" in listening.NORMALIZATION_NOTE


def test_placeholder_transcript_is_not_a_rating_and_can_be_reentered(workspace, monkeypatch):
    bundle = _bundle(workspace, count=1)
    _answers(monkeypatch, transcript="10")
    listening.score(bundle, listener="listener01")
    before = listening.aggregate(bundle)
    assert before["providers"]["azure"]["wer"] == 1
    assert before["providers"]["azure"]["cer"] == 1
    folder = bundle / "scores" / "listener01"
    ratings = {path.name: path.read_bytes() for path in folder.glob("*.rating.json")}
    backup = bundle / "private" / "transcription-correction"
    backup.mkdir()
    for path in [*folder.glob("*.transcription.json"), folder / "completion.json"]:
        path.rename(backup / path.name)
    calls = _answers(monkeypatch)
    listening.score(bundle, listener="listener01")
    assert sum(prompt.startswith("Free transcription") for prompt in calls) == 2
    assert not any("[1-5]" in prompt for prompt in calls)
    assert all((folder / name).read_bytes() == contents for name, contents in ratings.items())
    assert len(list((bundle / "private").glob("aggregate-*.json"))) == 1
    after = listening.aggregate(bundle)
    assert after["listener_count"] == 1
    assert after["providers"]["azure"]["wer"] == 0
    assert after["providers"]["azure"]["cer"] == 0
    assert len(list((bundle / "private").glob("aggregate-*.json"))) == 2


def test_score_commits_all_transcriptions_before_targets_even_repeated_scripts(workspace, monkeypatch, capsys):
    bundle = _bundle(workspace, count=2)
    base_answer = _answers(monkeypatch)
    ordinary_input = builtins.input
    transcripts = 0

    def guarded_input(prompt):
        nonlocal transcripts
        output = capsys.readouterr().out
        if prompt.startswith("Free transcription"):
            assert "Bengaluru" not in output
            assert "SECRET" not in output
            transcripts += 1
        if "[1-5]" in prompt:
            assert transcripts == 4
        assert "expected_normalized_text" not in output
        assert "SECRET answer guidance" not in output
        return ordinary_input(prompt)

    monkeypatch.setattr(builtins, "input", guarded_input)
    listening.score(bundle, listener="listener01")
    assert sum(prompt.startswith("Free transcription") for prompt in base_answer) == 4
    assert (bundle / "scores" / "listener01" / "completion.json").exists()
    assert len(list((bundle / "scores" / "listener01").glob("*.rating.json"))) == 4
    listening._timestamp(_read(bundle / "scores" / "listener01" / "completion.json")["completed_at"])
    report = listening.aggregate(bundle)
    assert report["listener_count"] == 1
    assert report["sample_count"] == 2
    assert report["trial_count"] == 2
    for provider in ("azure", "openai"):
        summary = report["providers"][provider]
        assert summary["wer"] == 0
        assert summary["cer"] == 0
        assert summary["listener_count"] == 1
        assert summary["sample_count"] == 2
        for value in summary["dimensions"].values():
            assert value == {"mean": 4, "median": 4, "count": 2}
        assert report["locales"]["en-IN"][provider] == summary
    assert "not a population MOS" in report["interpretation"]
    assert "No confidence intervals" in report["interpretation"]
    assert list((bundle / "private").glob("aggregate-*.json"))


def test_resume_keeps_existing_records_and_never_duplicates(workspace, monkeypatch):
    bundle = _bundle(workspace, count=1)
    _answers(monkeypatch, fail_after=4)
    with pytest.raises(EOFError):
        listening.score(bundle, listener="listener01")
    folder = bundle / "scores" / "listener01"
    existing = {path.name: path.read_bytes() for path in folder.glob("*.json")}
    assert len(existing) == 1
    with pytest.raises(ValueError, match="ALL registered"):
        listening.aggregate(bundle)
    calls = _answers(monkeypatch)
    listening.score(bundle, listener="listener01")
    assert sum(prompt.startswith("Free transcription") for prompt in calls) == 1
    assert all((folder / name).read_bytes() == contents for name, contents in existing.items())
    completed = {path.name: path.read_bytes() for path in folder.glob("*.json")}
    calls = _answers(monkeypatch)
    listening.score(bundle, listener="listener01")
    assert calls == []
    assert completed == {path.name: path.read_bytes() for path in folder.glob("*.json")}
    listening.aggregate(bundle)


def test_no_listener_and_all_registered_listener_gate(workspace, monkeypatch):
    bundle = _bundle(workspace, count=1)
    with pytest.raises(ValueError, match="No registered"):
        listening.aggregate(bundle)
    _answers(monkeypatch)
    listening.score(bundle, listener="listener01")
    first_report = listening.aggregate(bundle)
    assert first_report["listener_count"] == 1
    reports = list((bundle / "private").glob("aggregate-*.json"))
    _answers(monkeypatch, fail_after=3)
    with pytest.raises(EOFError):
        listening.score(bundle, listener="listener02")
    with pytest.raises(ValueError, match="ALL registered"):
        listening.aggregate(bundle)
    assert reports == list((bundle / "private").glob("aggregate-*.json"))
    _answers(monkeypatch, transcript="")
    listening.score(bundle, listener="listener02")
    report = listening.aggregate(bundle)
    assert report["listener_count"] == 2
    assert report["providers"]["azure"]["wer"] == 0.5
    assert report["providers"]["azure"]["dimensions"]["naturalness"]["count"] == 2
    assert _read(bundle / "listeners" / "listener01.json")["conditions"] == {
        "headphones": True, "environment": "quiet", "locale": "en-IN",
    }


def test_provider_locale_statistics_and_sample_counts_are_not_repetition_counts(workspace, monkeypatch):
    source = _fabricated_live_label_fixture(workspace, count=2)
    results = _read(source / "results.json")
    for run in results["runs"][2:]:
        run["sample_id"] = "SECRET-SAMPLE-0"
        run["mode"] = "complete"
        run["locale"] = "hi-IN"
    _json(source / "results.json", results)
    bundle = listening.prepare(source)
    mapping = _read(bundle / "private" / "mapping.json")["trials"]
    first_providers = [trial["clips"]["A"]["provider"] for trial in mapping.values()]
    assert sorted(first_providers) == ["azure", "openai"]
    for listener in ("listener01", "listener02"):
        _answers(monkeypatch)
        listening.score(bundle, listener=listener)
        for path in (bundle / "scores" / listener).glob("*.rating.json"):
            record = _read(path)
            provider = mapping[record["trial_id"]]["clips"][record["clip"]]["provider"]
            value = (1 if listener == "listener01" else 3) if provider == "azure" else 5
            record["ratings"] = dict.fromkeys(listening.DIMENSIONS, value)
            _json(path, record)
    report = listening.aggregate(bundle)
    assert report["sample_count"] == 1
    assert report["trial_count"] == 2
    assert report["providers"]["azure"]["sample_count"] == 1
    assert report["providers"]["azure"]["dimensions"]["prosody"] == {
        "mean": 2, "median": 2, "count": 4,
    }
    for locale in ("en-IN", "hi-IN"):
        assert report["locales"][locale]["azure"]["dimensions"]["prosody"] == {
            "mean": 2, "median": 2, "count": 2,
        }
        assert report["locales"][locale]["openai"]["dimensions"]["prosody"] == {
            "mean": 5, "median": 5, "count": 2,
        }


@pytest.mark.parametrize("listener", ["Alice", "alice@example.com", "../listener01", "listener1", "listener01/name"])
def test_rejects_identifying_or_unsafe_listener_ids(workspace, listener):
    with pytest.raises(ValueError, match="synthetic"):
        listening.score(workspace, listener=listener)


@pytest.mark.parametrize("corruption", ["missing_rating", "partial", "bool", "nan", "wrong_identity", "duplicate", "missing_completion"])
def test_aggregate_refuses_invalid_or_partial_records(workspace, monkeypatch, corruption):
    bundle = _bundle(workspace, count=1)
    _answers(monkeypatch)
    listening.score(bundle, listener="listener01")
    folder = bundle / "scores" / "listener01"
    path = next(folder.glob("*.rating.json"))
    if corruption == "missing_rating":
        path.unlink()
    elif corruption == "missing_completion":
        (folder / "completion.json").unlink()
    elif corruption == "duplicate":
        shutil.copyfile(path, folder / "duplicate.rating.json")
    else:
        data = _read(path)
        if corruption == "partial":
            del data["ratings"]["prosody"]
        elif corruption == "bool":
            data["ratings"]["prosody"] = True
        elif corruption == "nan":
            data["ratings"]["prosody"] = math.nan
        elif corruption == "wrong_identity":
            data["listener"] = "listener02"
        _json(path, data)
    with pytest.raises(ValueError):
        listening.aggregate(bundle)
    assert not list((bundle / "private").glob("aggregate-*.json"))


def test_audio_integrity_and_exclusive_bundle_lock(workspace, monkeypatch):
    bundle = _bundle(workspace, count=1)
    _answers(monkeypatch)
    with listening._lock(bundle):
        with pytest.raises(ValueError, match="in use"):
            listening.score(bundle, listener="listener01")
    path = next((bundle / "audio").glob("*.wav"))
    _wav(path, [1] * 2400)
    with pytest.raises(ValueError, match="Audio changed"):
        listening.score(bundle, listener="listener01")
    assert not (bundle / ".listening.lock").exists()


def test_cli_prepare_score_aggregate_and_error_exit(workspace, monkeypatch, capsys):
    source = _fabricated_live_label_fixture(workspace, count=1)
    assert listening.main(["prepare", str(source), "--seed", "41"]) == 0
    assert "self-administration" in capsys.readouterr().out
    bundle = source / "listening"
    assert listening.main(["aggregate", str(bundle)]) == 2
    assert "No registered listeners" in capsys.readouterr().err
    _answers(monkeypatch)
    assert listening.main(["score", str(bundle), "--listener", "listener01"]) == 0
    capsys.readouterr()
    assert listening.main(["aggregate", str(bundle)]) == 0
    assert json.loads(capsys.readouterr().out)["listener_count"] == 1
    assert listening.main(["prepare", str(source)]) == 2
