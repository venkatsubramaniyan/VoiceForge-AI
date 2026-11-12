import pytest

from voiceforge.realtime.config import RealtimeSettings


def test_production_session_mode_requires_a_private_signing_key(tmp_path):
    env_file = tmp_path / "realtime.env"
    env_file.write_text(
        "VOICEFORGE_REALTIME_DEV_AUTH=0\n"
        "VOICEFORGE_REALTIME_SIGNING_KEY=too-short\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="at least 32 bytes"):
        RealtimeSettings.from_env(env_file)

    signing_key = "x" * 32
    env_file.write_text(
        "VOICEFORGE_REALTIME_DEV_AUTH=0\n"
        f"VOICEFORGE_REALTIME_SIGNING_KEY={signing_key}\n",
        encoding="utf-8",
    )
    settings = RealtimeSettings.from_env(env_file)
    assert settings.signing_key == signing_key.encode("utf-8")
    assert signing_key not in repr(settings)


def test_realtime_configuration_rejects_invalid_origins_and_bounds(tmp_path):
    env_file = tmp_path / "realtime.env"
    env_file.write_text(
        "VOICEFORGE_REALTIME_ALLOWED_ORIGINS=*\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="HTTP\\(S\\) origins"):
        RealtimeSettings.from_env(env_file)

    env_file.write_text(
        "VOICEFORGE_REALTIME_MESSAGE_MAX_BYTES=10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="MESSAGE_MAX_BYTES"):
        RealtimeSettings.from_env(env_file)


def test_realtime_vad_settings_are_configurable_and_bounded(tmp_path):
    env_file = tmp_path / "realtime.env"
    env_file.write_text(
        "VOICEFORGE_REALTIME_VAD_ENABLED=0\n"
        "VOICEFORGE_REALTIME_VAD_RMS_THRESHOLD=0.08\n"
        "VOICEFORGE_REALTIME_BARGE_IN_MIN_SPEECH_MS=500\n",
        encoding="utf-8",
    )
    settings = RealtimeSettings.from_env(env_file)
    assert not settings.vad_enabled
    assert settings.vad_rms_threshold == 0.08
    assert settings.barge_in_min_speech_ms == 500

    env_file.write_text(
        "VOICEFORGE_REALTIME_VAD_RMS_THRESHOLD=2.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="VAD_RMS_THRESHOLD"):
        RealtimeSettings.from_env(env_file)
