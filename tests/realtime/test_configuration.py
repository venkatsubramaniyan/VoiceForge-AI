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
