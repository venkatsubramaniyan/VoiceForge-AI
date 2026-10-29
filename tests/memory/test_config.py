import pytest

from voiceforge.memory.config import MemorySettings


def test_missing_env_names_not_secret_values(tmp_path):
    (tmp_path / ".env").write_text("AZURE_OPENAI_API_KEY=not-a-real-secret\n")
    with pytest.raises(ValueError, match="AZURE_OPENAI_ENDPOINT") as error:
        MemorySettings.from_env(tmp_path)
    assert "not-a-real-secret" not in str(error.value)


def test_https_endpoint_without_secrets_required():
    for endpoint in ["http://unit-test.invalid", "https://user:pass@unit-test.invalid", "https://unit-test.invalid?key=secret"]:
        with pytest.raises(ValueError):
            MemorySettings.secure_endpoint(endpoint)
