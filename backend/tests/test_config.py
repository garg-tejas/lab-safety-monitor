from pathlib import Path

import pytest

from app.core.config import Settings

EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"


def example_keys():
    lines = EXAMPLE.read_text().splitlines()
    return [line.split("=", 1)[0] for line in lines if "=" in line and not line.startswith("#")]


def test_env_example_loads_as_documented():
    settings = Settings(_env_file=EXAMPLE)
    assert settings.CORS_ORIGINS == ["http://localhost:3000", "http://127.0.0.1:3000"]


def test_env_example_only_documents_settings_that_exist():
    assert [key for key in example_keys() if key not in Settings.model_fields] == []


def test_sam2_weights_follow_the_model_type():
    settings = Settings(_env_file=None, SAM2_MODEL_TYPE="sam2.1_hiera_tiny")
    assert settings.SAM2_MODEL_PATH.name == "sam2.1_hiera_tiny.pt"


@pytest.mark.parametrize("raw", ["http://a, http://b", '["http://a", "http://b"]'])
def test_cors_origins_accept_csv_and_json(monkeypatch, raw):
    monkeypatch.setenv("CORS_ORIGINS", raw)
    assert Settings(_env_file=None).CORS_ORIGINS == ["http://a", "http://b"]
