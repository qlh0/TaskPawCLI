from __future__ import annotations

import json

import pytest

from taskpaw.config import config_to_public_dict, load_config


def test_config_precedence(tmp_path, monkeypatch):
    home = tmp_path / "home"
    project = tmp_path / "project"
    (home / ".taskpaw").mkdir(parents=True)
    (project / ".taskpaw").mkdir(parents=True)
    (home / ".taskpaw" / "config.json").write_text(
        json.dumps({"llm": {"provider": "home", "model": "home-model"}}),
        encoding="utf-8",
    )
    (project / ".taskpaw" / "config.json").write_text(
        json.dumps({"llm": {"provider": "project", "model": "project-model"}}),
        encoding="utf-8",
    )
    (project / ".env").write_text("TASKPAW_MODEL=env-file-model\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("TASKPAW_PROVIDER", "process")

    config = load_config(
        project_root=project,
        overrides={"llm": {"model": "cli-model"}},
    )

    assert config.llm.provider == "process"
    assert config.llm.model == "cli-model"


def test_provider_specific_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TASKPAW_PROVIDER", "deepseek")
    monkeypatch.delenv("TASKPAW_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-key")

    config = load_config(project_root=tmp_path)

    assert config.llm.api_key == "deepseek-key"


def test_web_configuration_merges_with_old_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    config = load_config(tmp_path, overrides={"web": {"max_redirects": 0}}, env={})
    assert config.web.max_redirects == 0
    assert config.web.max_http_attempts == 30
    assert config_to_public_dict(config)["web"]["max_response_bytes"] == 2 * 1024**2


@pytest.mark.parametrize(
    "override", [{"request_deadline": float("nan")}, {"max_search_calls": True}],
)
def test_invalid_web_configuration_is_rejected(tmp_path, monkeypatch, override):
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    with pytest.raises(ValueError, match=r"web\."):
        load_config(tmp_path, overrides={"web": override}, env={})
