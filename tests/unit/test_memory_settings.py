"""Memory settings: kill switch, env tunables and default prompt from system_defaults.yaml."""
import yaml

from tools.memory import settings


def test_kill_switch_is_read_on_every_call(monkeypatch):
    monkeypatch.delenv("AICT_AGENT_MEMORY_ENABLED", raising=False)
    assert settings.memory_feature_enabled() is True
    for off in ("0", "false", "off"):
        monkeypatch.setenv("AICT_AGENT_MEMORY_ENABLED", off)
        assert settings.memory_feature_enabled() is False
        monkeypatch.setenv("AICT_AGENT_MEMORY_ENABLED", "true")
        assert settings.memory_feature_enabled() is True


def test_env_tunables_default_and_invalid(monkeypatch):
    monkeypatch.delenv("AICT_MEMORY_MAX_FACTS_PER_EXTRACTION", raising=False)
    assert settings.max_facts_per_extraction() == 20
    monkeypatch.setenv("AICT_MEMORY_MAX_CHARS_PER_FACT", "100")
    assert settings.max_chars_per_fact() == 100
    for bad in ("0", "-3", "x", ""):
        monkeypatch.setenv("AICT_MEMORY_MAX_CONCURRENT_EXTRACTIONS", bad)
        assert settings.max_concurrent_extractions() == 4


def test_default_prompt_equals_yaml_text_and_is_cached():
    with settings._DEFAULTS_PATH.open(encoding="utf-8") as fh:
        expected = yaml.safe_load(fh)["memory"]["default_extraction_prompt"].strip()
    prompt = settings.get_default_extraction_prompt()
    assert prompt == expected and prompt != settings._FALLBACK_EXTRACTION_PROMPT and "JSON" not in prompt
    assert settings.get_default_extraction_prompt() is prompt
