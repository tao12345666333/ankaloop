"""Tests for the models database module."""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ankaloop.models_db import (
    BUILTIN_MODELS,
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_OUTPUT_LIMIT,
    ModelInfo,
    ModelsDatabase,
    ProviderInfo,
    get_context_window_from_database,
    get_output_limit_from_database,
    load_models_cache,
    lookup_output_limit_from_database,
    save_models_cache,
)


class TestModelInfo:
    """Tests for ModelInfo dataclass."""

    def test_default_values(self):
        """Test default values."""
        model = ModelInfo(id="test-model", name="Test Model")
        assert model.id == "test-model"
        assert model.name == "Test Model"
        assert model.context_window == DEFAULT_CONTEXT_WINDOW
        assert model.tool_call is False

    def test_from_api_data(self):
        """Test creating from API data."""
        api_data = {
            "name": "GPT-5.5",
            "family": "GPT-5",
            "limit": {"context": 128000, "output": 4096},
            "tool_call": True,
            "reasoning": False,
            "cost": {"input": 10.0, "output": 30.0},
        }
        model = ModelInfo.from_api_data("gpt-5.5", api_data, "openai")

        assert model.id == "gpt-5.5"
        assert model.name == "GPT-5.5"
        assert model.context_window == 128000
        assert model.output_limit == 4096
        assert model.tool_call is True
        assert model.provider_id == "openai"


class TestProviderInfo:
    """Tests for ProviderInfo dataclass."""

    def test_default_values(self):
        """Test default values."""
        provider = ProviderInfo(id="test", name="Test Provider")
        assert provider.id == "test"
        assert provider.name == "Test Provider"
        assert provider.models == {}

    def test_from_api_data(self):
        """Test creating from API data."""
        api_data = {
            "name": "OpenAI",
            "api": "https://api.openai.com/v1",
            "env": ["OPENAI_API_KEY"],
            "models": {
                "gpt-5.5": {
                    "name": "GPT-5.5",
                    "limit": {"context": 128000},
                }
            },
        }
        provider = ProviderInfo.from_api_data("openai", api_data)

        assert provider.id == "openai"
        assert provider.name == "OpenAI"
        assert provider.api_url == "https://api.openai.com/v1"
        assert "OPENAI_API_KEY" in provider.env_vars
        assert "gpt-5.5" in provider.models


class TestModelsDatabase:
    """Tests for ModelsDatabase class."""

    def test_empty_database(self):
        """Test empty database."""
        db = ModelsDatabase()
        assert db.providers == {}
        assert db.list_providers() == []

    def test_get_provider(self):
        """Test getting a provider."""
        provider = ProviderInfo(id="test", name="Test")
        db = ModelsDatabase(providers={"test": provider})

        assert db.get_provider("test") == provider
        assert db.get_provider("nonexistent") is None

    def test_get_model(self):
        """Test getting a model."""
        model = ModelInfo(id="test-model", name="Test Model")
        provider = ProviderInfo(id="test", name="Test", models={"test-model": model})
        db = ModelsDatabase(providers={"test": provider})

        assert db.get_model("test", "test-model") == model
        assert db.get_model("test", "nonexistent") is None
        assert db.get_model("nonexistent", "test-model") is None

    def test_find_model_by_name(self):
        """Test finding a model by name."""
        model = ModelInfo(id="gpt-5.5", name="GPT-5.5")
        provider = ProviderInfo(id="openai", name="OpenAI", models={"gpt-5.5": model})
        db = ModelsDatabase(providers={"openai": provider})

        found_model, found_provider = db.find_model_by_name("gpt-5.5")
        assert found_model == model
        assert found_provider == provider

        # Test partial matching
        found_model, found_provider = db.find_model_by_name("gpt-5.5")
        assert found_model == model

    def test_to_dict_and_from_dict(self):
        """Test serialization round-trip."""
        model = ModelInfo(id="test-model", name="Test", context_window=100000)
        provider = ProviderInfo(id="test", name="Test Provider", models={"test-model": model})
        db = ModelsDatabase(providers={"test": provider}, fetched_at="2024-01-01T00:00:00")

        data = db.to_dict()
        restored = ModelsDatabase.from_dict(data)

        assert restored.fetched_at == "2024-01-01T00:00:00"
        assert "test" in restored.providers
        assert "test-model" in restored.providers["test"].models
        assert restored.providers["test"].models["test-model"].context_window == 100000


class TestBuiltinModels:
    """Tests for built-in model fallbacks."""

    def test_builtin_models_exist(self):
        """Test that built-in models are defined."""
        # Check that some models are defined (specific models may change)
        assert len(BUILTIN_MODELS) > 0
        # Every family with a curated entry is represented. Grok, Qwen and
        # Mistral are deliberately absent and fall back to the heuristics.
        families = ["gpt", "claude", "gemini", "deepseek", "glm", "kimi", "minimax"]
        missing = [family for family in families if not any(family in m for m in BUILTIN_MODELS)]
        assert not missing, f"missing families in the offline table: {missing}"

    def test_builtin_models_shares_the_compaction_table(self):
        """The offline table is the same object compaction thresholds use."""
        from ankaloop.compaction import MODEL_CONTEXT_WINDOWS

        assert BUILTIN_MODELS is MODEL_CONTEXT_WINDOWS

    def test_builtin_values_reasonable(self):
        """Test that built-in values are reasonable."""
        for model, ctx in BUILTIN_MODELS.items():
            assert ctx >= 8_000, f"{model} context too small"
            assert ctx <= 2_000_000, f"{model} context too large"


class TestGetContextWindowFromDatabase:
    """Tests for get_context_window_from_database function."""

    def test_returns_builtin_when_no_cache(self):
        """Test fallback to built-in values."""
        with patch("ankaloop.models_db.load_models_cache", return_value=None):
            # Use a model from BUILTIN_MODELS
            first_model = next(iter(BUILTIN_MODELS.keys()))
            result = get_context_window_from_database(first_model)
            assert result == BUILTIN_MODELS[first_model]

    def test_returns_default_for_unknown(self):
        """Test default for unknown models."""
        with patch("ankaloop.models_db.load_models_cache", return_value=None):
            result = get_context_window_from_database("unknown-model-xyz")
            assert result == DEFAULT_CONTEXT_WINDOW

    def test_uses_database_when_available(self):
        """Test using database values."""
        model = ModelInfo(id="custom-model", name="Custom", context_window=999999)
        provider = ProviderInfo(id="custom", name="Custom", models={"custom-model": model})
        db = ModelsDatabase(providers={"custom": provider})

        with patch("ankaloop.models_db.load_models_cache", return_value=db):
            result = get_context_window_from_database("custom-model")
            assert result == 999999


class TestLookupOutputLimitFromDatabase:
    """Tests for lookup_output_limit_from_database (no silent fallback)."""

    def test_returns_none_when_no_cache(self):
        with patch("ankaloop.models_db.load_models_cache", return_value=None):
            assert lookup_output_limit_from_database("unknown-model-xyz") is None

    def test_returns_none_for_unknown_model(self):
        model = ModelInfo(id="custom-model", name="Custom", output_limit=4096)
        provider = ProviderInfo(id="custom", name="Custom", models={"custom-model": model})
        db = ModelsDatabase(providers={"custom": provider})

        with patch("ankaloop.models_db.load_models_cache", return_value=db):
            assert lookup_output_limit_from_database("unknown-model-xyz") is None

    def test_returns_limit_by_name_and_provider(self):
        model = ModelInfo(id="custom-model", name="Custom", provider_id="custom", output_limit=4096)
        provider = ProviderInfo(id="custom", name="Custom", models={"custom-model": model})
        db = ModelsDatabase(providers={"custom": provider})

        with patch("ankaloop.models_db.load_models_cache", return_value=db):
            assert lookup_output_limit_from_database("custom-model") == 4096
            assert lookup_output_limit_from_database("custom-model", provider_id="custom") == 4096

    def test_get_output_limit_falls_back_to_default(self):
        with patch("ankaloop.models_db.load_models_cache", return_value=None):
            assert get_output_limit_from_database("unknown-model-xyz") == DEFAULT_OUTPUT_LIMIT


class TestFetchModelsFromAPI:
    """Tests for fetch_models_from_api and the global UA."""

    def test_fetch_sends_ankaloop_user_agent(self):
        """The models.dev request must carry the AnkaLoop UA, not httpx's default."""
        from ankaloop import models_db

        captured = {}

        class FakeResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {}

        def fake_get(url, **kwargs):
            captured["headers"] = kwargs.get("headers")
            return FakeResponse()

        fake_client = MagicMock()
        fake_client.get.side_effect = fake_get
        fake_client.__enter__ = MagicMock(return_value=fake_client)
        fake_client.__exit__ = MagicMock(return_value=False)

        with patch.object(models_db.httpx, "Client", return_value=fake_client) as client_cls:
            models_db.fetch_models_from_api()

        client_cls.assert_called_once()
        headers = client_cls.call_args.kwargs["headers"]
        assert headers["User-Agent"].startswith("AnkaLoop/")

    def test_ankaloop_user_agent_includes_version(self):
        import ankaloop
        from ankaloop.user_agent import ankaloop_user_agent

        ua = ankaloop_user_agent()
        assert ua.startswith("AnkaLoop/")
        assert ankaloop.__version__ in ua

    def test_anka_extra_ua_appended(self, monkeypatch):
        from ankaloop.user_agent import ankaloop_user_agent

        monkeypatch.setenv("ANKA_EXTRA_UA", "prod-east")
        ua = ankaloop_user_agent()
        assert ua.endswith(" prod-east")


class TestCacheFunctions:
    """Tests for cache functions."""

    def test_save_and_load_cache(self):
        """Test saving and loading cache."""
        model = ModelInfo(id="test", name="Test", context_window=50000)
        provider = ProviderInfo(id="provider", name="Provider", models={"test": model})
        db = ModelsDatabase(providers={"provider": provider}, fetched_at="2024-01-01")

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = Path(tmpdir) / "models.json"

            with (
                patch("ankaloop.models_db.MODELS_CACHE_FILE", cache_file),
                patch("ankaloop.models_db.CACHE_DIR", Path(tmpdir)),
            ):
                # Save
                save_models_cache(db)

                # Verify file exists
                assert cache_file.exists()

                # Load
                loaded = load_models_cache()
                assert loaded is not None
                assert loaded.fetched_at == "2024-01-01"
                assert "provider" in loaded.providers

    def test_load_returns_none_when_no_cache(self):
        """Test load returns None when no cache file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = Path(tmpdir) / "nonexistent.json"

            with patch("ankaloop.models_db.MODELS_CACHE_FILE", cache_file):
                result = load_models_cache()
                assert result is None


class TestGatewayModelNormalization:
    """Tests for AI-gateway prefixed/suffixed model ID resolution."""

    def test_normalize_candidates_strips_gateway_prefixes_and_suffixes(self):
        from ankaloop.models_db import normalize_model_id_candidates

        candidates = normalize_model_id_candidates("my-gw/openrouter/anthropic/claude-sonnet-5-5:thinking")
        assert candidates[0] == "my-gw/openrouter/anthropic/claude-sonnet-5-5:thinking"
        assert "claude-sonnet-5-5" in candidates
        assert "anthropic/claude-sonnet-5-5" in candidates

        bedrock = normalize_model_id_candidates("us.anthropic.claude-sonnet-5-5-v1:0")
        assert "claude-sonnet-5-5" in bedrock

        at_suffix = normalize_model_id_candidates("team-proxy/deepseek-v4-flash@prod")
        assert "deepseek-v4-flash" in at_suffix

    def test_find_model_resolves_longer_gateway_id_and_avoids_version_collision(self):
        gpt55 = ModelInfo(id="gpt-5.5", name="GPT-5.5", context_window=1_050_000, output_limit=32_768)
        gpt55_pro = ModelInfo(id="gpt-5.5-pro", name="GPT-5.5 Pro", context_window=1_050_000, output_limit=65_536)
        claude5 = ModelInfo(id="claude-opus-5", name="Claude Opus 5", context_window=1_000_000)
        gemini_embed = ModelInfo(id="gemini-embedding-001", name="Gemini Embed", context_window=2_048)
        gemini4 = ModelInfo(id="gemini-4", name="Gemini 4", context_window=1_048_576)

        db = ModelsDatabase(
            providers={
                "openai": ProviderInfo(id="openai", name="OpenAI", models={"gpt-5.5": gpt55, "gpt-5.5-pro": gpt55_pro}),
                "anthropic": ProviderInfo(id="anthropic", name="Anthropic", models={"claude-opus-5": claude5}),
                "google": ProviderInfo(
                    id="google",
                    name="Google",
                    models={"gemini-embedding-001": gemini_embed, "gemini-4": gemini4},
                ),
            }
        )

        # Gateway prefix longer than DB ID resolves to longest specific match.
        found, _ = db.find_model_by_name("corp-gw/openai/gpt-5.5-pro-2026-06-01:high")
        assert found is gpt55_pro

        # Version boundary prevents claude-opus-4-5 from matching claude-opus-5.
        found_old, _ = db.find_model_by_name("gw/claude-opus-4-5")
        assert found_old is None

        # Non-chat embedding model never hijacks conversational lookup and vice versa.
        found_chat, _ = db.find_model_by_name("gw/google/gemini-4-neon")
        assert found_chat is gemini4
        found_emb, _ = db.find_model_by_name("gw/google/gemini-embedding-001")
        assert found_emb is gemini_embed

    def test_find_model_prioritizes_provider_prefix_in_model_id(self):
        m_default = ModelInfo(id="shared-model", name="Shared", context_window=128_000)
        m_or = ModelInfo(id="shared-model", name="Shared OR", context_window=256_000)
        db = ModelsDatabase(
            providers={
                "alpha": ProviderInfo(id="alpha", name="Alpha", models={"shared-model": m_default}),
                "openrouter": ProviderInfo(id="openrouter", name="OpenRouter", models={"shared-model": m_or}),
            }
        )

        found, provider = db.find_model_by_name("openrouter/shared-model")
        assert found is m_or
        assert provider is not None and provider.id == "openrouter"


class TestGatewayModelsDiscovery:
    """Tests for OpenAI-compatible gateway `/models` metadata discovery."""

    def setup_method(self):
        from ankaloop.compaction import clear_calibrated_context_windows, clear_gateway_model_metadata
        from ankaloop.models_db import clear_gateway_probe_cache

        clear_gateway_probe_cache()
        clear_gateway_model_metadata()
        clear_calibrated_context_windows()

    def teardown_method(self):
        from ankaloop.compaction import clear_calibrated_context_windows, clear_gateway_model_metadata
        from ankaloop.models_db import clear_gateway_probe_cache

        clear_gateway_probe_cache()
        clear_gateway_model_metadata()
        clear_calibrated_context_windows()

    def test_discover_gateway_models_populates_window_and_output_limit(self):
        from ankaloop.compaction import (
            calibrate_model_context_window,
            resolve_model_context_window,
            resolve_model_output_limit,
        )
        from ankaloop.config import ModelConfig
        from ankaloop.models_db import discover_gateway_models

        payload = {
            "object": "list",
            "data": [
                {
                    "id": "agn/agnes-3.0-flash",
                    "context_length": 512000,
                    "context_window": 512000,
                    "max_output_tokens": 65536,
                },
                {
                    "id": "vendor/vllm-local",
                    "max_model_len": 131072,
                    "max_completion_tokens": 16384,
                },
                {
                    "id": "or/nested-model",
                    "top_provider": {"context_length": 256000, "max_completion_tokens": 32768},
                },
            ],
        }
        mock_response = MagicMock()
        mock_response.json.return_value = payload
        mock_response.raise_for_status.return_value = None

        with patch("ankaloop.models_db.httpx.get", return_value=mock_response) as mock_get:
            discovered = discover_gateway_models(
                "https://gw.example.com/v1",
                api_key="test-token",
            )
            # Second call within TTL uses cache without re-fetching.
            discover_gateway_models("https://gw.example.com/v1", api_key="test-token")

        assert mock_get.call_count == 1
        assert discovered["agn/agnes-3.0-flash"] == (512000, 65536)
        assert discovered["vendor/vllm-local"] == (131072, 16384)
        assert discovered["or/nested-model"] == (256000, 32768)

        res = resolve_model_context_window("agn/agnes-3.0-flash", base_url="https://gw.example.com/v1")
        assert res.window == 512000
        assert res.source == "gateway"
        assert res.is_authoritative is True
        assert resolve_model_output_limit("agn/agnes-3.0-flash", base_url="https://gw.example.com/v1") == 65536

        # Explicit config and runtime calibration take precedence over gateway /models.
        cfg_res = resolve_model_context_window(
            "agn/agnes-3.0-flash",
            model_config=ModelConfig(context_window=100_000),
            base_url="https://gw.example.com/v1",
        )
        assert cfg_res.window == 100_000
        assert cfg_res.source == "config"

        calibrate_model_context_window("agn/agnes-3.0-flash", 256_000, base_url="https://gw.example.com/v1")
        cal_res = resolve_model_context_window("agn/agnes-3.0-flash", base_url="https://gw.example.com/v1")
        assert cal_res.window == 256_000
        assert cal_res.source == "calibrated"

    def test_discover_gateway_models_negatively_caches_errors(self):
        import httpx

        from ankaloop.models_db import discover_gateway_models, is_custom_gateway_base_url

        assert is_custom_gateway_base_url("https://api.openai.com/v1") is False
        assert is_custom_gateway_base_url("https://api.anthropic.com") is False
        assert is_custom_gateway_base_url("https://inferences.moelove.info/v1") is True

        with patch("ankaloop.models_db.httpx.get", side_effect=httpx.ConnectError("down")) as mock_get:
            assert discover_gateway_models("https://down.example.com/v1") == {}
            assert discover_gateway_models("https://down.example.com/v1") == {}
        assert mock_get.call_count == 1
