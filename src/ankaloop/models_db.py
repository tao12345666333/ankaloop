"""Model database module for fetching and caching model information from models.dev."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

# Re-exported so existing ``models_db.*`` consumers keep working; compaction
# owns the single definitions of the fallback context/output defaults.
from .compaction import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_OUTPUT_LIMIT,
)
from .constants import CONFIG_DIR
from .user_agent import default_headers

logger = logging.getLogger(__name__)

# Default cache directory
CACHE_DIR = CONFIG_DIR / "cache"
MODELS_CACHE_FILE = CACHE_DIR / "models.json"
MODELS_DEV_API_URL = "https://models.dev/api.json"

# Cache TTL (7 days)
DEFAULT_CACHE_TTL_DAYS = 7

# In-memory cache of the parsed models.json keyed by (path, mtime_ns, size).
_PARSED_CACHE: tuple[tuple[Path, int, int], ModelsDatabase] | None = None

_CLOUD_REGION_PREFIX_RE = re.compile(r"^(?:us|eu|ap|global|apac|emea)\.", re.IGNORECASE)
_CLOUD_VENDOR_PREFIX_RE = re.compile(
    r"^(?:anthropic|openai|google|meta|amazon|deepseek|mistral|mistralai|cohere|xai|zai|moonshot|minimax|qwen)\.",
    re.IGNORECASE,
)
_BEDROCK_VERSION_SUFFIX_RE = re.compile(r"-v\d+(?::\d+)?$", re.IGNORECASE)
_VERSION_NUM_RE = re.compile(r"\d+")
_NON_CHAT_MARKERS = ("embedding", "tts", "-image", "-imagine", "-vision-ocr", "whisper", "moderation")


def normalize_model_id_candidates(model_name: str) -> list[str]:
    """Generate ordered normalized lookup candidates for a raw model ID.

    AI gateways frequently wrap upstream IDs with routing prefixes and variant
    suffixes, such as ``my-gw/openrouter/anthropic/claude-sonnet-5-5:thinking``,
    ``us.anthropic.claude-sonnet-5-5-v1:0``, or ``deepseek-v4-flash@team``.
    Returning candidates from most specific to most stripped lets lookups hit
    exact entries before falling back to stripped upstream IDs.
    """
    raw = model_name.strip()
    if not raw:
        return []

    seen: set[str] = set()
    candidates: list[str] = []

    def add(value: str) -> None:
        cleaned = value.strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            candidates.append(cleaned)

    def expand_variants(value: str) -> None:
        add(value)
        # Strip @group / @snapshot and :variant suffixes (e.g. :free, :thinking, -v1:0).
        base = value
        if "@" in base:
            base = base.split("@", 1)[0]
            add(base)
        if ":" in base:
            without_colon = base.split(":", 1)[0]
            add(without_colon)
            stripped_bedrock = _BEDROCK_VERSION_SUFFIX_RE.sub("", without_colon)
            add(stripped_bedrock)
        stripped_bedrock = _BEDROCK_VERSION_SUFFIX_RE.sub("", base)
        add(stripped_bedrock)

        # Strip cloud region / vendor dot-prefixes (e.g. us.anthropic.claude-...).
        for item in list(candidates):
            dot_stripped = _CLOUD_REGION_PREFIX_RE.sub("", item)
            dot_stripped = _CLOUD_VENDOR_PREFIX_RE.sub("", dot_stripped)
            add(dot_stripped)

    expand_variants(raw)

    # Progressively strip slash-delimited gateway prefixes from left to right.
    if "/" in raw:
        parts = [part for part in raw.split("/") if part]
        for idx in range(1, len(parts)):
            expand_variants("/".join(parts[idx:]))

    return candidates


def _versions_compatible(needle: str, haystack: str, match_pos: int) -> bool:
    """Prevent a versioned key from matching a different major/minor version."""
    key_version = _VERSION_NUM_RE.search(needle)
    if key_version is None:
        return True
    after_key = _VERSION_NUM_RE.match(haystack, match_pos + len(needle))
    return after_key is None or after_key.group() == key_version.group()


def _is_non_chat_model(model_id: str) -> bool:
    lower = model_id.lower()
    return any(marker in lower for marker in _NON_CHAT_MARKERS)


@dataclass
class ModelInfo:
    """Information about a single model."""

    id: str
    name: str
    family: str = ""
    provider_id: str = ""
    context_window: int = DEFAULT_CONTEXT_WINDOW
    output_limit: int = DEFAULT_OUTPUT_LIMIT
    tool_call: bool = False
    reasoning: bool = False
    attachment: bool = False
    knowledge: str = ""
    release_date: str = ""
    cost_input: float = 0.0
    cost_output: float = 0.0
    modalities_input: list[str] = field(default_factory=list)
    modalities_output: list[str] = field(default_factory=list)

    @classmethod
    def from_api_data(cls, model_id: str, data: dict[str, Any], provider_id: str) -> ModelInfo:
        """Create ModelInfo from models.dev API data."""
        limit = data.get("limit", {})
        cost = data.get("cost", {})
        modalities = data.get("modalities", {})

        return cls(
            id=model_id,
            name=data.get("name", model_id),
            family=data.get("family", ""),
            provider_id=provider_id,
            context_window=limit.get("context", DEFAULT_CONTEXT_WINDOW),
            output_limit=limit.get("output", DEFAULT_OUTPUT_LIMIT),
            tool_call=data.get("tool_call", False),
            reasoning=data.get("reasoning", False),
            attachment=data.get("attachment", False),
            knowledge=data.get("knowledge", ""),
            release_date=data.get("release_date", ""),
            cost_input=cost.get("input", 0.0),
            cost_output=cost.get("output", 0.0),
            modalities_input=modalities.get("input", []),
            modalities_output=modalities.get("output", []),
        )


@dataclass
class ProviderInfo:
    """Information about a model provider."""

    id: str
    name: str
    api_url: str = ""
    env_vars: list[str] = field(default_factory=list)
    doc_url: str = ""
    models: dict[str, ModelInfo] = field(default_factory=dict)

    @classmethod
    def from_api_data(cls, provider_id: str, data: dict[str, Any]) -> ProviderInfo:
        """Create ProviderInfo from models.dev API data."""
        models = {}
        for model_id, model_data in data.get("models", {}).items():
            models[model_id] = ModelInfo.from_api_data(model_id, model_data, provider_id)

        return cls(
            id=provider_id,
            name=data.get("name", provider_id),
            api_url=data.get("api", ""),
            env_vars=data.get("env", []),
            doc_url=data.get("doc", ""),
            models=models,
        )


@dataclass
class ModelsDatabase:
    """Database of models from models.dev."""

    providers: dict[str, ProviderInfo] = field(default_factory=dict)
    fetched_at: str = ""

    @classmethod
    def from_api_data(cls, data: dict[str, Any]) -> ModelsDatabase:
        """Create ModelsDatabase from models.dev API data."""
        providers = {}
        for provider_id, provider_data in data.items():
            providers[provider_id] = ProviderInfo.from_api_data(provider_id, provider_data)

        return cls(
            providers=providers,
            fetched_at=datetime.now(UTC).isoformat(),
        )

    def get_provider(self, provider_id: str) -> ProviderInfo | None:
        """Get a provider by ID."""
        return self.providers.get(provider_id)

    def get_model(self, provider_id: str, model_id: str) -> ModelInfo | None:
        """Get a model by provider and model ID."""
        provider = self.get_provider(provider_id)
        if provider:
            return provider.models.get(model_id)
        return None

    def get_context_window(self, provider_id: str, model_id: str) -> int:
        """Get the context window for a model."""
        model = self.get_model(provider_id, model_id)
        if model:
            return model.context_window
        return DEFAULT_CONTEXT_WINDOW

    def find_model_by_name(
        self,
        model_name: str,
        provider_id: str | None = None,
    ) -> tuple[ModelInfo | None, ProviderInfo | None]:
        """Find a model by name or ID across providers, normalizing gateway IDs.

        Returns (model_info, provider_info) or (None, None) if not found.
        """
        candidates = normalize_model_id_candidates(model_name)
        if not candidates:
            return None, None
        candidates_lower = [c.lower() for c in candidates]
        raw_non_chat = _is_non_chat_model(model_name)

        # Build prioritized provider list: explicit provider_id, then any
        # provider matching a prefix of model_name (longest provider ID first).
        priority_providers: list[ProviderInfo] = []
        seen_pids: set[str] = set()
        if provider_id and (p := self.providers.get(provider_id)) is not None:
            priority_providers.append(p)
            seen_pids.add(p.id)
        if "/" in model_name:
            lower_raw = model_name.lower()
            for pid in sorted(self.providers.keys(), key=len, reverse=True):
                if pid in seen_pids:
                    continue
                if lower_raw.startswith(pid.lower() + "/"):
                    priority_providers.append(self.providers[pid])
                    seen_pids.add(pid)
        ordered_providers = priority_providers + [p for pid, p in self.providers.items() if pid not in seen_pids]

        # 1. Exact ID or display-name match across normalized candidates.
        for candidate, candidate_lower in zip(candidates, candidates_lower, strict=True):
            for provider in ordered_providers:
                direct = provider.models.get(candidate)
                if direct is not None:
                    return direct, provider
                for model in provider.models.values():
                    if model.id.lower() == candidate_lower or model.name.lower() == candidate_lower:
                        return model, provider

        # 2. Bidirectional substring match, preferring the longest matching DB
        # model ID so gateway-prefixed IDs ("gw/openai/gpt-5.5-2026-05-13") and
        # short aliases both resolve accurately without cross-version collisions.
        best_match: tuple[int, int, ModelInfo, ProviderInfo] | None = None
        for p_rank, provider in enumerate(ordered_providers):
            for model in provider.models.values():
                if _is_non_chat_model(model.id) != raw_non_chat:
                    continue
                mid_lower = model.id.lower()
                if len(mid_lower) < 4:
                    continue
                for candidate_lower in candidates_lower:
                    pos = candidate_lower.find(mid_lower)
                    if pos >= 0 and _versions_compatible(mid_lower, candidate_lower, pos):
                        score = len(mid_lower)
                        if best_match is None or (score, -p_rank) > (best_match[0], best_match[1]):
                            best_match = (score, -p_rank, model, provider)
                        break
                    pos = mid_lower.find(candidate_lower)
                    if len(candidate_lower) >= 4 and pos >= 0 and _versions_compatible(candidate_lower, mid_lower, pos):
                        score = len(candidate_lower)
                        if best_match is None or (score, -p_rank) > (best_match[0], best_match[1]):
                            best_match = (score, -p_rank, model, provider)
                        break

        if best_match is not None:
            return best_match[2], best_match[3]

        return None, None

    def list_providers(self) -> list[str]:
        """List all provider IDs."""
        return sorted(self.providers.keys())

    def list_models(self, provider_id: str) -> list[str]:
        """List all model IDs for a provider."""
        provider = self.get_provider(provider_id)
        if provider:
            return sorted(provider.models.keys())
        return []

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        providers_dict = {}
        for pid, provider in self.providers.items():
            models_dict = {}
            for mid, model in provider.models.items():
                models_dict[mid] = {
                    "id": model.id,
                    "name": model.name,
                    "family": model.family,
                    "provider_id": model.provider_id,
                    "context_window": model.context_window,
                    "output_limit": model.output_limit,
                    "tool_call": model.tool_call,
                    "reasoning": model.reasoning,
                    "attachment": model.attachment,
                    "knowledge": model.knowledge,
                    "release_date": model.release_date,
                    "cost_input": model.cost_input,
                    "cost_output": model.cost_output,
                    "modalities_input": model.modalities_input,
                    "modalities_output": model.modalities_output,
                }
            providers_dict[pid] = {
                "id": provider.id,
                "name": provider.name,
                "api_url": provider.api_url,
                "env_vars": provider.env_vars,
                "doc_url": provider.doc_url,
                "models": models_dict,
            }
        return {
            "providers": providers_dict,
            "fetched_at": self.fetched_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelsDatabase:
        """Create from dictionary (loaded from cache)."""
        providers = {}
        for pid, pdata in data.get("providers", {}).items():
            models = {}
            for mid, mdata in pdata.get("models", {}).items():
                models[mid] = ModelInfo(
                    id=mdata.get("id", mid),
                    name=mdata.get("name", mid),
                    family=mdata.get("family", ""),
                    provider_id=mdata.get("provider_id", pid),
                    context_window=mdata.get("context_window", DEFAULT_CONTEXT_WINDOW),
                    output_limit=mdata.get("output_limit", DEFAULT_OUTPUT_LIMIT),
                    tool_call=mdata.get("tool_call", False),
                    reasoning=mdata.get("reasoning", False),
                    attachment=mdata.get("attachment", False),
                    knowledge=mdata.get("knowledge", ""),
                    release_date=mdata.get("release_date", ""),
                    cost_input=mdata.get("cost_input", 0.0),
                    cost_output=mdata.get("cost_output", 0.0),
                    modalities_input=mdata.get("modalities_input", []),
                    modalities_output=mdata.get("modalities_output", []),
                )
            providers[pid] = ProviderInfo(
                id=pdata.get("id", pid),
                name=pdata.get("name", pid),
                api_url=pdata.get("api_url", ""),
                env_vars=pdata.get("env_vars", []),
                doc_url=pdata.get("doc_url", ""),
                models=models,
            )
        return cls(
            providers=providers,
            fetched_at=data.get("fetched_at", ""),
        )


def fetch_models_from_api(timeout: float = 30.0) -> ModelsDatabase:
    """Fetch models data from models.dev API.

    Args:
        timeout: Request timeout in seconds

    Returns:
        ModelsDatabase with all providers and models

    Raises:
        httpx.HTTPError: If the request fails
    """
    logger.info(f"Fetching models from {MODELS_DEV_API_URL}")

    # Identify as AnkaLoop rather than as a bare "python-httpx/*" client.
    with httpx.Client(timeout=timeout, headers=default_headers()) as client:
        response = client.get(MODELS_DEV_API_URL)
        response.raise_for_status()
        data = response.json()

    db = ModelsDatabase.from_api_data(data)
    logger.info(f"Fetched {len(db.providers)} providers with models")

    return db


def save_models_cache(db: ModelsDatabase) -> Path:
    """Save models database to cache file.

    Args:
        db: ModelsDatabase to save

    Returns:
        Path to the cache file
    """
    global _PARSED_CACHE
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODELS_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(db.to_dict(), f, indent=2)

    _PARSED_CACHE = None
    logger.info(f"Saved models cache to {MODELS_CACHE_FILE}")
    return MODELS_CACHE_FILE


def load_models_cache() -> ModelsDatabase | None:
    """Load models database from cache file (with stat-keyed in-memory cache).

    Returns:
        ModelsDatabase if cache exists and is valid, None otherwise
    """
    global _PARSED_CACHE

    if not MODELS_CACHE_FILE.exists():
        logger.debug("Models cache file does not exist")
        return None

    try:
        stat = MODELS_CACHE_FILE.stat()
        cache_key = (MODELS_CACHE_FILE, stat.st_mtime_ns, stat.st_size)
        if _PARSED_CACHE is not None and _PARSED_CACHE[0] == cache_key:
            return _PARSED_CACHE[1]

        with open(MODELS_CACHE_FILE, encoding="utf-8") as f:
            data = json.load(f)

        db = ModelsDatabase.from_dict(data)
        _PARSED_CACHE = (cache_key, db)
        logger.debug(f"Loaded models cache from {MODELS_CACHE_FILE}")
        return db
    except Exception as e:
        logger.warning(f"Failed to load models cache: {e}")
        return None


def is_cache_valid(ttl_days: int = DEFAULT_CACHE_TTL_DAYS) -> bool:
    """Check if the cache is still valid.

    Args:
        ttl_days: Cache time-to-live in days

    Returns:
        True if cache exists and is not expired
    """
    db = load_models_cache()
    if not db or not db.fetched_at:
        return False

    try:
        fetched_at = datetime.fromisoformat(db.fetched_at)
        if fetched_at.tzinfo is None:
            fetched_at = fetched_at.replace(tzinfo=UTC)
        expiry = fetched_at + timedelta(days=ttl_days)
        return datetime.now(UTC) < expiry
    except Exception:
        return False


def get_models_database(
    force_refresh: bool = False,
    ttl_days: int = DEFAULT_CACHE_TTL_DAYS,
) -> ModelsDatabase | None:
    """Get the models database, using cache if available.

    Args:
        force_refresh: Force fetching from API even if cache is valid
        ttl_days: Cache time-to-live in days

    Returns:
        ModelsDatabase if available, None if fetch fails and no cache
    """
    # Try to use cache if valid
    if not force_refresh and is_cache_valid(ttl_days):
        db = load_models_cache()
        if db:
            return db

    # Try to fetch from API
    try:
        db = fetch_models_from_api()
        save_models_cache(db)
        return db
    except Exception as e:
        logger.warning(f"Failed to fetch models from API: {e}")

        # Fall back to cache (even if expired)
        db = load_models_cache()
        if db:
            logger.info("Using expired cache as fallback")
            return db

        return None


def has_models_cache() -> bool:
    """Check if models cache exists."""
    return MODELS_CACHE_FILE.exists()


def delete_models_cache() -> bool:
    """Delete the models cache file.

    Returns:
        True if cache was deleted, False if it didn't exist
    """
    global _PARSED_CACHE
    _PARSED_CACHE = None
    if MODELS_CACHE_FILE.exists():
        MODELS_CACHE_FILE.unlink()
        logger.info(f"Deleted models cache: {MODELS_CACHE_FILE}")
        return True
    return False


def lookup_context_window_from_database(
    model_name: str,
    provider_id: str | None = None,
) -> int | None:
    """Look up a model's context window from the cached models.dev database.

    Returns ``None`` when the cached database does not contain a match, so
    callers can distinguish authoritative DB entries from fallback guesses.
    """
    db = load_models_cache()
    if not db:
        return None

    if provider_id:
        model = db.get_model(provider_id, model_name)
        if model and model.context_window > 0:
            return model.context_window

    model, _ = db.find_model_by_name(model_name, provider_id=provider_id)
    if model and model.context_window > 0:
        return model.context_window

    return None


def get_context_window_from_database(
    model_name: str,
    provider_id: str | None = None,
) -> int:
    """Get context window for a model from the cached database or default fallback.

    Args:
        model_name: Model name or ID
        provider_id: Optional provider ID for more accurate lookup

    Returns:
        Context window size in tokens
    """
    db_window = lookup_context_window_from_database(model_name, provider_id=provider_id)
    if db_window is not None:
        return db_window

    logger.debug(f"Unknown model '{model_name}', using default context window")
    return DEFAULT_CONTEXT_WINDOW


def lookup_modalities_from_database(
    model_name: str,
    provider_id: str | None = None,
) -> list[str] | None:
    """Look up a model's declared input modalities from the cached database.

    Returns ``None`` when the cached database does not contain a match, so a
    missing entry stays distinguishable from a model declared text-only.
    """
    db = load_models_cache()
    if not db:
        return None

    if provider_id:
        model = db.get_model(provider_id, model_name)
        if model and model.modalities_input:
            return list(model.modalities_input)

    model, _ = db.find_model_by_name(model_name, provider_id=provider_id)
    if model and model.modalities_input:
        return list(model.modalities_input)

    return None


def resolve_model_supports_images(
    model_name: str,
    provider_id: str | None = None,
    model_config: Any | None = None,
) -> bool:
    """Decide whether images may be sent to ``model_name``.

    Precedence mirrors ``resolve_model_context_window``: an explicit
    ``model_config.supports_images`` override wins, then the models.dev
    database's declared input modalities. A model the database does not know
    defaults to text-only, so an image becomes a placeholder instead of a
    provider 400 that would poison every later request in the session.
    """
    explicit = getattr(model_config, "supports_images", None) if model_config is not None else None
    if explicit is not None:
        return bool(explicit)
    modalities = lookup_modalities_from_database(model_name, provider_id=provider_id)
    if modalities:
        return "image" in {str(item).strip().lower() for item in modalities}
    return False


def lookup_output_limit_from_database(
    model_name: str,
    provider_id: str | None = None,
) -> int | None:
    """Look up the maximum output size for a model without applying a fallback.

    Returns ``None`` when the cached database does not know the model, so
    callers can distinguish "no data" from a real limit.
    """
    db = load_models_cache()

    if db:
        if provider_id:
            model = db.get_model(provider_id, model_name)
            if model and model.output_limit > 0:
                return model.output_limit

        model, _ = db.find_model_by_name(model_name, provider_id=provider_id)
        if model and model.output_limit > 0:
            return model.output_limit

    return None


# Cache of base URLs recently probed via `/models`: normalized_url -> monotonic timestamp.
_GATEWAY_PROBE_LOCK = threading.Lock()
_GATEWAY_PROBED_AT: dict[str, float] = {}
_GATEWAY_PROBE_TTL_SECONDS = 600.0
_OFFICIAL_NON_GATEWAY_HOSTS = frozenset({"api.openai.com", "api.anthropic.com"})


def _positive_int(value: Any) -> int | None:
    """Return ``int(value)`` when it is a positive integer (ignoring bools)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and value > 0:
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        parsed = int(value.strip())
        return parsed if parsed > 0 else None
    return None


def _extract_gateway_entry_limits(entry: dict[str, Any]) -> tuple[int | None, int | None]:
    """Extract ``(context_window, output_limit)`` from one OpenAI-compatible ``/models`` item."""
    raw_limit = entry.get("limit")
    limit_obj: dict[str, Any] = raw_limit if isinstance(raw_limit, dict) else {}
    raw_top_provider = entry.get("top_provider")
    top_provider: dict[str, Any] = raw_top_provider if isinstance(raw_top_provider, dict) else {}

    context_candidates = (
        entry.get("context_window"),
        entry.get("context_length"),
        entry.get("max_model_len"),
        entry.get("max_input_tokens"),
        entry.get("input_token_limit"),
        limit_obj.get("context"),
        top_provider.get("context_length"),
    )
    output_candidates = (
        entry.get("max_output_tokens"),
        entry.get("max_completion_tokens"),
        entry.get("output_token_limit"),
        limit_obj.get("output"),
        top_provider.get("max_completion_tokens"),
    )
    context_window = next((v for c in context_candidates if (v := _positive_int(c)) is not None), None)
    output_limit = next((v for c in output_candidates if (v := _positive_int(c)) is not None), None)
    return context_window, output_limit


def _parse_gateway_models_payload(payload: Any) -> dict[str, tuple[int | None, int | None]]:
    """Parse ``{id: (context_window, output_limit)}`` from a ``/models`` JSON payload."""
    if isinstance(payload, dict):
        raw_items = payload.get("data")
        if not isinstance(raw_items, list):
            raw_items = payload.get("models")
    elif isinstance(payload, list):
        raw_items = payload
    else:
        return {}

    if not isinstance(raw_items, list):
        return {}

    parsed: dict[str, tuple[int | None, int | None]] = {}
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id") or item.get("model") or item.get("name")
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        ctx, out = _extract_gateway_entry_limits(item)
        if ctx is not None or out is not None:
            parsed[model_id.strip()] = (ctx, out)
    return parsed


def is_custom_gateway_base_url(base_url: str | None) -> bool:
    """Return True when ``base_url`` points to a custom/gateway endpoint worth probing."""
    if not base_url or not isinstance(base_url, str):
        return False
    from urllib.parse import urlparse

    parsed = urlparse(base_url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False
    host = (parsed.hostname or "").lower()
    return bool(host) and host not in _OFFICIAL_NON_GATEWAY_HOSTS


def clear_gateway_probe_cache() -> None:
    """Clear per-base_url gateway probe timestamps (primarily for tests)."""
    with _GATEWAY_PROBE_LOCK:
        _GATEWAY_PROBED_AT.clear()


def discover_gateway_models(
    base_url: str,
    *,
    api_key: str | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout: float = 2.5,
    force: bool = False,
) -> dict[str, tuple[int | None, int | None]]:
    """Probe an OpenAI-compatible gateway's ``/models`` endpoint and cache limits.

    Best-effort and silent on failure: gateways that do not expose ``/models``
    or omit context-window fields are negatively cached for
    ``_GATEWAY_PROBE_TTL_SECONDS`` so repeated turns do not pay extra latency.
    """
    if not base_url or not isinstance(base_url, str):
        return {}
    norm_url = base_url.strip().rstrip("/")
    if not norm_url:
        return {}

    now = time.monotonic()
    if not force:
        with _GATEWAY_PROBE_LOCK:
            last_probe = _GATEWAY_PROBED_AT.get(norm_url)
            if last_probe is not None and (now - last_probe) < _GATEWAY_PROBE_TTL_SECONDS:
                return {}

    # Mark probe attempt before the HTTP call so concurrent turns don't stampede.
    with _GATEWAY_PROBE_LOCK:
        _GATEWAY_PROBED_AT[norm_url] = now

    models_url = f"{norm_url}/models"
    headers = default_headers(extra_headers)
    if api_key and not any(k.lower() == "authorization" for k in headers):
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        response = httpx.get(models_url, headers=headers, timeout=timeout, follow_redirects=True)
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        logger.debug("Gateway /models discovery skipped for %s: %s", norm_url, exc)
        return {}

    discovered = _parse_gateway_models_payload(payload)
    if discovered:
        from .compaction import register_gateway_model_metadata

        for model_id, (ctx, out) in discovered.items():
            register_gateway_model_metadata(
                norm_url,
                model_id,
                context_window=ctx,
                output_limit=out,
            )
        logger.info(
            "Discovered context/output metadata for %d model(s) from gateway %s",
            len(discovered),
            norm_url,
        )
    return discovered


def get_output_limit_from_database(
    model_name: str,
    provider_id: str | None = None,
) -> int:
    """Get the maximum output size for a model from the cached model database."""
    limit = lookup_output_limit_from_database(model_name, provider_id)
    if limit is not None:
        return limit
    return DEFAULT_OUTPUT_LIMIT
