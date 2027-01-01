"""Typed environment configuration loader for SAM."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from sam.core.i18n import normalize_lang
from sam.core.openai_compat_client import DEFAULT_PROVIDER_URLS


@dataclass(frozen=True)
class ProviderConfig:
    """Configuration for an optional OpenAI-compatible LLM provider."""

    name: str
    api_key: str
    base_url: str


@dataclass(frozen=True)
class ModelTierConfig:
    """Model name, fallback chain, and free-tier rate limits for a single tier."""

    tier: str
    model: str
    rpm_limit: int
    tpm_limit: int
    rpd_limit: int
    fallback_models: tuple[str, ...] = ()

    def all_models(self) -> tuple[str, ...]:
        """Return ordered unique model chain starting with the primary model."""
        ordered: list[str] = []
        for candidate in (self.model, *self.fallback_models):
            cleaned = candidate.strip()
            if cleaned and cleaned not in ordered:
                ordered.append(cleaned)
        return tuple(ordered)


@dataclass(frozen=True)
class Settings:
    """Global runtime settings loaded from environment variables."""

    gemini_api_key: str
    gemini_api_base_url: str
    brain: ModelTierConfig
    hands: ModelTierConfig
    http_timeout_seconds: float
    max_retry_attempts: int
    cache_enabled: bool
    cache_ttl_hours: int
    approval_call_threshold: int
    db_path: Path
    log_level: str
    quota_reset_tz: str
    embedding_enabled: bool = True
    embedding_model: str = "gemini-embedding-2"
    embedding_dim: int = 768
    embedding_rpm_limit: int = 80
    embedding_rpd_limit: int = 900
    critic_enabled: bool = True
    critic_min_score: float = 0.6
    providers: tuple[ProviderConfig, ...] = ()
    build_model_tier: str = "brain"
    build_default_mode: str = "safe"
    build_max_steps: int = 8
    build_workspace_dir: Path = Path("workspace")
    termux_notify_enabled: bool = True
    lang: str = "en"
    web_token: str = ""
    theme: str = "amber"
    zero_llm_curate: bool = False

    def get_provider(self, name: str) -> ProviderConfig | None:
        key = name.strip().lower()
        for provider in self.providers:
            if provider.name == key:
                return provider
        return None

    def get_tier(self, tier: str) -> ModelTierConfig:
        """Return configuration for the requested tier ('brain' or 'hands')."""
        normalized = tier.strip().lower()
        if normalized == "brain":
            return self.brain
        if normalized == "hands":
            return self.hands
        raise ValueError(f"Unknown model tier '{tier}'. Expected 'brain' or 'hands'.")


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int, name: str) -> int:
    if value is None or value.strip() == "":
        return default
    try:
        return int(value.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {value!r}") from exc


def _parse_float(value: str | None, default: float, name: str) -> float:
    if value is None or value.strip() == "":
        return default
    try:
        return float(value.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid float for {name}: {value!r}") from exc


def _parse_model_list(value: str | None, primary_model: str) -> tuple[str, ...]:
    if not value:
        return ()
    result: list[str] = []
    for item in value.split(","):
        cleaned = item.strip()
        if cleaned and cleaned != primary_model and cleaned not in result:
            result.append(cleaned)
    return tuple(result)


def load_settings(
    env_path: str | Path | None = None,
    *,
    require_api_key: bool = True,
) -> Settings:
    """Load settings from `.env` (if present) and process environment."""
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)

    raw_gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    api_key = "" if raw_gemini_key == "your_gemini_api_key_here" else raw_gemini_key

    base_url = os.getenv(
        "GEMINI_API_BASE_URL",
        "https://generativelanguage.googleapis.com/v1beta",
    ).strip().rstrip("/")

    brain_model = os.getenv("GEMINI_MODEL_BRAIN", "").strip()
    hands_model = os.getenv("GEMINI_MODEL_HANDS", "").strip()
    brain = ModelTierConfig(
        tier="brain",
        model=brain_model,
        rpm_limit=_parse_int(os.getenv("BRAIN_RPM_LIMIT"), 12, "BRAIN_RPM_LIMIT"),
        tpm_limit=_parse_int(os.getenv("BRAIN_TPM_LIMIT"), 200000, "BRAIN_TPM_LIMIT"),
        rpd_limit=_parse_int(os.getenv("BRAIN_RPD_LIMIT"), 450, "BRAIN_RPD_LIMIT"),
        fallback_models=_parse_model_list(os.getenv("BRAIN_FALLBACK_MODELS"), brain_model),
    )
    hands = ModelTierConfig(
        tier="hands",
        model=hands_model,
        rpm_limit=_parse_int(os.getenv("HANDS_RPM_LIMIT"), 20, "HANDS_RPM_LIMIT"),
        tpm_limit=_parse_int(os.getenv("HANDS_TPM_LIMIT"), 12000, "HANDS_TPM_LIMIT"),
        rpd_limit=_parse_int(os.getenv("HANDS_RPD_LIMIT"), 10000, "HANDS_RPD_LIMIT"),
        fallback_models=_parse_model_list(os.getenv("HANDS_FALLBACK_MODELS"), hands_model),
    )

    if require_api_key and (not brain.model or not hands.model):
        raise ValueError(
            "GEMINI_MODEL_BRAIN and GEMINI_MODEL_HANDS must be configured in .env."
        )

    providers: list[ProviderConfig] = []
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        providers.append(
            ProviderConfig(
                name="groq",
                api_key=groq_key,
                base_url=os.getenv("GROQ_API_BASE_URL", DEFAULT_PROVIDER_URLS["groq"]).strip().rstrip("/"),
            )
        )
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if openrouter_key:
        providers.append(
            ProviderConfig(
                name="openrouter",
                api_key=openrouter_key,
                base_url=os.getenv("OPENROUTER_API_BASE_URL", DEFAULT_PROVIDER_URLS["openrouter"]).strip().rstrip("/"),
            )
        )
    compat_url = os.getenv("OPENAI_COMPAT_BASE_URL", "").strip().rstrip("/")
    compat_key = os.getenv("OPENAI_COMPAT_API_KEY", "").strip()
    if compat_url:
        providers.append(
            ProviderConfig(
                name="openai",
                api_key=compat_key,
                base_url=compat_url,
            )
        )
    ollama_url = os.getenv("OLLAMA_BASE_URL", "").strip().rstrip("/")
    uses_ollama = any(
        m.lower().startswith("ollama:")
        for m in (*brain.all_models(), *hands.all_models())
    )
    if ollama_url or uses_ollama:
        providers.append(
            ProviderConfig(
                name="ollama",
                api_key=os.getenv("OLLAMA_API_KEY", "").strip(),
                base_url=ollama_url or DEFAULT_PROVIDER_URLS["ollama"],
            )
        )

    has_alt_provider = any(p.api_key or p.name == "ollama" for p in providers)
    if require_api_key and not (api_key or has_alt_provider):
        raise ValueError(
            "No LLM API key configured. Set GEMINI_API_KEY (or GROQ_API_KEY / "
            "OPENROUTER_API_KEY / OPENAI_COMPAT_BASE_URL / ollama: model) in your .env file."
        )

    return Settings(
        gemini_api_key=api_key,
        gemini_api_base_url=base_url,
        brain=brain,
        hands=hands,
        http_timeout_seconds=_parse_float(
            os.getenv("HTTP_TIMEOUT_SECONDS"), 45.0, "HTTP_TIMEOUT_SECONDS"
        ),
        max_retry_attempts=_parse_int(
            os.getenv("MAX_RETRY_ATTEMPTS"), 4, "MAX_RETRY_ATTEMPTS"
        ),
        cache_enabled=_parse_bool(os.getenv("CACHE_ENABLED"), True),
        cache_ttl_hours=_parse_int(
            os.getenv("CACHE_TTL_HOURS"), 168, "CACHE_TTL_HOURS"
        ),
        approval_call_threshold=_parse_int(
            os.getenv("APPROVAL_CALL_THRESHOLD"), 5, "APPROVAL_CALL_THRESHOLD"
        ),
        db_path=Path(os.getenv("SAM_DB_PATH", "data/sam.db").strip()),
        log_level=os.getenv("SAM_LOG_LEVEL", "INFO").strip().upper(),
        quota_reset_tz=os.getenv("SAM_QUOTA_RESET_TZ", "America/Los_Angeles").strip(),
        embedding_enabled=_parse_bool(os.getenv("EMBEDDING_ENABLED"), True),
        embedding_model=os.getenv("EMBEDDING_MODEL", "gemini-embedding-2").strip() or "gemini-embedding-2",
        embedding_dim=_parse_int(os.getenv("EMBEDDING_DIM"), 768, "EMBEDDING_DIM"),
        embedding_rpm_limit=_parse_int(os.getenv("EMBEDDING_RPM_LIMIT"), 80, "EMBEDDING_RPM_LIMIT"),
        embedding_rpd_limit=_parse_int(os.getenv("EMBEDDING_RPD_LIMIT"), 900, "EMBEDDING_RPD_LIMIT"),
        critic_enabled=_parse_bool(os.getenv("CRITIC_ENABLED"), True),
        critic_min_score=_parse_float(os.getenv("CRITIC_MIN_SCORE"), 0.6, "CRITIC_MIN_SCORE"),
        providers=tuple(providers),
        build_model_tier=(
            os.getenv("BUILD_MODEL_TIER", "brain").strip().lower()
            if os.getenv("BUILD_MODEL_TIER", "brain").strip().lower() in {"brain", "hands"}
            else "brain"
        ),
        build_default_mode=(
            os.getenv("BUILD_DEFAULT_MODE", "safe").strip().lower()
            if os.getenv("BUILD_DEFAULT_MODE", "safe").strip().lower() in {"plan", "safe", "auto-edit"}
            else "safe"
        ),
        build_max_steps=max(1, _parse_int(os.getenv("BUILD_MAX_STEPS"), 8, "BUILD_MAX_STEPS")),
        build_workspace_dir=Path(os.getenv("BUILD_WORKSPACE_DIR", "workspace").strip() or "workspace"),
        termux_notify_enabled=_parse_bool(os.getenv("TERMUX_NOTIFY"), True),
        lang=normalize_lang(os.getenv("SAM_LANG", "en")),
        web_token=os.getenv("SAM_WEB_TOKEN", "").strip(),
        theme=(
            os.getenv("SAM_THEME", "amber").strip().lower()
            if os.getenv("SAM_THEME", "amber").strip().lower() in {"amber", "sage", "system"}
            else "amber"
        ),
        zero_llm_curate=_parse_bool(os.getenv("SAM_ZERO_LLM_CURATE"), False),
    )
