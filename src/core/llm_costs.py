"""Helpers for LLM usage and provider-reported cost accounting."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable, Mapping
from decimal import Decimal, InvalidOperation
from typing import Any, Optional
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request


USD_CURRENCY = "USD"
MILLION = Decimal("1000000")
DEFAULT_INPUT_PRICE_PER_1M_USD = Decimal("0.25")
DEFAULT_CACHED_INPUT_PRICE_PER_1M_USD = Decimal("0.025")
DEFAULT_OUTPUT_PRICE_PER_1M_USD = Decimal("2.00")


# Preços por modelo (USD por 1M tokens) para ESTIMAR custo quando o provider
# (OpenRouter) não reporta `cost` na resposta E o lookup de generation não
# resolve. gpt-5-mini foi derivado do baseline gwt (bate exato).
# ATENÇÃO: modelos de reasoning (ex.: minimax-m2.5) faturam tokens de raciocínio
# que NÃO aparecem em completion_tokens — para esses, o custo REAL só vem do
# provider (defina OPENROUTER_API_KEY p/ o generation lookup); a estimativa por
# tokens visíveis SUBESTIMA. Adicione preços aqui apenas se aceitar a estimativa.
MODEL_PRICES: dict[str, dict[str, float]] = {
    "openai/gpt-5-mini": {"in": 0.25, "cached_in": 0.025, "out": 2.00},
}


def _price_for_model(model: Optional[str]) -> Optional[dict[str, float]]:
    name = (model or "").strip()
    if not name:
        return None
    if name in MODEL_PRICES:
        return MODEL_PRICES[name]
    tail = name.split("/")[-1]
    for key, price in MODEL_PRICES.items():
        if tail and tail == key.split("/")[-1]:
            return price
    return None


def _decimal_env(name: str) -> Optional[Decimal]:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return None
    return _to_decimal(value)


def _price_env_is_set() -> bool:
    return any(
        os.getenv(name) not in (None, "")
        for name in (
            "PRICE_INPUT_PER_1M_USD",
            "PRICE_CACHED_INPUT_PER_1M_USD",
            "PRICE_OUTPUT_PER_1M_USD",
        )
    )


def _pricing_for_usage(usage: Mapping[str, Any]) -> Optional[dict[str, Decimal]]:
    model_price = _price_for_model(usage.get("model"))
    if not model_price and not _price_env_is_set():
        return None

    input_price = (
        _decimal_env("PRICE_INPUT_PER_1M_USD")
        or _to_decimal((model_price or {}).get("in"))
        or DEFAULT_INPUT_PRICE_PER_1M_USD
    )
    cached_input_price = (
        _decimal_env("PRICE_CACHED_INPUT_PER_1M_USD")
        or _to_decimal((model_price or {}).get("cached_in"))
        or DEFAULT_CACHED_INPUT_PRICE_PER_1M_USD
    )
    output_price = (
        _decimal_env("PRICE_OUTPUT_PER_1M_USD")
        or _to_decimal((model_price or {}).get("out"))
        or DEFAULT_OUTPUT_PRICE_PER_1M_USD
    )
    return {
        "input_per_1m_usd": input_price,
        "cached_input_per_1m_usd": cached_input_price,
        "output_per_1m_usd": output_price,
    }


def _token_cost(tokens: int, price_per_1m_usd: Decimal) -> Decimal:
    return Decimal(max(0, int(tokens or 0))) * price_per_1m_usd / MILLION


def _calculate_cost_breakdown(usage: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    pricing = _pricing_for_usage(usage)
    if not pricing:
        return None

    input_tokens = int(
        usage.get("native_prompt_tokens")
        or usage.get("native_input_tokens")
        or usage.get("prompt_tokens")
        or usage.get("input_tokens")
        or 0
    )
    output_tokens = int(
        usage.get("native_completion_tokens")
        or usage.get("native_output_tokens")
        or usage.get("completion_tokens")
        or usage.get("output_tokens")
        or 0
    )
    cached_input_tokens = min(
        int(
            usage.get("native_cached_input_tokens")
            or usage.get("native_cached_tokens")
            or usage.get("cached_tokens")
            or usage.get("cached_input_tokens")
            or 0
        ),
        input_tokens,
    )
    standard_input_tokens = max(0, input_tokens - cached_input_tokens)

    input_cost = _token_cost(standard_input_tokens, pricing["input_per_1m_usd"])
    cached_input_cost = _token_cost(
        cached_input_tokens,
        pricing["cached_input_per_1m_usd"],
    )
    output_cost = _token_cost(output_tokens, pricing["output_per_1m_usd"])
    total = input_cost + cached_input_cost + output_cost

    return {
        "input_cost_usd": float(input_cost),
        "cached_input_cost_usd": float(cached_input_cost),
        "total_input_cost_usd": float(input_cost + cached_input_cost),
        "output_cost_usd": float(output_cost),
        "estimated_total_cost_usd": float(total),
        "pricing_usd_per_1m_tokens": {
            "input": float(pricing["input_per_1m_usd"]),
            "cached_input": float(pricing["cached_input_per_1m_usd"]),
            "output": float(pricing["output_per_1m_usd"]),
        },
    }


def _cost_estimate_enabled() -> bool:
    """Token-price cost is ON by default and can be disabled for audits.

    OpenRouter/LangChain reliably reports input/output token counts on each
    AIMessage, while provider total cost is not always present. Estimating by
    input, cached input and output keeps pipeline summaries usable without
    making cached tokens look 10x more expensive than they are.
    """
    flag = os.getenv("BRINAI_COST_ESTIMATE", "").strip().lower()
    return flag not in {"0", "false", "no", "off"}


def enrich_usage_costs(usage: Mapping[str, Any]) -> dict[str, Any]:
    """Add input/output cost breakdown and default token-price cost when needed."""
    if not usage:
        return {}

    enriched = dict(usage)
    if not int(enriched.get("prompt_tokens") or 0):
        enriched["prompt_tokens"] = int(enriched.get("input_tokens") or 0)
    if not int(enriched.get("completion_tokens") or 0):
        enriched["completion_tokens"] = int(enriched.get("output_tokens") or 0)
    enriched.setdefault("input_tokens", int(enriched.get("prompt_tokens") or 0))
    enriched.setdefault("output_tokens", int(enriched.get("completion_tokens") or 0))
    if not int(enriched.get("total_tokens") or 0):
        enriched["total_tokens"] = int(enriched.get("input_tokens") or 0) + int(
            enriched.get("output_tokens") or 0
        )
    if not int(enriched.get("cached_tokens") or 0):
        enriched["cached_tokens"] = int(enriched.get("cached_input_tokens") or 0)
    enriched.setdefault("cached_input_tokens", int(enriched.get("cached_tokens") or 0))
    enriched.setdefault(
        "native_input_tokens",
        int(enriched.get("native_prompt_tokens") or enriched.get("input_tokens") or 0),
    )
    enriched.setdefault(
        "native_output_tokens",
        int(enriched.get("native_completion_tokens") or enriched.get("output_tokens") or 0),
    )
    enriched.setdefault(
        "native_cached_input_tokens",
        int(enriched.get("native_cached_tokens") or enriched.get("cached_input_tokens") or 0),
    )
    if not int(enriched.get("reasoning_tokens") or 0):
        enriched["reasoning_tokens"] = int(enriched.get("reasoning_output_tokens") or 0)
    enriched.setdefault(
        "reasoning_output_tokens",
        int(enriched.get("reasoning_tokens") or 0),
    )
    enriched.setdefault(
        "native_reasoning_output_tokens",
        int(
            enriched.get("native_reasoning_tokens")
            or enriched.get("reasoning_output_tokens")
            or 0
        ),
    )

    breakdown = _calculate_cost_breakdown(enriched)
    if breakdown:
        for key, value in breakdown.items():
            if key not in enriched or enriched.get(key) in (None, "", 0, 0.0, {}):
                enriched[key] = value
        if (
            _cost_estimate_enabled()
            and not enriched.get("cost_available")
            and float(enriched.get("cost_usd") or 0.0) <= 0.0
            and float(breakdown.get("estimated_total_cost_usd") or 0.0) > 0.0
        ):
            enriched["cost_usd"] = breakdown["estimated_total_cost_usd"]
            enriched["cost_available"] = True
            enriched["cost_estimated"] = True
            enriched["cost_source"] = "price_table_estimate"
        else:
            enriched.setdefault("cost_estimated", False)
    else:
        enriched.setdefault("cost_estimated", False)

    return enriched


def _compact(value: Any, *, max_items: int = 40) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, Mapping):
        compacted = {}
        for key, item in list(value.items())[:max_items]:
            compacted[str(key)] = _compact(item, max_items=max_items)
        return compacted
    if isinstance(value, list):
        return [_compact(item, max_items=max_items) for item in value[:max_items]]
    return str(value)


def _to_mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump()
            if isinstance(dumped, Mapping):
                return dict(dumped)
        except Exception:
            pass
    as_dict = getattr(value, "dict", None)
    if callable(as_dict):
        try:
            dumped = as_dict()
            if isinstance(dumped, Mapping):
                return dict(dumped)
        except Exception:
            pass
    return {}


def _get(value: Any, key: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(key)
    return getattr(value, key, None)


def _get_path(value: Any, *path: str) -> Any:
    current = value
    for key in path:
        if current is None:
            return None
        current = _get(current, key)
    return current


def _first_text(*values: Any) -> Optional[str]:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return None


def _to_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return None


def _to_decimal(value: Any) -> Optional[Decimal]:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return Decimal(int(value))
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _first_int(*values: Any, default: int = 0) -> int:
    for value in values:
        parsed = _to_int(value)
        if parsed is not None:
            return parsed
    return default


def _first_decimal_with_source(*pairs: tuple[Any, str]) -> tuple[Optional[Decimal], Optional[str]]:
    for value, source in pairs:
        parsed = _to_decimal(value)
        if parsed is not None:
            return parsed, source
    return None, None


def _usage_candidates(response: Any) -> list[tuple[str, dict[str, Any]]]:
    response_map = _to_mapping(response)
    response_metadata = _to_mapping(_get(response, "response_metadata"))
    additional_kwargs = _to_mapping(_get(response, "additional_kwargs"))
    usage_metadata = _to_mapping(_get(response, "usage_metadata"))

    candidates: list[tuple[str, dict[str, Any]]] = []
    raw_candidates = [
        ("response.usage_metadata", usage_metadata),
        ("response.usage", _get(response, "usage")),
        ("response.token_usage", _get(response, "token_usage")),
        ("response_metadata.usage", response_metadata.get("usage")),
        ("response_metadata.token_usage", response_metadata.get("token_usage")),
        ("response_metadata.usage_metadata", response_metadata.get("usage_metadata")),
        ("additional_kwargs.usage", additional_kwargs.get("usage")),
        ("additional_kwargs.token_usage", additional_kwargs.get("token_usage")),
        ("top_level", response_map),
    ]
    for source, raw in raw_candidates:
        mapping = _to_mapping(raw)
        if mapping:
            candidates.append((source, mapping))
    return candidates


def _first_usage_mapping(response: Any) -> tuple[Optional[str], dict[str, Any]]:
    for source, usage in _usage_candidates(response):
        if any(
            key in usage
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "tokens_prompt",
                "tokens_completion",
                "cost",
                "total_cost",
            )
        ):
            return source, usage
    return None, {}


def _extract_cost(response: Any, usage_source: Optional[str], usage: Mapping[str, Any]) -> tuple[Optional[Decimal], Optional[str]]:
    response_metadata = _to_mapping(_get(response, "response_metadata"))
    additional_kwargs = _to_mapping(_get(response, "additional_kwargs"))
    response_map = _to_mapping(response)
    usage_prefix = usage_source or "usage"

    return _first_decimal_with_source(
        (usage.get("cost"), f"{usage_prefix}.cost"),
        (usage.get("total_cost"), f"{usage_prefix}.total_cost"),
        (usage.get("cost_usd"), f"{usage_prefix}.cost_usd"),
        (usage.get("estimated_cost"), f"{usage_prefix}.estimated_cost"),
        (response_metadata.get("cost"), "response_metadata.cost"),
        (response_metadata.get("total_cost"), "response_metadata.total_cost"),
        (_get_path(response_metadata, "usage", "cost"), "response_metadata.usage.cost"),
        (_get_path(response_metadata, "usage", "total_cost"), "response_metadata.usage.total_cost"),
        (_get_path(response_metadata, "token_usage", "cost"), "response_metadata.token_usage.cost"),
        (_get_path(response_metadata, "token_usage", "total_cost"), "response_metadata.token_usage.total_cost"),
        (additional_kwargs.get("cost"), "additional_kwargs.cost"),
        (_get_path(additional_kwargs, "usage", "cost"), "additional_kwargs.usage.cost"),
        (response_map.get("cost"), "top_level.cost"),
        (response_map.get("total_cost"), "top_level.total_cost"),
    )


def _extract_cost_details(response: Any, usage: Mapping[str, Any]) -> dict[str, Any]:
    response_metadata = _to_mapping(_get(response, "response_metadata"))
    additional_kwargs = _to_mapping(_get(response, "additional_kwargs"))
    details = (
        usage.get("cost_details")
        or _get_path(response_metadata, "usage", "cost_details")
        or _get_path(response_metadata, "token_usage", "cost_details")
        or _get_path(additional_kwargs, "usage", "cost_details")
        or response_metadata.get("cost_details")
    )
    return _to_mapping(details)


def extract_llm_usage_metadata(
    response: Any,
    *,
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
) -> dict[str, Any]:
    """Normalize token and cost metadata from LangChain/OpenRouter responses."""
    usage_source, usage = _first_usage_mapping(response)
    if not usage:
        usage_source = None

    response_metadata = _to_mapping(_get(response, "response_metadata"))
    additional_kwargs = _to_mapping(_get(response, "additional_kwargs"))
    response_map = _to_mapping(response)

    prompt_details = _to_mapping(usage.get("prompt_tokens_details") or usage.get("input_token_details"))
    completion_details = _to_mapping(
        usage.get("completion_tokens_details") or usage.get("output_token_details")
    )

    prompt_tokens = _first_int(
        usage.get("prompt_tokens"),
        usage.get("input_tokens"),
        usage.get("tokens_prompt"),
        response_metadata.get("prompt_tokens"),
        response_metadata.get("tokens_prompt"),
    )
    completion_tokens = _first_int(
        usage.get("completion_tokens"),
        usage.get("output_tokens"),
        usage.get("tokens_completion"),
        response_metadata.get("completion_tokens"),
        response_metadata.get("tokens_completion"),
    )
    total_tokens = _first_int(
        usage.get("total_tokens"),
        usage.get("tokens_total"),
        response_metadata.get("total_tokens"),
        response_metadata.get("tokens_total"),
        default=prompt_tokens + completion_tokens,
    )
    cached_tokens = _first_int(
        prompt_details.get("cached_tokens"),
        prompt_details.get("cache_read"),
        usage.get("cached_tokens"),
        usage.get("cache_read_input_tokens"),
        usage.get("native_tokens_cached"),
    )
    cache_creation_input_tokens = _first_int(
        prompt_details.get("cache_creation"),
        prompt_details.get("cache_creation_input_tokens"),
        usage.get("cache_creation_input_tokens"),
    )
    reasoning_tokens = _first_int(
        completion_details.get("reasoning_tokens"),
        completion_details.get("reasoning"),
        usage.get("reasoning_tokens"),
        usage.get("native_tokens_reasoning"),
    )
    native_prompt_tokens = _first_int(
        usage.get("native_tokens_prompt"),
        response_metadata.get("native_tokens_prompt"),
        default=prompt_tokens,
    )
    native_completion_tokens = _first_int(
        usage.get("native_tokens_completion"),
        response_metadata.get("native_tokens_completion"),
        default=completion_tokens,
    )
    native_cached_tokens = _first_int(
        usage.get("native_tokens_cached"),
        response_metadata.get("native_tokens_cached"),
        default=cached_tokens,
    )
    native_reasoning_tokens = _first_int(
        usage.get("native_tokens_reasoning"),
        response_metadata.get("native_tokens_reasoning"),
        default=reasoning_tokens,
    )

    cost_decimal, cost_source = _extract_cost(response, usage_source, usage)
    cost_details = _extract_cost_details(response, usage)
    cost_usd = float(cost_decimal) if cost_decimal is not None else 0.0

    generation_id = _first_text(
        response_map.get("generation_id"),
        response_metadata.get("generation_id"),
        _get_path(response_metadata, "generation", "id"),
        response_metadata.get("id"),
        response_map.get("id"),
        _get(response, "id"),
    )
    request_id = _first_text(
        response_metadata.get("request_id"),
        response_metadata.get("x-request-id"),
        additional_kwargs.get("request_id"),
        response_map.get("request_id"),
    )
    model = _first_text(
        response_metadata.get("model"),
        response_metadata.get("model_name"),
        usage.get("model"),
        response_map.get("model"),
        _get(response, "model_name"),
        _get(response, "model"),
        model_name,
    )
    finish_reason = _first_text(
        response_metadata.get("finish_reason"),
        response_metadata.get("stop_reason"),
        response_map.get("finish_reason"),
    )

    has_usage = bool(
        usage
        or prompt_tokens
        or completion_tokens
        or total_tokens
        or cost_decimal is not None
        or ((provider or "").lower() == "openrouter" and generation_id)
    )
    if not has_usage:
        return {}

    return enrich_usage_costs({
        "provider": provider,
        "model": model,
        "generation_id": generation_id,
        "request_id": request_id,
        "finish_reason": finish_reason,
        "usage_source": usage_source,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cached_tokens": cached_tokens,
        "cache_creation_input_tokens": cache_creation_input_tokens,
        "reasoning_tokens": reasoning_tokens,
        "native_prompt_tokens": native_prompt_tokens,
        "native_completion_tokens": native_completion_tokens,
        "native_cached_tokens": native_cached_tokens,
        "native_reasoning_tokens": native_reasoning_tokens,
        "native_input_tokens": native_prompt_tokens,
        "native_output_tokens": native_completion_tokens,
        "native_cached_input_tokens": native_cached_tokens,
        "native_reasoning_output_tokens": native_reasoning_tokens,
        "cost_usd": cost_usd,
        "cost_currency": USD_CURRENCY,
        "cost_source": cost_source,
        "cost_available": cost_decimal is not None,
        "cost_details": _compact(cost_details) if cost_details else {},
        "is_byok": bool(usage.get("is_byok")) if "is_byok" in usage else None,
        "raw_usage": _compact(usage) if usage else {},
    })


def fetch_openrouter_generation_usage(
    generation_id: str,
    *,
    api_key: Optional[str] = None,
    base_url: str = "https://openrouter.ai/api/v1",
    timeout_seconds: float = 5.0,
    retries: int = 1,
) -> dict[str, Any]:
    """Fetch provider-side OpenRouter generation stats for an already completed call."""
    api_key = api_key or os.getenv("OPENROUTER_API_KEY")
    generation_id = (generation_id or "").strip()
    if not api_key or not generation_id:
        return {}

    url = f"{base_url.rstrip('/')}/generation?id={urllib_parse.quote(generation_id)}"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
    }
    attempts = max(1, int(retries or 1))
    last_error: Optional[str] = None
    for attempt in range(attempts):
        request = urllib_request.Request(url, headers=headers, method="GET")
        try:
            with urllib_request.urlopen(request, timeout=timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
            data = payload.get("data") if isinstance(payload, Mapping) else None
            if not isinstance(data, Mapping):
                data = payload if isinstance(payload, Mapping) else {}
            extracted = extract_llm_usage_metadata(
                data,
                provider="openrouter",
                model_name=str(data.get("model") or "") if isinstance(data, Mapping) else None,
            )
            if extracted:
                extracted["generation_lookup"] = {
                    "attempted": True,
                    "success": True,
                    "source": "openrouter_generation_api",
                }
                if extracted.get("cost_available"):
                    extracted["cost_source"] = extracted.get("cost_source") or "openrouter_generation_api.total_cost"
                return extracted
        except (urllib_error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt + 1 < attempts:
            time.sleep(0.5)

    return {
        "generation_id": generation_id,
        "provider": "openrouter",
        "generation_lookup": {
            "attempted": True,
            "success": False,
            "error": (last_error or "unknown")[:300],
        },
    }


def merge_usage_metadata(primary: dict[str, Any], secondary: dict[str, Any]) -> dict[str, Any]:
    """Merge two normalized usage dicts, preferring non-empty provider data from secondary."""
    if not primary:
        return enrich_usage_costs(secondary or {})
    if not secondary:
        return enrich_usage_costs(primary)

    merged = dict(primary)
    provider_lookup_success = bool(
        _to_mapping(secondary.get("generation_lookup")).get("success")
    )
    for key, value in secondary.items():
        if value in (None, "", {}, []):
            continue
        if key in {"cost_usd"}:
            if secondary.get("cost_available") and (
                not merged.get("cost_available") or merged.get("cost_estimated")
            ):
                merged[key] = value
            continue
        if key in {
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "cached_tokens",
            "reasoning_tokens",
            "input_tokens",
            "output_tokens",
            "cached_input_tokens",
            "cache_creation_input_tokens",
            "reasoning_output_tokens",
            "native_prompt_tokens",
            "native_completion_tokens",
            "native_cached_tokens",
            "native_reasoning_tokens",
            "native_input_tokens",
            "native_output_tokens",
            "native_cached_input_tokens",
            "native_reasoning_output_tokens",
        }:
            if provider_lookup_success or not merged.get(key):
                merged[key] = value
            continue
        if key in {
            "input_cost_usd",
            "cached_input_cost_usd",
            "total_input_cost_usd",
            "output_cost_usd",
            "estimated_total_cost_usd",
        }:
            if not merged.get(key):
                merged[key] = value
            continue
        if key == "cost_available":
            merged[key] = bool(merged.get(key) or value)
            continue
        if key == "cost_estimated":
            if secondary.get("cost_available") and value is False:
                merged[key] = False
            else:
                merged[key] = bool(merged.get(key) or value)
            continue
        if key == "cost_source":
            if (
                not merged.get("cost_source")
                or (secondary.get("cost_available") and merged.get("cost_estimated"))
                or str(value).startswith("top_level")
            ):
                merged[key] = value
            continue
        if key == "generation_lookup":
            merged[key] = value
            continue
        if not merged.get(key):
            merged[key] = value
    return enrich_usage_costs(merged)


def usage_to_cost_block(usage: Mapping[str, Any]) -> dict[str, Any]:
    if not usage:
        return {}
    usage = enrich_usage_costs(usage)
    return {
        "amount_usd": float(usage.get("cost_usd") or 0.0),
        "input_usd": float(usage.get("input_cost_usd") or 0.0),
        "cached_input_usd": float(usage.get("cached_input_cost_usd") or 0.0),
        "total_input_usd": float(usage.get("total_input_cost_usd") or 0.0),
        "output_usd": float(usage.get("output_cost_usd") or 0.0),
        "estimated_total_usd": float(usage.get("estimated_total_cost_usd") or 0.0),
        "currency": usage.get("cost_currency") or USD_CURRENCY,
        "available": bool(usage.get("cost_available")),
        "estimated": bool(usage.get("cost_estimated")),
        "source": usage.get("cost_source"),
        "provider": usage.get("provider"),
        "model": usage.get("model"),
        "generation_id": usage.get("generation_id"),
        "pricing_usd_per_1m_tokens": usage.get("pricing_usd_per_1m_tokens") or {},
    }


def _apply_price_fallback(usage: dict[str, Any]) -> dict[str, Any]:
    return enrich_usage_costs(usage)


def _artifact_usage(artifact: Mapping[str, Any]) -> dict[str, Any]:
    usage = _to_mapping(artifact.get("llm_usage"))
    if not usage:
        response_metadata = _to_mapping(artifact.get("response_metadata"))
        usage = _to_mapping(response_metadata.get("llm_usage"))
    if not usage:
        response_metadata = _to_mapping(artifact.get("response_metadata"))
        usage = extract_llm_usage_metadata(response_metadata)
    return _apply_price_fallback(usage)


def _empty_breakdown_bucket() -> dict[str, Any]:
    return {
        "transactions": 0,
        "transactions_with_cost": 0,
        "model_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "visible_input_tokens": 0,
        "visible_output_tokens": 0,
        "visible_total_tokens": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_input_tokens": 0,
        "cached_tokens": 0,
        "reasoning_output_tokens": 0,
        "reasoning_tokens": 0,
        "input_cost_usd": 0.0,
        "cached_input_cost_usd": 0.0,
        "total_input_cost_usd": 0.0,
        "output_cost_usd": 0.0,
        "estimated_total_cost_usd": 0.0,
        "cost_usd": 0.0,
    }


def _dashboard_input_tokens(usage: Mapping[str, Any]) -> int:
    return int(
        usage.get("native_input_tokens")
        or usage.get("native_prompt_tokens")
        or usage.get("input_tokens")
        or usage.get("prompt_tokens")
        or 0
    )


def _dashboard_output_tokens(usage: Mapping[str, Any]) -> int:
    return int(
        usage.get("native_output_tokens")
        or usage.get("native_completion_tokens")
        or usage.get("output_tokens")
        or usage.get("completion_tokens")
        or 0
    )


def _visible_input_tokens(usage: Mapping[str, Any]) -> int:
    return int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)


def _visible_output_tokens(usage: Mapping[str, Any]) -> int:
    return int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)


def _add_to_bucket(bucket: dict[str, Any], usage: Mapping[str, Any]) -> None:
    usage = enrich_usage_costs(usage)
    input_tokens = _dashboard_input_tokens(usage)
    output_tokens = _dashboard_output_tokens(usage)
    visible_input_tokens = _visible_input_tokens(usage)
    visible_output_tokens = _visible_output_tokens(usage)
    bucket["transactions"] += 1
    bucket["model_calls"] += int(usage.get("react_calls") or 1)
    if usage.get("cost_available"):
        bucket["transactions_with_cost"] += 1
    bucket["input_tokens"] += input_tokens
    bucket["output_tokens"] += output_tokens
    bucket["visible_input_tokens"] += visible_input_tokens
    bucket["visible_output_tokens"] += visible_output_tokens
    bucket["visible_total_tokens"] += visible_input_tokens + visible_output_tokens
    bucket["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
    bucket["completion_tokens"] += int(usage.get("completion_tokens") or 0)
    bucket["total_tokens"] += input_tokens + output_tokens
    bucket["cached_input_tokens"] += int(usage.get("cached_input_tokens") or usage.get("cached_tokens") or 0)
    bucket["cached_tokens"] += int(usage.get("cached_tokens") or 0)
    bucket["reasoning_output_tokens"] += int(
        usage.get("reasoning_output_tokens") or usage.get("reasoning_tokens") or 0
    )
    bucket["reasoning_tokens"] += int(usage.get("reasoning_tokens") or 0)
    bucket["input_cost_usd"] += float(usage.get("input_cost_usd") or 0.0)
    bucket["cached_input_cost_usd"] += float(usage.get("cached_input_cost_usd") or 0.0)
    bucket["total_input_cost_usd"] += float(usage.get("total_input_cost_usd") or 0.0)
    bucket["output_cost_usd"] += float(usage.get("output_cost_usd") or 0.0)
    bucket["estimated_total_cost_usd"] += float(usage.get("estimated_total_cost_usd") or 0.0)
    bucket["cost_usd"] += float(usage.get("cost_usd") or 0.0)


def _add_usage_totals(summary: dict[str, Any], usage: Mapping[str, Any]) -> None:
    usage = enrich_usage_costs(usage)
    input_tokens = _dashboard_input_tokens(usage)
    output_tokens = _dashboard_output_tokens(usage)
    visible_input_tokens = _visible_input_tokens(usage)
    visible_output_tokens = _visible_output_tokens(usage)
    summary["model_calls"] += int(usage.get("react_calls") or 1)
    summary["input_tokens"] += input_tokens
    summary["output_tokens"] += output_tokens
    summary["visible_input_tokens"] += visible_input_tokens
    summary["visible_output_tokens"] += visible_output_tokens
    summary["visible_total_tokens"] += visible_input_tokens + visible_output_tokens
    summary["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
    summary["completion_tokens"] += int(usage.get("completion_tokens") or 0)
    summary["total_tokens"] += input_tokens + output_tokens
    summary["cached_input_tokens"] += int(usage.get("cached_input_tokens") or usage.get("cached_tokens") or 0)
    summary["cached_tokens"] += int(usage.get("cached_tokens") or 0)
    summary["reasoning_output_tokens"] += int(
        usage.get("reasoning_output_tokens") or usage.get("reasoning_tokens") or 0
    )
    summary["reasoning_tokens"] += int(usage.get("reasoning_tokens") or 0)
    summary["input_cost_usd"] += float(usage.get("input_cost_usd") or 0.0)
    summary["cached_input_cost_usd"] += float(usage.get("cached_input_cost_usd") or 0.0)
    summary["total_input_cost_usd"] += float(usage.get("total_input_cost_usd") or 0.0)
    summary["output_cost_usd"] += float(usage.get("output_cost_usd") or 0.0)
    summary["estimated_total_cost_usd"] += float(usage.get("estimated_total_cost_usd") or 0.0)
    summary["cost_usd"] += float(usage.get("cost_usd") or 0.0)


def _clean_breakdown(breakdown: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        key: {
            **value,
            "input_cost_usd": round(float(value.get("input_cost_usd") or 0.0), 10),
            "cached_input_cost_usd": round(float(value.get("cached_input_cost_usd") or 0.0), 10),
            "total_input_cost_usd": round(float(value.get("total_input_cost_usd") or 0.0), 10),
            "output_cost_usd": round(float(value.get("output_cost_usd") or 0.0), 10),
            "estimated_total_cost_usd": round(float(value.get("estimated_total_cost_usd") or 0.0), 10),
            "cost_usd": round(float(value.get("cost_usd") or 0.0), 10),
        }
        for key, value in sorted(breakdown.items())
    }


def summarize_prompt_artifact_costs(
    prompt_artifacts: Iterable[Mapping[str, Any]] | None,
    *,
    include_transactions: bool = True,
) -> dict[str, Any]:
    artifacts = [artifact for artifact in (prompt_artifacts or []) if isinstance(artifact, Mapping)]
    summary = {
        "transactions": len(artifacts),
        "transactions_with_usage": 0,
        "transactions_with_cost": 0,
        "missing_cost_transactions": 0,
        "model_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "visible_input_tokens": 0,
        "visible_output_tokens": 0,
        "visible_total_tokens": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_input_tokens": 0,
        "cached_tokens": 0,
        "reasoning_output_tokens": 0,
        "reasoning_tokens": 0,
        "input_cost_usd": 0.0,
        "cached_input_cost_usd": 0.0,
        "total_input_cost_usd": 0.0,
        "output_cost_usd": 0.0,
        "estimated_total_cost_usd": 0.0,
        "cost_usd": 0.0,
        "currency": USD_CURRENCY,
        "by_model": {},
        "by_agent": {},
        "by_role": {},
        "by_kind": {},
    }
    details: list[dict[str, Any]] = []

    for artifact in artifacts:
        usage = _artifact_usage(artifact)
        if not usage:
            summary["missing_cost_transactions"] += 1
            if include_transactions:
                details.append(
                    {
                        "artifact_id": artifact.get("artifact_id"),
                        "timestamp": artifact.get("timestamp"),
                        "role": artifact.get("role"),
                        "agent_name": artifact.get("agent_name"),
                        "kind": artifact.get("kind"),
                        "cost_available": False,
                        "missing_usage": True,
                    }
                )
            continue

        summary["transactions_with_usage"] += 1
        if usage.get("cost_available"):
            summary["transactions_with_cost"] += 1
        else:
            summary["missing_cost_transactions"] += 1

        _add_usage_totals(summary, usage)
        for breakdown_key, artifact_key, fallback in (
            ("by_model", None, usage.get("model") or "unknown"),
            ("by_agent", "agent_name", "unknown"),
            ("by_role", "role", "unknown"),
            ("by_kind", "kind", "unknown"),
        ):
            raw_label = artifact.get(artifact_key) if artifact_key else fallback
            label = str(raw_label or fallback or "unknown")
            bucket = summary[breakdown_key].setdefault(label, _empty_breakdown_bucket())
            _add_to_bucket(bucket, usage)

        if include_transactions:
            details.append(
                {
                    "artifact_id": artifact.get("artifact_id"),
                    "timestamp": artifact.get("timestamp"),
                    "role": artifact.get("role"),
                    "agent_name": artifact.get("agent_name"),
                    "kind": artifact.get("kind"),
                    "provider": usage.get("provider"),
                    "model": usage.get("model"),
                    "generation_id": usage.get("generation_id"),
                    "model_calls": int(usage.get("react_calls") or 1),
                    "input_tokens": _dashboard_input_tokens(usage),
                    "output_tokens": _dashboard_output_tokens(usage),
                    "visible_input_tokens": _visible_input_tokens(usage),
                    "visible_output_tokens": _visible_output_tokens(usage),
                    "visible_total_tokens": _visible_input_tokens(usage) + _visible_output_tokens(usage),
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                    "total_tokens": _dashboard_input_tokens(usage) + _dashboard_output_tokens(usage),
                    "cached_input_tokens": int(usage.get("cached_input_tokens") or usage.get("cached_tokens") or 0),
                    "cached_tokens": int(usage.get("cached_tokens") or 0),
                    "reasoning_output_tokens": int(
                        usage.get("reasoning_output_tokens") or usage.get("reasoning_tokens") or 0
                    ),
                    "reasoning_tokens": int(usage.get("reasoning_tokens") or 0),
                    "input_cost_usd": float(usage.get("input_cost_usd") or 0.0),
                    "cached_input_cost_usd": float(usage.get("cached_input_cost_usd") or 0.0),
                    "total_input_cost_usd": float(usage.get("total_input_cost_usd") or 0.0),
                    "output_cost_usd": float(usage.get("output_cost_usd") or 0.0),
                    "estimated_total_cost_usd": float(usage.get("estimated_total_cost_usd") or 0.0),
                    "cost_usd": float(usage.get("cost_usd") or 0.0),
                    "currency": usage.get("cost_currency") or USD_CURRENCY,
                    "cost_available": bool(usage.get("cost_available")),
                    "cost_estimated": bool(usage.get("cost_estimated")),
                    "cost_source": usage.get("cost_source"),
                    "pricing_usd_per_1m_tokens": usage.get("pricing_usd_per_1m_tokens") or {},
                }
            )

    for key in (
        "input_cost_usd",
        "cached_input_cost_usd",
        "total_input_cost_usd",
        "output_cost_usd",
        "estimated_total_cost_usd",
    ):
        summary[key] = round(float(summary[key] or 0.0), 10)
    summary["cost_usd"] = round(float(summary["cost_usd"] or 0.0), 10)
    summary["by_model"] = _clean_breakdown(summary["by_model"])
    summary["by_agent"] = _clean_breakdown(summary["by_agent"])
    summary["by_role"] = _clean_breakdown(summary["by_role"])
    summary["by_kind"] = _clean_breakdown(summary["by_kind"])
    if include_transactions:
        summary["transactions_detail"] = details
    return summary


def _collect_result_prompt_artifacts(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    for artifact in result.get("planning_prompt_artifacts") or []:
        if isinstance(artifact, Mapping):
            artifacts.append(dict(artifact))
    for attempt in result.get("attempts_log") or []:
        if not isinstance(attempt, Mapping):
            continue
        for artifact in attempt.get("prompt_artifacts") or []:
            if isinstance(artifact, Mapping):
                artifacts.append(dict(artifact))
    return artifacts


def summarize_pipeline_cost(result: Mapping[str, Any]) -> dict[str, Any]:
    planning_artifacts = result.get("planning_prompt_artifacts") or []
    attempts = []
    for attempt in result.get("attempts_log") or []:
        if not isinstance(attempt, Mapping):
            continue
        attempts.append(
            {
                "attempt": attempt.get("attempt"),
                "phase": attempt.get("phase"),
                "correction_strategy": attempt.get("correction_strategy"),
                "summary": summarize_prompt_artifact_costs(
                    attempt.get("prompt_artifacts") or [],
                    include_transactions=True,
                ),
            }
        )

    return {
        "provider": result.get("provider"),
        "model": result.get("model_name"),
        "currency": USD_CURRENCY,
        "planning": summarize_prompt_artifact_costs(planning_artifacts, include_transactions=True),
        "attempts": attempts,
        "total": summarize_prompt_artifact_costs(
            _collect_result_prompt_artifacts(result),
            include_transactions=True,
        ),
    }


def aggregate_pipeline_costs(results: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    artifacts: list[dict[str, Any]] = []
    for result in results or []:
        if isinstance(result, Mapping):
            artifacts.extend(_collect_result_prompt_artifacts(result))
    return summarize_prompt_artifact_costs(artifacts, include_transactions=False)


def format_cost_usd(value: Any) -> str:
    return f"${float(value or 0.0):.6f}"
