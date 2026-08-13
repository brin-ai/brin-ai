"""
Telemetria de agentes — funções puras, sem classe e sem herança.

Cada agente é auto-contido (tem seu próprio `create_agent` + memória). Este
módulo concentra APENAS a parte chata e repetitiva: extrair do `result` de um
`create_agent.invoke(...)` o texto final, o custo (tokens/USD) e as tool calls
que o LLM fez (ReAct). Os agentes chamam estas funções depois do invoke e
guardam os resultados em listas próprias.

É de propósito um punhado de funções soltas (e não uma base class) — assim cada
agente continua se lendo de cima a baixo, sem mágica escondida.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, TypeVar
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agents.tool_runtime import ToolCallTelemetry
from src.core.llm_costs import (
    USD_CURRENCY,
    enrich_usage_costs,
    extract_llm_usage_metadata,
    fetch_openrouter_generation_usage,
    merge_usage_metadata,
    usage_to_cost_block,
)
from src.utils.logger import log
from src.utils.timeout import TimeoutError as OperationTimeoutError
from src.utils.timeout import timeout_context


# ---------------------------------------------------------------------------
# Invocação ReAct com recuperação graciosa de recursion_limit
# ---------------------------------------------------------------------------
_FORCE_FINAL_MSG = (
    "Stop calling tools. Using everything already gathered above, produce the FINAL "
    "result NOW, exactly in the output format required by your instructions (raw code / "
    "JSON diffs / SEARCH-REPLACE blocks). Do not call any tool. Do not ask questions."
)

T = TypeVar("T")


def _raise_timeout(
    timeout_seconds: Optional[int],
    *,
    agent_label: Optional[str],
    phase: str,
) -> None:
    label = agent_label or "Agent"
    log.warning(f"  ⏱️  {label}: timeout de {timeout_seconds}s durante {phase}")
    raise OperationTimeoutError(f"Operation exceeded timeout of {timeout_seconds}s")


def _stall_warning_interval() -> int:
    raw = os.environ.get("BRIN_LLM_STALL_WARN_SECONDS", "60")
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 60


def _start_stall_watcher(
    timeout_seconds: int,
    *,
    agent_label: Optional[str],
    phase: str,
) -> Optional[threading.Event]:
    interval = _stall_warning_interval()
    if interval <= 0:
        return None

    label = agent_label or "Agent"
    stop_event = threading.Event()
    started_at = time.monotonic()

    def watch() -> None:
        while not stop_event.wait(interval):
            elapsed = int(time.monotonic() - started_at)
            remaining = max(0, int(timeout_seconds) - elapsed)
            log.warning(
                f"  ⏳ {label}: ainda aguardando {phase} "
                f"({elapsed}s decorridos, timeout={timeout_seconds}s, "
                f"restam ~{remaining}s)"
            )

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    return stop_event


def _call_with_optional_timeout(
    callback: Callable[[], T],
    timeout_seconds: Optional[int],
    *,
    agent_label: Optional[str],
    phase: str,
) -> T:
    if not timeout_seconds or timeout_seconds <= 0:
        return callback()

    timeout_value = int(timeout_seconds)
    stop_watcher = _start_stall_watcher(
        timeout_value,
        agent_label=agent_label,
        phase=phase,
    )
    if threading.current_thread() is threading.main_thread():
        try:
            with timeout_context(timeout_value, use_signal=True):
                return callback()
        except OperationTimeoutError:
            _raise_timeout(timeout_seconds, agent_label=agent_label, phase=phase)
        finally:
            if stop_watcher is not None:
                stop_watcher.set()

    result_queue: "queue.Queue[tuple[str, Any]]" = queue.Queue(maxsize=1)

    def runner() -> None:
        try:
            result_queue.put(("ok", callback()))
        except BaseException as exc:  # pragma: no cover - re-raise path below
            result_queue.put(("err", exc))

    worker = threading.Thread(target=runner, daemon=True)
    try:
        worker.start()
        worker.join(timeout_value)

        if worker.is_alive():
            _raise_timeout(timeout_seconds, agent_label=agent_label, phase=phase)

        status, value = result_queue.get_nowait()
        if status == "err":
            raise value
        return value
    finally:
        if stop_watcher is not None:
            stop_watcher.set()


# Erros TRANSITÓRIOS do LLM (timeout de leitura, rate limit, 5xx, conexão) devem ser
# RETENTADOS no MESMO modelo — nunca escalar/trocar de modelo (invalidaria a comparação
# por trajetória). O timeout de WALL-CLOCK (OperationTimeoutError) é budget e NÃO retenta.
_TRANSIENT_LLM_MARKERS = (
    "timed out", "timeout", "read operation timed out", "rate limit", "rate_limit",
    "429", "500", "502", "503", "504", "overloaded", "temporarily unavailable",
    "service unavailable", "connection reset", "connection aborted",
    "connection error", "remote end closed", "server disconnected", "econnreset",
)
_MAX_LLM_RETRIES = 0  # fallback; use BRIN_LLM_TRANSIENT_RETRIES para optar por retries


def _max_llm_retries() -> int:
    raw = os.environ.get("BRIN_LLM_TRANSIENT_RETRIES", str(_MAX_LLM_RETRIES))
    try:
        return max(0, min(5, int(raw)))
    except (TypeError, ValueError):
        return _MAX_LLM_RETRIES


def _verbose_llm_retry_log() -> bool:
    return str(os.environ.get("BRIN_LLM_RETRY_VERBOSE", "")).strip().lower() in {
        "1", "true", "yes", "on",
    }


def _is_transient_llm_error(exc: BaseException) -> bool:
    if isinstance(exc, OperationTimeoutError):
        return False  # budget de wall-clock: não é transitório, respeita o limite
    name = type(exc).__name__.lower()
    if any(t in name for t in (
        "timeout", "ratelimit", "apiconnection", "apitimeout",
        "internalservererror", "serviceunavailable", "connecterror",
    )):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_LLM_MARKERS)


def invoke_react_with_recovery(
    agent: Any,
    llm: Any,
    user_prompt: str,
    *,
    thread_id: str,
    recursion_limit: int = 32,
    system_prompt: Optional[str] = None,
    agent_label: Optional[str] = None,
    timeout_seconds: Optional[int] = None,
) -> Any:
    """Invoca o grafo create_agent (ReAct) com o contrato {"messages": [...]}.

    Bounded + gracioso: se o loop ReAct estourar o `recursion_limit` (o agente
    ficou explorando tools demais), em vez de PERDER a tentativa inteira, força
    UMA resposta final SEM tools (chamada direta ao LLM com o system prompt + o
    user prompt) e devolve um result no mesmo formato do agente. Assim a
    tentativa/estratégia ainda produz um candidato utilizável.
    """
    cfg = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
    }
    try:
        from langgraph.errors import GraphRecursionError
    except Exception:  # pragma: no cover - defensivo
        GraphRecursionError = None

    llm_attempt = 0
    max_llm_retries = _max_llm_retries()
    while True:
        try:
            return _call_with_optional_timeout(
                lambda: agent.invoke({"messages": [HumanMessage(content=user_prompt)]}, config=cfg),
                timeout_seconds,
                agent_label=agent_label,
                phase="agent.invoke",
            )
        except OperationTimeoutError:
            raise  # budget de wall-clock: não retenta
        except Exception as exc:
            is_recursion = (
                (GraphRecursionError is not None and isinstance(exc, GraphRecursionError))
                or "recursion" in str(exc).lower()
            )
            if is_recursion:
                log.warning(
                    f"  ⚠️  {agent_label or 'Agent'}: recursion_limit ({recursion_limit}) atingido — "
                    "forçando resposta final sem tools (o candidato ainda é produzido)."
                )
                msgs: List[Any] = []
                if system_prompt:
                    msgs.append(SystemMessage(content=system_prompt))
                msgs.append(HumanMessage(content=f"{user_prompt}\n\n{_FORCE_FINAL_MSG}"))
                final = _call_with_optional_timeout(
                    lambda: llm.invoke(msgs),
                    timeout_seconds,
                    agent_label=agent_label,
                    phase="resposta final sem tools",
                )
                return {"messages": msgs + [final]}
            # Erro transitório (timeout de leitura / rate limit / 5xx / conexão) →
            # retenta no MESMO modelo, com backoff. Falha permanente → propaga.
            if _is_transient_llm_error(exc):
                if llm_attempt < max_llm_retries:
                    llm_attempt += 1
                    backoff = min(2 ** llm_attempt, 8)
                    if _verbose_llm_retry_log():
                        log.info(
                            f"  🔁 {agent_label or 'Agent'}: instabilidade transitória do LLM "
                            f"({type(exc).__name__}: {str(exc)[:120]}); "
                            f"retry {llm_attempt}/{max_llm_retries} em {backoff}s (mesmo modelo)"
                        )
                    time.sleep(backoff)
                    continue
                log.warning(
                    f"  ⚠️  {agent_label or 'Agent'}: erro transitório do LLM persistiu "
                    f"após {max_llm_retries} retry(s): {type(exc).__name__}: {str(exc)[:120]}"
                )
            raise


# ---------------------------------------------------------------------------
# Helpers de conteúdo / metadados do LLM
# ---------------------------------------------------------------------------
def content_to_str(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(part) for part in content)
    return str(content)


def _llm_meta(llm: Any) -> Dict[str, Any]:
    meta = getattr(llm, "_brin_model_meta", None)
    return dict(meta) if isinstance(meta, dict) else {}


def _llm_provider(llm: Any) -> Optional[str]:
    meta = _llm_meta(llm)
    provider = (
        meta.get("provider")
        or getattr(llm, "_brin_provider", None)
        or getattr(llm, "provider", None)
    )
    return str(provider) if provider else None


def _llm_model_name(llm: Any) -> Optional[str]:
    meta = _llm_meta(llm)
    model_name = (
        meta.get("model_name")
        or getattr(llm, "_brin_model_name", None)
        or getattr(llm, "model_name", None)
        or getattr(llm, "model", None)
    )
    return str(model_name) if model_name else None


def _openrouter_base_url(llm: Any) -> str:
    meta = _llm_meta(llm)
    return str(
        meta.get("openrouter_url")
        or getattr(llm, "_brin_openrouter_url", None)
        or getattr(llm, "openrouter_api_base", None)
        or "https://openrouter.ai/api/v1"
    )


def _maybe_openrouter_lookup(usage: Dict[str, Any], llm: Any) -> Dict[str, Any]:
    if not usage:
        return usage
    flag = str(os.environ.get("BRIN_OPENROUTER_GENERATION_LOOKUP", "1")).strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return usage
    if (
        (_llm_provider(llm) or "").lower() == "openrouter"
        and (not usage.get("cost_available") or usage.get("cost_estimated"))
        and usage.get("generation_id")
    ):
        lookup = fetch_openrouter_generation_usage(
            str(usage.get("generation_id")),
            base_url=_openrouter_base_url(llm),
            retries=2,
        )
        return merge_usage_metadata(usage, lookup)
    return usage


# ---------------------------------------------------------------------------
# Leitura do result do create_agent
# ---------------------------------------------------------------------------
def last_ai_message(result: Any) -> Optional[Any]:
    """Retorna a última AIMessage do result (a resposta final do agente ReAct)."""
    if not isinstance(result, dict):
        return None
    messages = result.get("messages")
    if not isinstance(messages, list):
        return None
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) or getattr(msg, "type", None) == "ai":
            return msg
    return None


def last_ai_text(result: Any) -> str:
    msg = last_ai_message(result)
    return content_to_str(getattr(msg, "content", "")) if msg is not None else ""


def _all_ai_messages(result: Any) -> List[Any]:
    """TODAS as AIMessages do result (cada uma é uma chamada de LLM do ReAct)."""
    if not isinstance(result, dict):
        return []
    messages = result.get("messages")
    if not isinstance(messages, list):
        return []
    return [m for m in messages if isinstance(m, AIMessage) or getattr(m, "type", None) == "ai"]


def ai_message_count(result: Any) -> int:
    return len(_all_ai_messages(result))


def _all_tool_messages(result: Any) -> List[Any]:
    if not isinstance(result, dict):
        return []
    messages = result.get("messages")
    if not isinstance(messages, list):
        return []
    return [
        m for m in messages
        if (getattr(m, "type", None) or getattr(m, "__class__", type(m)).__name__.lower())
        in {"tool", "toolmessage"}
    ]


def tool_message_count(result: Any) -> int:
    return len(_all_tool_messages(result))


def _sum_usages(usages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Soma o usage de TODAS as chamadas de LLM de UMA invocação ReAct.

    Cada AIMessage do result é uma chamada de LLM SEPARADA (um passo do ReAct:
    decisão de tool-call ou resposta final), com seu próprio usage_metadata. Somar
    dá o total REAL da invocação; ler só a última (comportamento antigo) subcontava
    todos os passos intermediários — a maior fonte de subcontagem de tokens.
    """
    total: Dict[str, Any] = {
        "provider": None,
        "model": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_input_tokens": 0,
        "cached_tokens": 0,
        "cache_creation_input_tokens": 0,
        "reasoning_output_tokens": 0,
        "reasoning_tokens": 0,
        "native_input_tokens": 0,
        "native_output_tokens": 0,
        "native_cached_input_tokens": 0,
        "native_reasoning_output_tokens": 0,
        "input_cost_usd": 0.0,
        "cached_input_cost_usd": 0.0,
        "total_input_cost_usd": 0.0,
        "output_cost_usd": 0.0,
        "estimated_total_cost_usd": 0.0,
        "cost_usd": 0.0,
        "cost_currency": USD_CURRENCY,
        "cost_available": False,
        "cost_estimated": False,
        "cost_source": None,
        "generation_id": None,
        "usage_source": "summed_react_steps",
        "react_calls": len(usages),
        "generation_ids": [],
        "model_call_usages": [],
    }
    for u in usages:
        u = enrich_usage_costs(u)
        for key in (
            "input_tokens",
            "output_tokens",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "cached_input_tokens",
            "cached_tokens",
            "cache_creation_input_tokens",
            "reasoning_output_tokens",
            "reasoning_tokens",
            "native_input_tokens",
            "native_output_tokens",
            "native_cached_input_tokens",
            "native_reasoning_output_tokens",
        ):
            total[key] += int(u.get(key) or 0)
        for key in (
            "input_cost_usd",
            "cached_input_cost_usd",
            "total_input_cost_usd",
            "output_cost_usd",
            "estimated_total_cost_usd",
        ):
            total[key] += float(u.get(key) or 0.0)
        if u.get("cost_available"):
            total["cost_usd"] += float(u.get("cost_usd") or 0.0)
            total["cost_available"] = True
            total["cost_estimated"] = bool(total.get("cost_estimated") or u.get("cost_estimated"))
            total["cost_source"] = u.get("cost_source") or total["cost_source"]
        total["provider"] = total["provider"] or u.get("provider")
        total["model"] = total["model"] or u.get("model")
        if u.get("generation_id"):
            total["generation_id"] = u.get("generation_id")  # último vence (fallback lookup)
            total["generation_ids"].append(u.get("generation_id"))
        total["model_call_usages"].append({
            "generation_id": u.get("generation_id"),
            "request_id": u.get("request_id"),
            "input_tokens": int(u.get("input_tokens") or u.get("prompt_tokens") or 0),
            "cached_input_tokens": int(u.get("cached_input_tokens") or u.get("cached_tokens") or 0),
            "output_tokens": int(u.get("output_tokens") or u.get("completion_tokens") or 0),
            "reasoning_output_tokens": int(
                u.get("reasoning_output_tokens") or u.get("reasoning_tokens") or 0
            ),
            "total_tokens": int(u.get("total_tokens") or 0),
            "input_cost_usd": float(u.get("input_cost_usd") or 0.0),
            "cached_input_cost_usd": float(u.get("cached_input_cost_usd") or 0.0),
            "output_cost_usd": float(u.get("output_cost_usd") or 0.0),
            "cost_usd": float(u.get("cost_usd") or 0.0),
            "cost_available": bool(u.get("cost_available")),
            "cost_estimated": bool(u.get("cost_estimated")),
            "cost_source": u.get("cost_source"),
        })
    return enrich_usage_costs(total)


def usage_from_result(
    result: Any,
    *,
    llm: Any,
    skip_ai_messages: int = 0,
) -> Dict[str, Any]:
    """Usage AGREGADO de toda a invocação ReAct (SOMA de todos os passos de LLM).

    Antes lia só a última AIMessage → subcontava os passos intermediários (tool
    calls) da trajetória ReAct. Agora extrai o usage_metadata de CADA AIMessage e
    soma. O custo REAL vem da própria resposta do OpenRouter (usage.cost, quando o
    usage accounting está ligado); o /generation lookup segue como fallback.
    """
    provider = _llm_provider(llm)
    model = _llm_model_name(llm)
    usages: List[Dict[str, Any]] = []
    all_ai = _all_ai_messages(result)
    start = min(max(0, int(skip_ai_messages or 0)), len(all_ai))
    for msg in all_ai[start:]:
        u = extract_llm_usage_metadata(msg, provider=provider, model_name=model)
        if u:
            usages.append(_maybe_openrouter_lookup(u, llm))
    if not usages:
        return {}
    aggregate = enrich_usage_costs(usages[0]) if len(usages) == 1 else _sum_usages(usages)
    return aggregate or {}


def usage_delta_from_result(
    result: Any,
    *,
    llm: Any,
    thread_id: str,
    ai_offsets: Dict[str, int],
) -> Dict[str, Any]:
    key = str(thread_id or "default")
    total_ai = ai_message_count(result)
    skip = int(ai_offsets.get(key, 0) or 0)
    if skip > total_ai:
        skip = 0
    usage = usage_from_result(result, llm=llm, skip_ai_messages=skip)
    ai_offsets[key] = total_ai
    return usage


# ---------------------------------------------------------------------------
# Prompt artifacts (trace + custo) — mesmos shapes que o pipeline consome
# ---------------------------------------------------------------------------
def new_prompt_artifact(
    *,
    kind: str,
    system_prompt: str,
    user_prompt: str,
    prefill: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "artifact_id": uuid4().hex[:12],
        "kind": kind,
        "timestamp": datetime.now().isoformat(),
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "prefill": prefill or "",
        "metadata": dict(metadata or {}),
        "response_text": "",
        "response_chars": 0,
        "response_metadata": {},
        "tool_results": {},
    }


def _apply_usage(artifact: Dict[str, Any], usage: Dict[str, Any]) -> None:
    if not usage:
        return
    artifact["llm_usage"] = usage
    artifact["cost"] = usage_to_cost_block(usage)
    artifact.setdefault("response_metadata", {})["llm_usage"] = usage
    artifact["response_metadata"]["cost"] = artifact["cost"]


def attach_response_from_result(
    artifact: Dict[str, Any],
    result: Any,
    *,
    llm: Any,
    usage: Optional[Dict[str, Any]] = None,
) -> None:
    """Anexa texto da resposta + custo (extraídos do result) a um artifact."""
    text = last_ai_text(result)
    artifact["response_text"] = text
    artifact["response_chars"] = len(text)
    _apply_usage(artifact, usage if usage is not None else usage_from_result(result, llm=llm))


def attach_response_text(
    artifacts: List[Dict[str, Any]],
    artifact_id: Optional[str],
    response_text: Any,
    *,
    usage: Optional[Dict[str, Any]] = None,
) -> None:
    """Registro manual (ex.: relaxed fallback): anexa texto a um artifact da lista."""
    if not artifact_id:
        return
    text = content_to_str(response_text)
    for artifact in reversed(artifacts):
        if artifact.get("artifact_id") != artifact_id:
            continue
        artifact["response_text"] = text
        artifact["response_chars"] = len(text)
        if usage:
            _apply_usage(artifact, usage)
        return


# ---------------------------------------------------------------------------
# Tool calls do LLM (ReAct) — extraídas das mensagens do result
# ---------------------------------------------------------------------------
def extract_tool_events(
    result: Any,
    *,
    agent_label: Optional[str] = None,
    skip_tool_messages: int = 0,
) -> List[ToolCallTelemetry]:
    """Converte tool calls + ToolMessages do result em ToolCallTelemetry.

    Porta a lógica do antigo BaseAgent._record_native_tool_events_from_result,
    agora pura: lê os args da AIMessage que pediu a tool e o status/saída da
    ToolMessage correspondente.
    """
    if not isinstance(result, dict):
        return []
    messages = result.get("messages")
    if not isinstance(messages, list):
        return []

    tool_call_args: Dict[str, Dict[str, Any]] = {}
    tool_call_names: Dict[str, str] = {}
    for msg in messages:
        raw_tool_calls = getattr(msg, "tool_calls", None)
        if not raw_tool_calls:
            additional = getattr(msg, "additional_kwargs", None) or {}
            raw_tool_calls = additional.get("tool_calls") or []
        for call in raw_tool_calls or []:
            call_id = ""
            call_name = ""
            call_args: Dict[str, Any] = {}
            if isinstance(call, dict):
                call_id = str(call.get("id") or "")
                call_name = str(call.get("name") or "")
                raw_args = call.get("args")
                if not call_name and isinstance(call.get("function"), dict):
                    fn = call["function"]
                    call_name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments", raw_args)
                if isinstance(raw_args, dict):
                    call_args = raw_args
                elif isinstance(raw_args, str) and raw_args.strip():
                    try:
                        parsed_args = json.loads(raw_args)
                        if isinstance(parsed_args, dict):
                            call_args = parsed_args
                    except Exception:
                        call_args = {"raw_arguments": raw_args}
            else:
                call_id = str(getattr(call, "id", "") or "")
                call_name = str(getattr(call, "name", "") or "")
                raw_args = getattr(call, "args", None)
                if isinstance(raw_args, dict):
                    call_args = raw_args
            if call_id:
                tool_call_args[call_id] = call_args
                if call_name:
                    tool_call_names[call_id] = call_name

    events: List[ToolCallTelemetry] = []
    seen_keys = set()
    tool_index = 0
    start_tool = max(0, int(skip_tool_messages or 0))
    for msg in messages:
        msg_type = getattr(msg, "type", None) or getattr(msg, "__class__", type(msg)).__name__.lower()
        if msg_type not in {"tool", "toolmessage"}:
            continue
        if tool_index < start_tool:
            tool_index += 1
            continue
        tool_index += 1
        tool_name = getattr(msg, "name", None) or getattr(msg, "tool_name", None) or "unknown"
        tool_call_id = getattr(msg, "tool_call_id", None)
        if tool_call_id and (not tool_name or tool_name == "unknown"):
            tool_name = tool_call_names.get(str(tool_call_id), tool_name)
        arguments = tool_call_args.get(str(tool_call_id or ""), {})
        response_bytes = len(str(getattr(msg, "content", "") or "").encode("utf-8"))
        raw_status = str(getattr(msg, "status", "success") or "success").lower()
        status = "failed" if raw_status in {"error", "failed", "failure"} else "success"
        content = str(getattr(msg, "content", "") or "")
        dedupe_key = (tool_call_id, tool_name, status, response_bytes)
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        events.append(
            ToolCallTelemetry(
                tool_name=str(tool_name),
                status=status,
                latency_ms=0,
                payload_bytes=len(json.dumps(arguments, ensure_ascii=False).encode("utf-8")),
                response_bytes=response_bytes,
                execution_mode="native_agent",
                error_type="native_tool_error" if status == "failed" else None,
                error_message=content[:300] if status == "failed" else None,
                arguments=arguments,
                output_preview=(
                    content
                    if len(content) <= 1200
                    else content[:1200] + "...[truncated]"
                ),
            )
        )
    # Torna o loop ReAct visível no log (antes as tool calls só iam pro _meta.json).
    if agent_label and events:
        for ev in events:
            if ev.status == "success":
                log.info(f"  🔧 [{agent_label}] tool '{ev.tool_name}' → ok ({ev.response_bytes}B)")
            else:
                log.warning(f"  ⚠️  [{agent_label}] tool '{ev.tool_name}' → {ev.error_type}: {ev.error_message}")
    return events


def extract_tool_events_delta(
    result: Any,
    *,
    thread_id: str,
    tool_offsets: Dict[str, int],
    agent_label: Optional[str] = None,
) -> List[ToolCallTelemetry]:
    key = str(thread_id or "default")
    total_tools = tool_message_count(result)
    skip = int(tool_offsets.get(key, 0) or 0)
    if skip > total_tools:
        skip = 0
    events = extract_tool_events(
        result,
        agent_label=agent_label,
        skip_tool_messages=skip,
    )
    tool_offsets[key] = total_tools
    return events


def summarize_tool_events(events: List[ToolCallTelemetry]) -> Dict[str, Any]:
    """Agrega eventos de tools no shape que o pipeline espera."""
    total_calls = len(events)
    successful_calls = sum(1 for e in events if e.status == "success")
    failed_calls = total_calls - successful_calls
    avg_latency_ms = int(sum(e.latency_ms for e in events) / total_calls) if total_calls else 0

    tools_by_name: Dict[str, Dict[str, Any]] = {}
    for event in events:
        bucket = tools_by_name.setdefault(
            event.tool_name,
            {
                "calls": 0,
                "successful_calls": 0,
                "failed_calls": 0,
                "avg_latency_ms": 0,
                "execution_modes": [],
            },
        )
        bucket["calls"] += 1
        if event.status == "success":
            bucket["successful_calls"] += 1
        else:
            bucket["failed_calls"] += 1
        bucket["avg_latency_ms"] += event.latency_ms
        if event.execution_mode not in bucket["execution_modes"]:
            bucket["execution_modes"].append(event.execution_mode)
    for bucket in tools_by_name.values():
        calls = bucket["calls"] or 1
        bucket["avg_latency_ms"] = int(bucket["avg_latency_ms"] / calls)

    return {
        "total_calls": total_calls,
        "successful_calls": successful_calls,
        "failed_calls": failed_calls,
        "avg_latency_ms": avg_latency_ms,
        "unique_tools": sorted(tools_by_name.keys()),
        "tools_by_name": tools_by_name,
        "events": [e.to_dict() for e in events],
    }
