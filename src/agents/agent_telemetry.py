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
import time
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agents.tool_runtime import ToolCallTelemetry
from src.core.llm_costs import (
    extract_llm_usage_metadata,
    fetch_openrouter_generation_usage,
    merge_usage_metadata,
    usage_to_cost_block,
)
from src.utils.logger import log


# ---------------------------------------------------------------------------
# Invocação ReAct com recuperação graciosa de recursion_limit
# ---------------------------------------------------------------------------
_FORCE_FINAL_MSG = (
    "Stop calling tools. Using everything already gathered above, produce the FINAL "
    "result NOW, exactly in the output format required by your instructions (raw code / "
    "JSON diffs / SEARCH-REPLACE blocks). Do not call any tool. Do not ask questions."
)

# Erros TRANSITÓRIOS do provedor de LLM (vale re-tentar). Inclui o caso do OpenRouter
# que responde HTTP 200 com um CORPO de erro (`{"error": {"code": 500}}`) — o cliente
# tenta validar como sucesso e estoura "response validation failed", e o retry embutido
# do SDK (que só dispara em status 5xx real) NÃO pega. NÃO inclui erros determinísticos
# (auth/prompt inválido) que só repetiriam a falha.
_TRANSIENT_API_MARKERS = (
    "internal server error",
    "response validation failed",
    "bad gateway",
    "service unavailable",
    "temporarily unavailable",
    "overloaded",
    "rate limit",
    "too many requests",
    "connection error",
    "connection reset",
    "connection aborted",
    "remote end closed",
    "timed out",
    "read timeout",
    "gateway timeout",
    "'code': 500",
    "'code': 502",
    "'code': 503",
    "'code': 504",
    "'code': 429",
)


def _is_transient_api_error(exc: Exception) -> bool:
    s = str(exc).lower()
    return any(marker in s for marker in _TRANSIENT_API_MARKERS)


def invoke_react_with_recovery(
    agent: Any,
    llm: Any,
    user_prompt: str,
    *,
    thread_id: str,
    recursion_limit: int = 32,
    system_prompt: Optional[str] = None,
    agent_label: Optional[str] = None,
    max_api_retries: int = 3,
) -> Any:
    """Invoca o grafo create_agent (ReAct) com o contrato {"messages": [...]}.

    Bounded + gracioso em DOIS eixos:
    - `recursion_limit` estourado (o agente explorou tools demais) → força UMA resposta
      final SEM tools e devolve um result utilizável (não perde a tentativa).
    - erro TRANSITÓRIO da API do LLM (5xx/429/rede, ou o "200 + corpo de erro" do
      OpenRouter) → re-tenta com backoff exponencial até `max_api_retries` vezes, para
      um blip do provedor NÃO tankar o cenário inteiro (cada run é caro e a comparação
      precisa de dados limpos). Erros determinísticos (auth/prompt) NÃO são re-tentados.
    """
    cfg = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
    }
    try:
        from langgraph.errors import GraphRecursionError
    except Exception:  # pragma: no cover - defensivo
        GraphRecursionError = None

    last_exc: Optional[Exception] = None
    for api_try in range(max_api_retries + 1):
        try:
            return agent.invoke({"messages": [HumanMessage(content=user_prompt)]}, config=cfg)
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
                final = llm.invoke(msgs)
                return {"messages": msgs + [final]}

            if _is_transient_api_error(exc) and api_try < max_api_retries:
                wait = float(2 ** (api_try + 1))  # 2s, 4s, 8s...
                log.warning(
                    f"  ⚠️  {agent_label or 'Agent'}: erro transitório da API do LLM "
                    f"(tentativa {api_try + 1}/{max_api_retries + 1}) — {str(exc)[:140]} | "
                    f"retry em {wait:.0f}s"
                )
                last_exc = exc
                time.sleep(wait)
                continue
            raise

    # Esgotou os retries transitórios sem sucesso.
    if last_exc is not None:
        raise last_exc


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
        and not usage.get("cost_available")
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


def usage_from_result(result: Any, *, llm: Any) -> Dict[str, Any]:
    msg = last_ai_message(result)
    if msg is None:
        return {}
    usage = extract_llm_usage_metadata(
        msg,
        provider=_llm_provider(llm),
        model_name=_llm_model_name(llm),
    )
    return _maybe_openrouter_lookup(usage or {}, llm)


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


def attach_response_from_result(artifact: Dict[str, Any], result: Any, *, llm: Any) -> None:
    """Anexa texto da resposta + custo (extraídos do result) a um artifact."""
    text = last_ai_text(result)
    artifact["response_text"] = text
    artifact["response_chars"] = len(text)
    _apply_usage(artifact, usage_from_result(result, llm=llm))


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
def extract_tool_events(result: Any, *, agent_label: Optional[str] = None) -> List[ToolCallTelemetry]:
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
    for msg in messages:
        msg_type = getattr(msg, "type", None) or getattr(msg, "__class__", type(msg)).__name__.lower()
        if msg_type not in {"tool", "toolmessage"}:
            continue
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
