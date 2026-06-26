"""
BaseAgent — classe base para todos os agentes do sistema.

Usa `create_agent` do LangChain 1.x, que retorna um grafo LangGraph compilado,
e expõe o método invoke padronizado esperado pelo restante do projeto.

Suporta timeout opcional para chamadas LLM.
NOVO: Suporta memória de conversação opcional (simples buffer in-memory).
"""

from __future__ import annotations

from datetime import datetime
import json
import os
import traceback
from uuid import uuid4
from typing import Any, List, Optional, Dict

from src.utils.runtime_warnings import suppress_known_runtime_warnings

suppress_known_runtime_warnings()

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from src.agents.tool_runtime import (
    ToolCallTelemetry,
    ToolNotFoundError,
    ToolRuntimeError,
    build_error_telemetry,
    execute_tool_call,
    parse_text_tool_calls,
)
from src.core.llm_costs import (
    extract_llm_usage_metadata,
    fetch_openrouter_generation_usage,
    merge_usage_metadata,
    usage_to_cost_block,
)
from src.utils.logger import log
from src.utils.timeout import timeout_context, TimeoutError


def _execute_text_tool_calls(
    text: str,
    tools: List[Any],
    *,
    timeout_seconds: Optional[int] = None,
) -> List[ToolCallTelemetry]:
    """Executa tool calls retornados como texto JSON pelo modelo."""
    parsed_calls, parse_errors = parse_text_tool_calls(text)
    events: List[ToolCallTelemetry] = []

    for parse_error in parse_errors:
        events.append(
            build_error_telemetry(
                parse_error.tool_name,
                parse_error,
                payload=parse_error.raw_payload or "",
            )
        )

    if not parsed_calls:
        return events

    tool_map = {t.name: t for t in tools if hasattr(t, "name")}
    for call in parsed_calls:
        tool = tool_map.get(call.name)
        if tool is None:
            events.append(
                build_error_telemetry(
                    call.name,
                    ToolNotFoundError(call.name, f"Tool '{call.name}' não registrada"),
                    payload=call.arguments,
                )
            )
            continue
        try:
            result = execute_tool_call(
                tool,
                call.arguments,
                timeout_seconds=timeout_seconds,
            )
            events.append(result.telemetry)
        except Exception as exc:
            normalized = exc if isinstance(exc, ToolRuntimeError) else ToolRuntimeError(call.name, str(exc))
            events.append(
                build_error_telemetry(
                    call.name,
                    normalized,
                    payload=call.arguments,
                )
            )

    return events


def _new_langgraph_thread_id(agent_name: str) -> str:
    safe_name = (agent_name or "agent").strip() or "agent"
    return f"{safe_name}-{uuid4().hex[:12]}"


class SimpleMemory:
    """Memória de conversação simples (buffer in-memory)."""
    
    def __init__(self, max_messages: int = 10):
        self.max_messages = max_messages
        self.buffer: List[Dict[str, str]] = []
    
    def add_interaction(self, user_input: str, assistant_output: str) -> None:
        """Adiciona uma interação user-assistant ao buffer."""
        self.buffer.append({"role": "user", "content": user_input})
        self.buffer.append({"role": "assistant", "content": assistant_output})
        
        # Limita tamanho do buffer
        if len(self.buffer) > self.max_messages * 2:  # *2 porque são pares user+assistant
            self.buffer = self.buffer[-(self.max_messages * 2):]

    def add_user_message(self, content: str) -> None:
        """Compatibilidade: adiciona apenas uma mensagem de usuário ao buffer."""
        self.buffer.append({"role": "user", "content": content})
        if len(self.buffer) > self.max_messages * 2:
            self.buffer = self.buffer[-(self.max_messages * 2):]

    def add_assistant_message(self, content: str) -> None:
        """Compatibilidade: adiciona apenas uma mensagem de assistente ao buffer."""
        self.buffer.append({"role": "assistant", "content": content})
        if len(self.buffer) > self.max_messages * 2:
            self.buffer = self.buffer[-(self.max_messages * 2):]
    
    def get_history_text(self) -> str:
        """Retorna histórico formatado como texto."""
        if not self.buffer:
            return ""

        lines = ["## Histórico de conversação:"]
        for msg in self.buffer:
            role = "Usuário" if msg["role"] == "user" else "Assistente"
            content = msg["content"]
            truncated = content[:200]
            suffix = "..." if len(content) > 200 else ""
            lines.append(f"{role}: {truncated}{suffix}")

        return "\n".join(lines)
    
    def clear(self) -> None:
        """Limpa o buffer."""
        self.buffer = []
    
    def __len__(self) -> int:
        return len(self.buffer) // 2  # Número de pares de interação


class BaseAgent:
    """
    Classe base para todos os agentes usando create_agent.
    
    NOVO: Suporta memória de conversação opcional para manter contexto entre chamadas.
    """

    def __init__(
        self, 
        llm: Any, 
        tools: List[Any], 
        system_prompt: str,
        timeout_seconds: Optional[int] = None,
        use_memory: bool = False,
        memory_key: str = "chat_history",
        tool_timeout_seconds: Optional[int] = 15,
    ):
        self.llm           = llm
        self.capabilities  = getattr(llm, "_brin_capabilities", None)
        self.tools         = tools
        self.system_prompt = system_prompt
        self.timeout_seconds = timeout_seconds
        self.tool_timeout_seconds = tool_timeout_seconds
        self.use_memory    = use_memory
        self.memory_key    = memory_key
        self.tool_runtime_events: List[ToolCallTelemetry] = []
        self.prompt_artifacts: List[Dict[str, Any]] = []
        self.pending_prompt_tool_results: Dict[str, Any] = {}
        self.pending_llm_usage_metadata: Dict[str, Any] = {}
        self.context_reset_events: List[Dict[str, Any]] = []
        self.last_invoke_mode: str = "uninitialized"
        self.langgraph_backend = "langgraph"
        self.langgraph_graph_class = "uninitialized"
        self.langgraph_checkpointer = InMemorySaver() if use_memory else None
        self.langgraph_thread_id = _new_langgraph_thread_id(self.__class__.__name__)
        
        # NOVO: Inicializa memória simples se habilitada
        self.memory: Optional[SimpleMemory] = None
        if use_memory:
            self.memory = SimpleMemory(max_messages=10)  # Últimas 10 interações (adequado para loops de código)
            log.debug(f"  💾 Memória habilitada para {self.__class__.__name__}")

        self.supports_native_tools = True if self.capabilities is None else self.capabilities.supports_tools
        if tools and not self.supports_native_tools:
            log.warning(
                f"  ⚠️  {self.__class__.__name__}: modelo sem suporte a tools nativo; "
                f"ativando fallback determinístico para tools ({len(tools)} registradas)."
            )

        if self.capabilities:
            cap = self.capabilities
            log.info(
                f"  🧩 Capabilities: tools={cap.supports_tools} "
                f"json_mode={cap.supports_json_mode} "
                f"prefill={cap.supports_prefill_assistant}"
            )

        self._rebuild_agent(system_prompt)

    def _rebuild_agent(self, system_prompt: str) -> None:
        tools_for_agent = self.tools if self.supports_native_tools else []
        create_kwargs = {
            "model": self.llm,
            "tools": tools_for_agent,
            "system_prompt": system_prompt,
            "name": self.__class__.__name__,
        }
        if self.langgraph_checkpointer is not None:
            create_kwargs["checkpointer"] = self.langgraph_checkpointer

        self.agent = create_agent(
            **create_kwargs,
        )
        self.langgraph_graph_class = type(self.agent).__name__

    def _langgraph_invoke_config(self) -> Optional[Dict[str, Any]]:
        if self.langgraph_checkpointer is None:
            return None
        return {
            "configurable": {
                "thread_id": self.langgraph_thread_id,
            }
        }

    # Maximum number of LangGraph node transitions per agent invocation.
    # Each tool call consumes 2 transitions (tool_node + llm_node), so 16 ≈ 8 tool calls.
    AGENT_RECURSION_LIMIT = 16

    def _invoke_agent_graph(self, input_data: dict) -> Any:
        config = self._langgraph_invoke_config() or {}
        config.setdefault("recursion_limit", self.AGENT_RECURSION_LIMIT)
        try:
            return self.agent.invoke(input_data, config=config)
        except TypeError as exc:
            if "config" not in str(exc):
                raise
            return self.agent.invoke(input_data)

    def can_use_agentic_tools(self) -> bool:
        return (
            bool(getattr(self, "supports_native_tools", False))
            and bool(getattr(self, "tools", []))
            and getattr(self, "agent", None) is not None
        )

    def _invoke_llm_messages(self, messages: list[Any]) -> Any:
        """Invoca o LLM diretamente, com retry automático para falhas transientes."""
        timeout_seconds = getattr(self, "timeout_seconds", None)
        # with_retry cobre rate-limits e erros 5xx do provider sem alterar semântica
        if hasattr(self.llm, "with_retry"):
            llm_invocable = self.llm.with_retry(
                stop_after_attempt=3,
                wait_exponential_jitter=True,
            )
        else:
            llm_invocable = self.llm
        if timeout_seconds and timeout_seconds > 0:
            with timeout_context(timeout_seconds):
                response = llm_invocable.invoke(messages)
        else:
            response = llm_invocable.invoke(messages)
        self._capture_llm_usage_metadata(response)
        return response

    def _llm_meta(self) -> Dict[str, Any]:
        meta = getattr(self.llm, "_brin_model_meta", None)
        return dict(meta or {}) if isinstance(meta, dict) else {}

    def _llm_provider(self) -> Optional[str]:
        meta = self._llm_meta()
        provider = (
            meta.get("provider")
            or getattr(self.llm, "_brin_provider", None)
            or getattr(self.llm, "provider", None)
        )
        return str(provider) if provider else None

    def _llm_model_name(self) -> Optional[str]:
        meta = self._llm_meta()
        model_name = (
            meta.get("model_name")
            or getattr(self.llm, "_brin_model_name", None)
            or getattr(self.llm, "model_name", None)
            or getattr(self.llm, "model", None)
        )
        return str(model_name) if model_name else None

    def _openrouter_base_url(self) -> str:
        meta = self._llm_meta()
        return str(
            meta.get("openrouter_url")
            or getattr(self.llm, "_brin_openrouter_url", None)
            or getattr(self.llm, "openrouter_api_base", None)
            or "https://openrouter.ai/api/v1"
        )

    def _should_lookup_openrouter_generation_usage(self) -> bool:
        value = str(os.environ.get("BRIN_OPENROUTER_GENERATION_LOOKUP", "1")).strip().lower()
        return value not in {"0", "false", "no", "off"}

    def _capture_llm_usage_metadata(self, response: Any) -> None:
        provider = self._llm_provider()
        model_name = self._llm_model_name()
        usage = extract_llm_usage_metadata(
            response,
            provider=provider,
            model_name=model_name,
        )

        if (
            (provider or "").lower() == "openrouter"
            and usage
            and not usage.get("cost_available")
            and usage.get("generation_id")
            and self._should_lookup_openrouter_generation_usage()
        ):
            lookup = fetch_openrouter_generation_usage(
                str(usage.get("generation_id")),
                base_url=self._openrouter_base_url(),
                retries=2,
            )
            usage = merge_usage_metadata(usage, lookup)

        self.pending_llm_usage_metadata = usage or {}

    def _capture_llm_usage_from_agent_result(self, result: Any) -> None:
        if not isinstance(result, dict):
            return
        messages = result.get("messages")
        if not isinstance(messages, list):
            return
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) or getattr(msg, "type", None) == "ai":
                self._capture_llm_usage_metadata(msg)
                return

    def _consume_pending_llm_usage_metadata(self) -> Dict[str, Any]:
        usage = dict(getattr(self, "pending_llm_usage_metadata", {}) or {})
        self.pending_llm_usage_metadata = {}
        return usage

    def _record_tool_runtime_events(self, events: List[ToolCallTelemetry]) -> None:
        if not events:
            return

        self.tool_runtime_events.extend(events)
        for event in events:
            if event.status == "success":
                log.info(
                    f"  🔧 Tool '{event.tool_name}' executado "
                    f"({event.latency_ms}ms, payload={event.payload_bytes}B)"
                )
            else:
                log.warning(
                    f"  ⚠️  Tool '{event.tool_name}' falhou "
                    f"[{event.error_type}]: {event.error_message}"
                )

    def _record_native_tool_events_from_result(self, result: Any) -> None:
        """Best-effort: captura ToolMessage(s) emitidas pelo runtime agentic nativo."""
        if not isinstance(result, dict):
            return
        messages = result.get("messages")
        if not isinstance(messages, list):
            return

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

        self._record_tool_runtime_events(events)

    def invoke_registered_tool(
        self,
        tool: Any,
        arguments: Dict[str, Any],
        *,
        execution_mode: str = "deterministic_prompt_context",
    ) -> Any:
        """Executa uma tool registrada e registra telemetria estruturada."""
        tool_name = getattr(tool, "name", tool.__class__.__name__)
        try:
            result = execute_tool_call(
                tool,
                arguments,
                timeout_seconds=self.tool_timeout_seconds,
                execution_mode=execution_mode,
            )
        except Exception as exc:
            normalized = exc if isinstance(exc, ToolRuntimeError) else ToolRuntimeError(tool_name, str(exc))
            self._record_tool_runtime_events([
                build_error_telemetry(
                    tool_name,
                    normalized,
                    payload=arguments,
                    execution_mode=execution_mode,
                )
            ])
            raise normalized

        self._record_tool_runtime_events([result.telemetry])
        self._record_prompt_tool_result(tool_name, arguments, result.output)
        return result.output

    def _normalize_tool_result_for_artifact(self, value: Any) -> Any:
        """Converte outputs de tools para um formato JSON-friendly e compacto."""
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if isinstance(value, str):
            stripped = value.strip()
            if stripped and stripped[0] in "{[":
                try:
                    return self._normalize_tool_result_for_artifact(json.loads(stripped))
                except Exception:
                    pass
            return value if len(value) <= 4000 else value[:4000] + "\n...[truncated]"
        if isinstance(value, dict):
            normalized: Dict[str, Any] = {}
            for key, item in list(value.items())[:20]:
                normalized[str(key)] = self._normalize_tool_result_for_artifact(item)
            return normalized
        if isinstance(value, list):
            return [self._normalize_tool_result_for_artifact(item) for item in value[:20]]
        return str(value)

    def _record_prompt_tool_result(self, tool_name: str, arguments: Dict[str, Any], output: Any) -> None:
        entry = {
            "arguments": dict(arguments or {}),
            "output": self._normalize_tool_result_for_artifact(output),
        }
        existing = self.pending_prompt_tool_results.get(tool_name)
        if existing is None:
            self.pending_prompt_tool_results[tool_name] = entry
        elif isinstance(existing, list):
            existing.append(entry)
        else:
            self.pending_prompt_tool_results[tool_name] = [existing, entry]

    def _consume_pending_prompt_tool_results(self) -> Dict[str, Any]:
        tool_results = dict(getattr(self, "pending_prompt_tool_results", {}) or {})
        self.pending_prompt_tool_results = {}
        return tool_results

    def set_system_prompt(self, system_prompt: str) -> None:
        """Atualiza system prompt e recompõe agente (necessário para prompts dinâmicos)."""
        self.system_prompt = system_prompt
        self._rebuild_agent(system_prompt)

    def set_thread_id(self, thread_id: str) -> None:
        """Define o thread_id do LangGraph para isolar memória por snapshot ou tarefa.

        Útil quando o mesmo agente processa múltiplos snapshots sequencialmente:
        chamar set_thread_id() entre snapshots garante que o InMemorySaver não
        vaze contexto de um snapshot para outro.
        """
        self.langgraph_thread_id = thread_id
        log.debug(f"  🔑 {self.__class__.__name__}: thread_id atualizado → {thread_id}")

    def invoke(self, input_data: dict) -> Any:
        """
        Invoca o agente com input_data.
        
        Se memória estiver habilitada, adiciona histórico ao contexto.
        """
        try:
            # NOVO: Adiciona histórico de memória ao prompt se habilitado
            if self.use_memory and self.memory is not None and len(self.memory) > 0:
                history_text = self.memory.get_history_text()
                # Adiciona histórico ao input
                original_input = input_data.get("input", "")
                input_data["input"] = f"{history_text}\n\n## Pergunta atual:\n{original_input}"
            
            # Aplica timeout se configurado
            if self.timeout_seconds and self.timeout_seconds > 0:
                with timeout_context(self.timeout_seconds):
                    result = self._invoke_agent_graph(input_data)
            else:
                result = self._invoke_agent_graph(input_data)

            self._record_native_tool_events_from_result(result)
            self._capture_llm_usage_from_agent_result(result)

            if not result:
                raise Exception("Agente retornou resultado vazio")

            # Extrai resposta
            response_content = self._extract_response(result)
            
            # NOVO: Salva na memória se habilitado
            if self.use_memory and self.memory is not None:
                user_input = input_data.get("input", "")
                # Remove histórico adicionado se foi injetado
                if "## Pergunta atual:" in user_input:
                    user_input = user_input.split("## Pergunta atual:")[-1].strip()
                
                self.memory.add_interaction(user_input, response_content)
                log.debug(f"  💾 Contexto salvo na memória ({len(self.memory)} interações)")
            
            return response_content

        except ValidationError as e:
            # Pydantic validation error - geralmente significa que o LLM retornou None
            error_msg = "LLM retornou resposta inválida (ValidationError) - possível timeout, sobrecarga ou erro do modelo"
            log.error(f"\n❌ {error_msg}")
            log.error(f"   Detalhes: {str(e)[:200]}")
            raise Exception(error_msg)

        except TimeoutError as e:
            error_msg = f"Timeout ({self.timeout_seconds}s): {str(e)}"
            log.error(f"\n⏱️  {error_msg}")
            raise Exception(error_msg)

        except Exception as e:
            error_trace = traceback.format_exc()
            print(f"\n{'='*80}")
            print(f"❌ ERRO NO AGENTE [{self.__class__.__name__}]:")
            print(f"   Tipo: {type(e).__name__}")
            print(f"   Mensagem: {str(e)}")
            print(f"   Input: {str(input_data)[:200]}...")
            print(f"\n📋 Traceback completo:")
            print(error_trace)
            print(f"{'='*80}\n")
            raise Exception(f"Erro no agente ({type(e).__name__}): {str(e)}")

    def invoke_with_optional_tools(self, user_input: str, system_prompt: Optional[str] = None) -> str:
        """
        Invoca com tool-calling nativo quando suportado; caso contrário faz fallback direto.
        """
        return self.invoke_agentic_or_direct(user_input, system_prompt=system_prompt)

    def invoke_agentic_or_direct(self, user_input: str, system_prompt: Optional[str] = None) -> str:
        """Prefer LangGraph/create_agent invocation, with direct chat fallback.

        Deterministic prompt-context tools may already have been executed before
        this call. Native tools remain available here, but the caller's prompt
        should instruct the model to call them only with complete arguments.
        """
        current_system_prompt = getattr(self, "system_prompt", None)
        if (
            system_prompt
            and current_system_prompt is not None
            and system_prompt != current_system_prompt
            and getattr(self, "tools", None) is not None
        ):
            self.set_system_prompt(system_prompt)

        if self.can_use_agentic_tools():
            try:
                self.last_invoke_mode = "agentic_tool_loop"
                return self.invoke({"input": user_input})
            except Exception as e:
                log.warning(f"  ⚠️  Falha no agent com tools nativas, fallback para chat direto: {e}")

        messages = []
        if system_prompt or getattr(self, "system_prompt", ""):
            messages.append(SystemMessage(content=system_prompt or getattr(self, "system_prompt", "")))
        messages.append(HumanMessage(content=user_input))
        self.last_invoke_mode = "direct_llm"
        raw = self._invoke_llm_messages(messages)
        content = raw.content if hasattr(raw, "content") else str(raw)
        if content is None:
            content = ""
        elif isinstance(content, list):
            content = "\n".join(str(part) for part in content)
        elif not isinstance(content, str):
            content = str(content)
        self._record_tool_runtime_events(
            _execute_text_tool_calls(
                content,
                getattr(self, "tools", []),
                timeout_seconds=getattr(self, "tool_timeout_seconds", 15),
            )
        )
        return content
    
    def _extract_response(self, result: Any) -> str:
        """Extrai resposta de diferentes formatos de resultado do agent."""
        if isinstance(result, dict) and "messages" in result:
            messages = result["messages"]
            for msg in reversed(messages):
                if isinstance(msg, AIMessage):
                    content = msg.content
                    # Valida que o conteúdo não é None
                    if content is None:
                        raise Exception("LLM retornou conteúdo vazio (None) - possível timeout ou erro do modelo")
                    
                    # Log para debug (primeiros 300 chars)
                    log.debug(f"  📨 AIMessage.content (primeiros 300 chars): {str(content)[:300]}")
                    
                    self._record_tool_runtime_events(
                        _execute_text_tool_calls(
                            content,
                            self.tools,
                            timeout_seconds=self.tool_timeout_seconds,
                        )
                    )
                    return content
            raise Exception("Nenhuma AIMessage encontrada no resultado")

        elif isinstance(result, dict) and "output" in result:
            output = result["output"]
            if output is None:
                raise Exception("LLM retornou output vazio (None)")
            self._record_tool_runtime_events(
                _execute_text_tool_calls(
                    output,
                    self.tools,
                    timeout_seconds=self.tool_timeout_seconds,
                )
            )
            return output

        elif hasattr(result, "content"):
            if result.content is None:
                raise Exception("LLM retornou conteúdo vazio (None)")
            self._record_tool_runtime_events(
                _execute_text_tool_calls(
                    result.content,
                    self.tools,
                    timeout_seconds=self.tool_timeout_seconds,
                )
            )
            return result.content

        return str(result)
    
    def clear_memory(self, *, reason: str = "manual", emit_log: bool = True, reset_thread_id: bool = True) -> None:
        """Limpa memória de conversação (se habilitada) e registra o reset.

        Args:
            reset_thread_id: Se True (padrão), cria novo thread_id para isolar contexto.
                Passe False quando o agente deve manter o mesmo thread do snapshot —
                ex: iterações de retry dentro da mesma tentativa de correção.
        """
        interaction_count_before = len(self.memory) if self.memory is not None else 0
        previous_thread_id = self.langgraph_thread_id if self.langgraph_checkpointer is not None else None
        if self.memory is not None:
            self.memory.clear()
        if self.langgraph_checkpointer is not None and reset_thread_id:
            self.langgraph_thread_id = _new_langgraph_thread_id(self.__class__.__name__)
        current_thread_id = self.langgraph_thread_id if self.langgraph_checkpointer is not None else None
        self.context_reset_events.append({
            "timestamp": datetime.now().isoformat(),
            "agent_name": self.__class__.__name__,
            "reason": reason,
            "interaction_count_before": interaction_count_before,
            "interaction_count_after": len(self.memory) if self.memory is not None else 0,
            "previous_thread_id": previous_thread_id,
            "current_thread_id": current_thread_id,
        })
        if emit_log:
            log.debug(
                f"  🗑️  Contexto conversacional resetado para {self.__class__.__name__} "
                f"(reason={reason}, interactions_before={interaction_count_before})"
            )

    def clear_tool_runtime_events(self) -> None:
        """Limpa telemetria acumulada do runtime de tools."""
        self.tool_runtime_events = []

    def record_prompt_artifact(
        self,
        *,
        kind: str,
        system_prompt: str,
        user_prompt: str,
        prefill: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Registra o prompt compilado enviado ao modelo para replay/auditoria."""
        if not hasattr(self, "prompt_artifacts"):
            self.prompt_artifacts = []
        self.pending_llm_usage_metadata = {}
        artifact_id = uuid4().hex[:12]
        artifact = {
            "artifact_id": artifact_id,
            "kind": kind,
            "timestamp": datetime.now().isoformat(),
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "prefill": prefill or "",
            "metadata": dict(metadata or {}),
            "response_text": "",
            "response_chars": 0,
            "response_metadata": {},
            "tool_results": self._consume_pending_prompt_tool_results(),
        }
        self.prompt_artifacts.append(artifact)
        return artifact_id

    def record_prompt_response(
        self,
        artifact_id: Optional[str],
        response_text: Any,
        *,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Anexa a resposta observada do modelo a um prompt previamente registrado."""
        if not artifact_id:
            return

        if response_text is None:
            normalized = ""
        elif isinstance(response_text, list):
            normalized = "\n".join(str(part) for part in response_text)
        elif not isinstance(response_text, str):
            normalized = str(response_text)
        else:
            normalized = response_text

        for artifact in reversed(getattr(self, "prompt_artifacts", [])):
            if artifact.get("artifact_id") != artifact_id:
                continue
            artifact["response_text"] = normalized
            artifact["response_chars"] = len(normalized)
            usage = self._consume_pending_llm_usage_metadata()
            if usage:
                artifact["llm_usage"] = usage
                artifact["cost"] = usage_to_cost_block(usage)
                artifact.setdefault("response_metadata", {})["llm_usage"] = usage
                artifact.setdefault("response_metadata", {})["cost"] = artifact["cost"]
            if metadata:
                artifact.setdefault("response_metadata", {}).update(dict(metadata))
            return

    def clear_prompt_artifacts(self) -> None:
        """Limpa prompts observados desde a ultima tentativa."""
        self.prompt_artifacts = []
        self.pending_prompt_tool_results = {}
        self.pending_llm_usage_metadata = {}

    def consume_prompt_artifacts(self) -> List[Dict[str, Any]]:
        """Retorna prompts observados e limpa o buffer local."""
        artifacts = list(getattr(self, "prompt_artifacts", []))
        self.clear_prompt_artifacts()
        return artifacts

    def clear_context_reset_events(self) -> None:
        """Limpa eventos de reset de contexto conversacional."""
        self.context_reset_events = []

    def get_context_reset_summary(self) -> dict:
        """Resumo dos resets de contexto ocorridos desde o último consumo."""
        events = list(getattr(self, "context_reset_events", []))
        return {
            "reset_count": len(events),
            "events": events,
        }

    def consume_context_reset_summary(self) -> dict:
        """Retorna e limpa eventos de reset de contexto."""
        summary = self.get_context_reset_summary()
        self.clear_context_reset_events()
        return summary
    
    def get_memory_summary(self) -> dict:
        """Retorna resumo da memória atual."""
        if self.memory is None and self.langgraph_checkpointer is None:
            return {"enabled": False}

        return {
            "enabled": True,
            "backend": (
                "simple_buffer+langgraph_checkpointer"
                if self.memory is not None and self.langgraph_checkpointer is not None
                else "simple_buffer"
                if self.memory is not None
                else "langgraph_checkpointer"
            ),
            "interaction_count": len(self.memory) if self.memory is not None else 0,
            "max_messages": self.memory.max_messages if self.memory is not None else 0,
            "checkpointer_enabled": self.langgraph_checkpointer is not None,
            "thread_id": self.langgraph_thread_id if self.langgraph_checkpointer is not None else None,
        }

    def get_agent_runtime_summary(self) -> dict:
        """Retorna metadados do runtime agentic atual."""
        return {
            "backend": self.langgraph_backend,
            "graph_class": self.langgraph_graph_class,
            "native_tools_enabled": self.supports_native_tools,
            "tool_count": len(self.tools),
            "checkpointer_enabled": self.langgraph_checkpointer is not None,
        }

    def get_tool_runtime_summary(self) -> dict:
        """Retorna resumo agregado das execuções de tool observadas."""
        total_calls = len(self.tool_runtime_events)
        successful_calls = sum(1 for event in self.tool_runtime_events if event.status == "success")
        failed_calls = total_calls - successful_calls
        avg_latency_ms = (
            int(sum(event.latency_ms for event in self.tool_runtime_events) / total_calls)
            if total_calls
            else 0
        )
        tools_by_name: Dict[str, Dict[str, Any]] = {}
        for event in self.tool_runtime_events:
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
            "events": [event.to_dict() for event in self.tool_runtime_events],
        }

    def consume_tool_runtime_summary(self) -> dict:
        """Retorna o resumo atual e limpa a telemetria acumulada."""
        summary = self.get_tool_runtime_summary()
        self.clear_tool_runtime_events()
        return summary
