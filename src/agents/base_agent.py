"""
BaseAgent — classe base para todos os agentes do sistema.

Usa create_agent do LangChain e expõe o método invoke padronizado,
exatamente como definido no base_agent.py original do projeto.

Suporta timeout opcional para chamadas LLM.
NOVO: Suporta memória de conversação opcional (simples buffer in-memory).
"""

from __future__ import annotations

import json
import re
import traceback
from typing import Any, List, Optional, Dict

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

from src.utils.logger import log
from src.utils.timeout import timeout_context, TimeoutError


_JSON_TOOL_CALL_RE = re.compile(
    r'\{[^{}]*"name"\s*:\s*"([^"]+)"[^{}]*"arguments"\s*:\s*(\{.*?\})[^{}]*\}',
    re.DOTALL,
)


def _execute_text_tool_calls(text: str, tools: List[Any]) -> bool:
    """Executa tool calls retornados como texto JSON pelo modelo."""
    tool_map = {t.name: t for t in tools if hasattr(t, "name")}
    executed = False

    candidates = []
    stripped = text.strip()
    if stripped.startswith("{"):
        candidates.append(stripped)
    for m in _JSON_TOOL_CALL_RE.finditer(text):
        candidates.append(m.group(0))

    for raw in candidates:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            try:
                name_m = re.search(r'"name"\s*:\s*"([^"]+)"', raw)
                args_m = re.search(r'"arguments"\s*:\s*(\{[\s\S]*\})', raw)
                if name_m and args_m:
                    obj = {"name": name_m.group(1), "arguments": json.loads(args_m.group(1))}
                else:
                    continue
            except Exception:
                continue

        name = obj.get("name") or obj.get("tool")
        args = obj.get("arguments") or obj.get("input") or {}
        if name and name in tool_map:
            try:
                tool_map[name].invoke(args)
                log.info(f"  🔧 Tool '{name}' executado via texto JSON.")
                executed = True
            except Exception as e:
                log.warning(f"  ⚠️  Erro ao executar tool '{name}': {e}")

    return executed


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
    
    def get_history_text(self) -> str:
        """Retorna histórico formatado como texto."""
        if not self.buffer:
            return ""
        
        lines = ["## Histórico de conversação:"]
        for msg in self.buffer:
            role = "Usuário" if msg["role"] == "user" else "Assistente"
            content = msg["content"][:200]  # Limita tamanho
            lines.append(f"{role}: {content}...")
        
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
        memory_key: str = "chat_history"
    ):
        self.llm           = llm
        self.tools         = tools
        self.system_prompt = system_prompt
        self.timeout_seconds = timeout_seconds
        self.use_memory    = use_memory
        self.memory_key    = memory_key
        
        # NOVO: Inicializa memória simples se habilitada
        self.memory: Optional[SimpleMemory] = None
        if use_memory:
            self.memory = SimpleMemory(max_messages=5)  # Últimas 5 interações
            log.debug(f"  💾 Memória habilitada para {self.__class__.__name__}")

        self.agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt=system_prompt,
        )

    def invoke(self, input_data: dict) -> Any:
        """
        Invoca o agente com input_data.
        
        Se memória estiver habilitada, adiciona histórico ao contexto.
        """
        try:
            # NOVO: Adiciona histórico de memória ao prompt se habilitado
            if self.use_memory and self.memory and len(self.memory) > 0:
                history_text = self.memory.get_history_text()
                # Adiciona histórico ao input
                original_input = input_data.get("input", "")
                input_data["input"] = f"{history_text}\n\n## Pergunta atual:\n{original_input}"
            
            # Aplica timeout se configurado
            if self.timeout_seconds and self.timeout_seconds > 0:
                with timeout_context(self.timeout_seconds):
                    result = self.agent.invoke(input_data)
            else:
                result = self.agent.invoke(input_data)

            if not result:
                raise Exception("Agente retornou resultado vazio")

            # Extrai resposta
            response_content = self._extract_response(result)
            
            # NOVO: Salva na memória se habilitado
            if self.use_memory and self.memory:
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
                    
                    _execute_text_tool_calls(content, self.tools)
                    return content
            raise Exception("Nenhuma AIMessage encontrada no resultado")

        elif isinstance(result, dict) and "output" in result:
            output = result["output"]
            if output is None:
                raise Exception("LLM retornou output vazio (None)")
            return output

        elif hasattr(result, "content"):
            if result.content is None:
                raise Exception("LLM retornou conteúdo vazio (None)")
            _execute_text_tool_calls(result.content, self.tools)
            return result.content

        return str(result)
    
    def clear_memory(self) -> None:
        """Limpa memória de conversação (se habilitada)."""
        if self.memory:
            self.memory.clear()
            log.debug(f"  🗑️  Memória limpa para {self.__class__.__name__}")
    
    def get_memory_summary(self) -> dict:
        """Retorna resumo da memória atual."""
        if not self.memory:
            return {"enabled": False}
        
        return {
            "enabled": True,
            "interaction_count": len(self.memory),
            "max_messages": self.memory.max_messages,
        }
