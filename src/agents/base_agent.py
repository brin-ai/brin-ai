"""
BaseAgent — classe base para todos os agentes do sistema.

Usa create_agent do LangChain e expõe o método invoke padronizado,
exatamente como definido no base_agent.py original do projeto.
"""

from __future__ import annotations

import json
import re
import traceback
from typing import Any, List

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, SystemMessage

from src.utils.logger import log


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


class BaseAgent:
    """Classe base para todos os agentes usando create_agent."""

    def __init__(self, llm: Any, tools: List[Any], system_prompt: str):
        self.llm           = llm
        self.tools         = tools
        self.system_prompt = system_prompt

        self.agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt=system_prompt,
        )

    def invoke(self, input_data: dict) -> Any:
        try:
            result = self.agent.invoke(input_data)

            if not result:
                raise Exception("Agente retornou resultado vazio")

            if isinstance(result, dict) and "messages" in result:
                messages = result["messages"]
                for msg in reversed(messages):
                    if isinstance(msg, AIMessage):
                        content = msg.content
                        _execute_text_tool_calls(content, self.tools)
                        return content
                raise Exception("Nenhuma AIMessage encontrada no resultado")

            elif isinstance(result, dict) and "output" in result:
                return result["output"]

            elif hasattr(result, "content"):
                _execute_text_tool_calls(result.content, self.tools)
                return result.content

            return str(result)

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
