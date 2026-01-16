# =============================================================================
# agents/base_agent.py - Base para todos os agentes (COM LOGGING MELHORADO)
# =============================================================================

from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, AIMessage
from typing import List, Any
import traceback


class BaseAgent:
    """Classe base para todos os agentes usando create_agent"""
    
    def __init__(self, llm, tools:  List[Any], system_prompt: str):
        """
        Inicializa agente usando create_agent do LangChain
        
        Args:
            llm:  Modelo LLM (Ollama, OpenAI, etc)
            tools: Lista de tools disponíveis
            system_prompt: Prompt de sistema do agente
        """
        self.llm = llm
        self.tools = tools
        self.system_prompt = system_prompt
        
        # Criar agente usando LangChain
        self.agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt=system_prompt
        )
    
    def invoke(self, input_data: dict) -> Any:
        """
        Executa o agente com input fornecido (COM LOGGING DETALHADO)
        
        Args:
            input_data: Input para o agente (deve conter 'messages')
            
        Returns:
            Conteúdo da última mensagem AI gerada
            
        Raises:
            Exception: Se o agente falhar completamente
        """
        try:  
            result = self.agent.invoke(input_data)
            
            # Verificar se resultado está vazio
            if not result:  
                raise Exception("Agente retornou resultado vazio")
            
            # =====================================================================
            # CORREÇÃO PRINCIPAL: Extrair corretamente o conteúdo da mensagem AI
            # =====================================================================
            
            # Resultado do create_agent vem como:  {'messages': [HumanMessage, AIMessage, ...]}
            if isinstance(result, dict) and 'messages' in result:
                messages = result['messages']
                
                # Pegar a ÚLTIMA mensagem AI (resposta do agente)
                for msg in reversed(messages):
                    if isinstance(msg, AIMessage):
                        # Retornar o conteúdo textual da mensagem
                        return msg.content
                
                # Se não encontrou AIMessage, retornar todas as mensagens
                raise Exception("Nenhuma AIMessage encontrada no resultado")
            
            # Se result for dict com 'output', extrair
            elif isinstance(result, dict) and 'output' in result:  
                return result['output']
            
            # Se for uma mensagem direta
            elif hasattr(result, 'content'):
                return result.content
            
            # Fallback: converter para string
            return str(result)
        
        except Exception as e:  
            # Logging detalhado do erro
            error_trace = traceback.format_exc()
            print(f"\n{'='*80}")
            print(f"❌ ERRO NO AGENTE:")
            print(f"   Tipo: {type(e).__name__}")
            print(f"   Mensagem: {str(e)}")
            print(f"   Input: {str(input_data)[:200]}...")
            print(f"\n📋 Traceback completo:")
            print(error_trace)
            print(f"{'='*80}\n")
            
            # Re-raise com mensagem mais descritiva
            raise Exception(f"Erro no agente ({type(e).__name__}): {str(e)}")