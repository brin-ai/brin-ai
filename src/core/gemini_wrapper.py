"""
Wrapper Gemini compatível com LangChain.

Integra o SDK google-genai>=1.70.0 (usado no approach baseline)
com a interface LangChain esperada pelos agentes BrinAI.

Baseado em: /home/luciano/Documentos/Github/gwt-llms-research/approach/src/infra/gemini_provider.py
"""

from __future__ import annotations

import os
import logging
from typing import Any, Optional, ClassVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)


def count_tokens_simple(text: str) -> int:
    """
    Contagem simples de tokens baseada em espaços e pontuação.
    Para contagem mais precisa, seria necessário usar um tokenizer específico.
    
    Args:
        text: Texto para contar tokens
        
    Returns:
        Número aproximado de tokens
    """
    words = len(text.split())
    return int(words * 1.3)


class ChatGemini(BaseChatModel):
    """
    Wrapper Gemini compatível com LangChain BaseChatModel.
    
    Usa google-genai SDK (versão do approach baseline) e expõe
    interface compatível com ChatOllama e outros modelos LangChain.
    
    Example:
        >>> from src.core.gemini_wrapper import ChatGemini
        >>> llm = ChatGemini(model="gemini-2.5-flash")
        >>> result = llm.invoke("Hello!")
    """
    
    # Mapeamento de nomes amigáveis para nomes da API (ClassVar para Pydantic)
    MODEL_MAPPING: ClassVar[dict[str, str]] = {
        "gemini-2.5-flash": "gemini-2.5-flash",
        "gemini-2.5-pro": "gemini-2.5-pro", 
        "gemini-2.0-flash": "gemini-2.0-flash",
        "gemini-1.5-flash": "gemini-1.5-flash",
        "gemini-1.5-pro": "gemini-1.5-pro",
    }
    
    model: str
    """Nome do modelo Gemini (ex: 'gemini-2.5-flash')"""
    
    google_api_key: Optional[str] = None
    """Chave da API Google. Se None, busca de GEMINI_API_KEY no .env"""
    
    temperature: float = 0.7
    """Temperatura para geração (0.0-1.0)"""
    
    max_output_tokens: int = 2048
    """Máximo de tokens na resposta"""
    
    top_p: float = 0.95
    """Top-p sampling"""
    
    top_k: int = 40
    """Top-k sampling"""
    
    _client: Optional[Any] = None
    """Cliente Gemini (lazy initialization)"""
    
    class Config:
        """Pydantic configuration"""
        arbitrary_types_allowed = True
    
    def __init__(self, **kwargs):
        """Inicializa ChatGemini com parâmetros."""
        super().__init__(**kwargs)
        
    @property
    def _llm_type(self) -> str:
        """Retorna tipo do LLM para LangChain."""
        return "gemini"
    
    @property
    def client(self) -> genai.Client:
        """Lazy initialization do cliente Gemini."""
        if self._client is None:
            # Carrega .env
            from dotenv import load_dotenv
            load_dotenv()
            
            # Obter API key
            api_key = self.google_api_key or os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError(
                    "GEMINI_API_KEY não encontrada no arquivo .env. "
                    "Adicione: GEMINI_API_KEY='sua-chave-aqui'"
                )
            
            self._client = genai.Client(api_key=api_key)
            logger.info(f"Gemini client initialized for model: {self.model}")
        
        return self._client
    
    def _get_api_model_name(self, model_name: str) -> str:
        """
        Converte nome amigável para nome da API.
        
        Args:
            model_name: Nome amigável (ex: "gemini-2.5-flash")
            
        Returns:
            Nome da API do Gemini
        """
        return self.MODEL_MAPPING.get(model_name, model_name)
    
    def _messages_to_prompt(self, messages: list[BaseMessage]) -> str:
        """
        Converte mensagens LangChain para prompt texto.
        
        Args:
            messages: Lista de mensagens LangChain
            
        Returns:
            Prompt em formato texto
        """
        prompt_parts = []
        
        for message in messages:
            if isinstance(message, SystemMessage):
                prompt_parts.append(f"System: {message.content}")
            elif isinstance(message, HumanMessage):
                prompt_parts.append(f"User: {message.content}")
            elif isinstance(message, AIMessage):
                prompt_parts.append(f"Assistant: {message.content}")
            else:
                prompt_parts.append(str(message.content))
        
        return "\n\n".join(prompt_parts)

    def _extract_text_from_response(self, response: Any) -> str:
        """Extrai texto do response Gemini com fallback para estruturas alternativas."""
        if response is None:
            return ""

        text = getattr(response, "text", None)
        if isinstance(text, str) and text.strip():
            return text

        candidates = getattr(response, "candidates", None)
        if candidates:
            for candidate in candidates:
                content = getattr(candidate, "content", None)
                parts = getattr(content, "parts", None) if content is not None else None
                if not parts:
                    continue
                chunks: list[str] = []
                for part in parts:
                    part_text = getattr(part, "text", None)
                    if part_text:
                        chunks.append(str(part_text))
                joined = "".join(chunks).strip()
                if joined:
                    return joined

        for attr in ("output_text", "response_text"):
            value = getattr(response, attr, None)
            if isinstance(value, str) and value.strip():
                return value

        if isinstance(text, str):
            return text
        return ""
    
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """
        Gera resposta do Gemini (implementação LangChain).
        
        Args:
            messages: Lista de mensagens
            stop: Sequências de parada (não usado no Gemini)
            run_manager: Gerenciador de execução LangChain
            **kwargs: Parâmetros adicionais
            
        Returns:
            ChatResult com a resposta gerada
        """
        # Converter mensagens para prompt
        prompt = self._messages_to_prompt(messages)
        
        # Obter nome da API
        api_model_name = self._get_api_model_name(self.model)
        
        # Configuração de geração
        config = types.GenerateContentConfig(
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            max_output_tokens=self.max_output_tokens,
        )
        
        try:
            # Chamar Gemini
            logger.debug(f"Calling Gemini {api_model_name}...")
            response = self.client.models.generate_content(
                model=api_model_name,
                contents=prompt,
                config=config
            )
            
            # Extrair texto com fallback para respostas parciais/estruturadas
            text = self._extract_text_from_response(response)
            if not isinstance(text, str):
                text = str(text) if text is not None else ""
            if not text.strip():
                logger.warning("Gemini returned empty content; using empty string fallback.")
            
            # Criar mensagem de resposta
            message = AIMessage(content=text)
            
            # Criar geração
            generation = ChatGeneration(message=message)
            
            # Log tokens (aproximado)
            input_tokens = count_tokens_simple(prompt)
            output_tokens = count_tokens_simple(text)
            logger.debug(
                f"Gemini response: {output_tokens} tokens "
                f"(input: {input_tokens}, total: {input_tokens + output_tokens})"
            )
            
            return ChatResult(generations=[generation])
            
        except Exception as e:
            logger.error(f"Gemini call failed: {e}")
            raise
    
    def test_connection(self) -> bool:
        """
        Testa conexão com o modelo.
        
        Returns:
            True se modelo está disponível, False caso contrário
        """
        try:
            api_model_name = self._get_api_model_name(self.model)
            
            response = self.client.models.generate_content(
                model=api_model_name,
                contents="Hello"
            )
            
            logger.info(f"✓ Gemini model {self.model} is available")
            return True
            
        except Exception as e:
            logger.error(f"✗ Gemini model {self.model} not available: {e}")
            return False
