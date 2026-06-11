"""
Compatibilidade mínima para OpenRouter.

O projeto passou a usar a integração oficial `langchain-openrouter`,
conforme a documentação do LangChain. Este módulo existe apenas para
preservar imports locais antigos.
"""

from langchain_openrouter import ChatOpenRouter

__all__ = ["ChatOpenRouter"]
