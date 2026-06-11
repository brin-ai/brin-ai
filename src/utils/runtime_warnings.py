"""
Filtros de warnings conhecidos de dependências em runtime.

Mantemos os filtros o mais específicos possível para evitar mascarar avisos
úteis do projeto. Quando uma dependência corrigir o comportamento, este módulo
deve poder ser removido facilmente.
"""

from __future__ import annotations

import warnings

from langchain_core._api.deprecation import LangChainPendingDeprecationWarning


def suppress_known_runtime_warnings() -> None:
    """
    Suprime warnings import-time conhecidos de bibliotecas de terceiros.

    Atualmente cobre um warning do stack LangChain/LangGraph emitido durante o
    import de `langgraph.checkpoint.serde.encrypted`, causado por um `Reviver()`
    interno sem `allowed_objects` explícito.
    """
    warnings.filterwarnings(
        "ignore",
        message=r"The default value of `allowed_objects` will change in a future version\..*",
        category=LangChainPendingDeprecationWarning,
        module=r"langgraph\.checkpoint\.serde\.encrypted",
    )
