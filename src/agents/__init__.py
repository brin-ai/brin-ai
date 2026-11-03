"""Pacote de agentes do brin-ai.

A supressão de warnings conhecidos do stack LangChain/LangGraph é aplicada aqui,
no import do pacote, cobrindo qualquer import de submódulo de agente. (Antes vivia
no topo do removido `base_agent.py`.)
"""

from src.utils.runtime_warnings import suppress_known_runtime_warnings

suppress_known_runtime_warnings()
