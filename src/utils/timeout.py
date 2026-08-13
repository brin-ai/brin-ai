"""
Utilitário para execução de código com timeout.

Baseado no approach do gwt-llms-research, fornece wrapper para executar
funções com timeout usando signal (Unix/Linux) ou threading (multiplataforma).
"""

from __future__ import annotations

import signal
import threading
from contextlib import contextmanager
from typing import Any, Callable, Optional


class TimeoutError(Exception):
    """Exceção lançada quando uma operação excede o timeout."""
    pass


@contextmanager
def timeout_context(seconds: int, use_signal: bool = True):
    """
    Context manager para executar código com timeout.
    
    Args:
        seconds: Timeout em segundos
        use_signal: Se True, usa signal.alarm (Unix/Linux only, mais preciso).
                   Se False, usa threading.Timer (multiplataforma).
    
    Raises:
        TimeoutError: Se o código exceder o timeout
    
    Example:
        >>> with timeout_context(5):
        ...     result = slow_function()
    """
    if seconds <= 0:
        yield
        return
    
    if use_signal and hasattr(signal, 'SIGALRM'):
        # Unix/Linux: usa signal (mais eficiente)
        def timeout_handler(signum, frame):
            raise TimeoutError(f"Operation exceeded timeout of {seconds}s")
        
        old_handler = signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(seconds)
        try:
            yield
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    else:
        # Windows ou fallback: usa threading
        timer_expired = threading.Event()
        
        def timeout_handler():
            timer_expired.set()
        
        timer = threading.Timer(seconds, timeout_handler)
        timer.daemon = True
        timer.start()
        
        try:
            yield
            if timer_expired.is_set():
                raise TimeoutError(f"Operation exceeded timeout of {seconds}s")
        finally:
            timer.cancel()


def run_with_timeout(
    func: Callable,
    timeout_seconds: int,
    *args,
    **kwargs
) -> Any:
    """
    Executa função com timeout.
    
    Args:
        func: Função a executar
        timeout_seconds: Timeout em segundos
        *args, **kwargs: Argumentos para a função
    
    Returns:
        Resultado da função
    
    Raises:
        TimeoutError: Se exceder o timeout
    
    Example:
        >>> result = run_with_timeout(llm.invoke, 30, messages=[...])
    """
    with timeout_context(timeout_seconds):
        return func(*args, **kwargs)
