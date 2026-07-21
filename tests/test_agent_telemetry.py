import time
import threading

import pytest

from src.agents.agent_telemetry import invoke_react_with_recovery
from src.utils.timeout import TimeoutError


class SlowAgent:
    def invoke(self, payload, config=None):
        time.sleep(2)
        return {"messages": []}


class DummyLlm:
    def invoke(self, messages):
        return None


def test_invoke_react_with_recovery_honors_timeout():
    with pytest.raises(TimeoutError):
        invoke_react_with_recovery(
            SlowAgent(),
            DummyLlm(),
            "prompt",
            thread_id="test-timeout",
            timeout_seconds=1,
            agent_label="SlowAgent",
        )


def test_invoke_react_with_recovery_honors_timeout_from_worker_thread():
    raised = []

    def run_in_thread():
        with pytest.raises(TimeoutError):
            invoke_react_with_recovery(
                SlowAgent(),
                DummyLlm(),
                "prompt",
                thread_id="test-worker-timeout",
                timeout_seconds=1,
                agent_label="SlowAgent",
            )
        raised.append(True)

    worker = threading.Thread(target=run_in_thread)
    worker.start()
    worker.join(2)

    assert raised == [True]
