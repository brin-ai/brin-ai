"""Audit logger estruturado para decisões de execução."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from src.core.policy_engine import PolicyAction, PolicyDecision


class AuditLogger:
    """Persiste eventos auditáveis em JSONL."""

    def __init__(self, base_path: str = "output/audit"):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self.actions_path = self.base_path / "actions.jsonl"

    def log_action(
        self,
        *,
        action: PolicyAction,
        decision: PolicyDecision,
        outcome: str,
        context: Optional[Dict[str, Any]] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> Path:
        payload = {
            "timestamp": datetime.now().isoformat(),
            "policy_version": decision.policy_version,
            "action_type": action.action_type,
            "command": action.command,
            "metadata": action.metadata,
            "decision": decision.decision,
            "risk": decision.risk,
            "reason": decision.reason,
            "outcome": outcome,
            "context": context or {},
            "details": details or {},
        }
        with self.actions_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return self.actions_path
