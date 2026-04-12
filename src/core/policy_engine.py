"""Policy engine explícito para ações locais do runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Optional


RiskLevel = Literal["low", "medium", "high", "critical"]
PolicyOutcome = Literal["allow", "deny", "requires_confirmation"]


SAFE_LOCAL_EXECUTION_MARKERS = (
    "python ",
    "python3 ",
    "pytest",
    "node ",
    "npx ",
    "npm ",
    "pnpm ",
    "yarn ",
    "eslint",
    "biome",
    "prettier",
    "tsc",
    "rubocop",
    "bundle exec",
    "cucumber",
    "cucumber-js",
    "rspec",
    "mvn ",
    "./mvnw",
    "gradle ",
    "./gradlew",
)

NETWORK_EXECUTION_MARKERS = (
    "curl ",
    "wget ",
    "scp ",
    "ssh ",
    "nc ",
    "telnet ",
)

DESTRUCTIVE_EXECUTION_MARKERS = (
    " rm ",
    "rm -",
    "git reset",
    "git clean",
    "mkfs",
    "dd ",
    "chmod ",
    "chown ",
    "docker system prune",
)


@dataclass(frozen=True)
class PolicyAction:
    """Ação sujeita à política de execução."""

    action_type: str
    command: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicyDecision:
    """Decisão produzida pelo engine de política."""

    decision: PolicyOutcome
    risk: RiskLevel
    reason: str
    policy_version: str = "policy_v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "risk": self.risk,
            "reason": self.reason,
            "policy_version": self.policy_version,
        }


class PolicyEngine:
    """Matriz explícita de permissão por ação."""

    policy_version = "policy_v1"

    def evaluate(self, action: PolicyAction) -> PolicyDecision:
        action_type = (action.action_type or "").lower().strip()

        if action_type in {"local_read", "search", "tool_call"}:
            return PolicyDecision(
                decision="allow",
                risk="low",
                reason="ação local de baixo risco",
                policy_version=self.policy_version,
            )

        if action_type == "file_write":
            return PolicyDecision(
                decision="allow",
                risk="medium",
                reason="edição local permitida pelo runtime",
                policy_version=self.policy_version,
            )

        if action_type == "network":
            return PolicyDecision(
                decision="requires_confirmation",
                risk="high",
                reason="ação com rede requer confirmação explícita",
                policy_version=self.policy_version,
            )

        if action_type == "destructive":
            return PolicyDecision(
                decision="deny",
                risk="critical",
                reason="ação destrutiva bloqueada por padrão",
                policy_version=self.policy_version,
            )

        if action_type == "execute_command":
            lowered = f" {(action.command or '').strip().lower()} "
            if any(marker in lowered for marker in DESTRUCTIVE_EXECUTION_MARKERS):
                return PolicyDecision(
                    decision="deny",
                    risk="critical",
                    reason="comando destrutivo bloqueado por política",
                    policy_version=self.policy_version,
                )
            if any(marker in lowered for marker in NETWORK_EXECUTION_MARKERS):
                return PolicyDecision(
                    decision="requires_confirmation",
                    risk="high",
                    reason="comando com potencial de rede requer confirmação",
                    policy_version=self.policy_version,
                )
            if any(marker in lowered for marker in SAFE_LOCAL_EXECUTION_MARKERS):
                return PolicyDecision(
                    decision="allow",
                    risk="medium",
                    reason="comando local reconhecido como check seguro",
                    policy_version=self.policy_version,
                )
            return PolicyDecision(
                decision="requires_confirmation",
                risk="medium",
                reason="comando local não reconhecido explicitamente",
                policy_version=self.policy_version,
            )

        return PolicyDecision(
            decision="requires_confirmation",
            risk="medium",
            reason="tipo de ação desconhecido",
            policy_version=self.policy_version,
        )
