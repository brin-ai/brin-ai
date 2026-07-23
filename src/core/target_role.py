"""Classificacao conservadora do papel arquitetural do arquivo alvo."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TargetRole:
    """Papel do arquivo alvo e invariantes derivados dele."""

    name: str
    label: str
    requires_step_definitions: bool
    forbids_step_definitions: bool

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "requires_step_definitions": self.requires_step_definitions,
            "forbids_step_definitions": self.forbids_step_definitions,
        }


_STEP_MARKERS = (
    "/step_definitions/",
    "/step-definition/",
    "/steps/",
    "_steps.",
    ".steps.",
    "stepdefs",
)

_PAGE_MARKERS = (
    "/features/pages/",
    "/page_objects/",
    "/page-objects/",
    "/pages/",
    "/screens/",
)


def infer_target_role(target_file: str | Path | None) -> TargetRole:
    """Infere o papel pelo path, mantendo step definition como fallback legado."""

    normalized = str(target_file or "").replace("\\", "/").lower()
    name = Path(normalized).name

    if any(marker in normalized for marker in _STEP_MARKERS):
        return TargetRole("step_definition", "Cucumber step-definition", True, False)

    if any(marker in normalized for marker in _PAGE_MARKERS):
        return TargetRole("page_object", "page object", False, True)

    if "/hooks/" in normalized or name.startswith(("hooks.", "hook.")):
        return TargetRole("hook", "Cucumber hook/support", False, True)

    if "/support/" in normalized or "world" in name:
        return TargetRole("support", "Cucumber support", False, True)

    # Snapshots antigos podem usar layouts de glue fora do padrao. O fallback
    # preserva o comportamento historico quando o path nao oferece sinal forte.
    return TargetRole("step_definition", "Cucumber step-definition", True, False)


def resolve_target_role(plan_or_path) -> TargetRole:
    """Resolve um TargetRole a partir de ExecutionPlan-like ou de um path."""

    if isinstance(plan_or_path, (str, Path)) or plan_or_path is None:
        return infer_target_role(plan_or_path)

    explicit = str(getattr(plan_or_path, "target_role", "") or "").strip()
    inferred = infer_target_role(getattr(plan_or_path, "target_file", ""))
    if not explicit or explicit == inferred.name:
        return inferred

    labels = {
        "step_definition": "Cucumber step-definition",
        "page_object": "page object",
        "hook": "Cucumber hook/support",
        "support": "Cucumber support",
    }
    requires_steps = explicit == "step_definition"
    return TargetRole(
        explicit,
        labels.get(explicit, explicit.replace("_", " ")),
        requires_steps,
        not requires_steps,
    )
