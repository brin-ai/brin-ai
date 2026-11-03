#!/usr/bin/env python3
"""
Teste manual das melhorias de logging:
1. Warnings individuais do PlanningAgent
2. Detecção HTTP/Assertions usando ProjectKnowledge
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional, Dict

# Mock do ProjectKnowledge
@dataclass
class MockProjectKnowledge:
    repository: str
    language: str
    http_client: Optional[str] = None
    assertion_library: Optional[str] = None
    support_files: List[str] = field(default_factory=list)
    common_imports: List[str] = field(default_factory=list)
    available_utilities: Dict[str, str] = field(default_factory=dict)
    setup_patterns: List[str] = field(default_factory=list)
    library_usage_examples: Dict[str, str] = field(default_factory=dict)
    
    def to_context_string(self, max_chars: int = 2000) -> str:
        return f"Mock knowledge for {self.repository}"

# Mock do ExecutionPlan
@dataclass
class MockExecutionPlan:
    repository: str
    scenario_name: str
    target_file: str
    language: str
    snapshot_path: str
    steps_to_implement: List[str]
    feature_content: str
    strategy: str = ""
    warnings: List[str] = field(default_factory=list)
    project_knowledge: Optional[MockProjectKnowledge] = None
    lang_context: str = ""
    deps_context: str = ""
    build_file_summary: str = ""

print("=" * 80)
print("TESTE 1: Logging de warnings individuais")
print("=" * 80)

# Simula warnings do PlanningAgent
warnings = [
    "Ensure Playwright browser contexts are properly managed",
    "Add proper error handling for network requests",
    "Configure baseURL in cucumber config",
    "Import World context for shared state",
    "Use async/await for all asynchronous operations"
]

print(f"\n  ⚠️  {len(warnings)} warning(s) identificado(s)")
for i, warning in enumerate(warnings[:5], 1):
    print(f"     {i}. {warning}")
if len(warnings) > 5:
    print(f"     ... e mais {len(warnings) - 5} warning(s)")

print("\n" + "=" * 80)
print("TESTE 2: Detecção HTTP/Assertions com ProjectKnowledge")
print("=" * 80)

# Cenário 1: Com ProjectKnowledge
knowledge_with_libs = MockProjectKnowledge(
    repository="test-repo",
    language="typescript",
    http_client="supertest",
    assertion_library="chai"
)

plan_with_knowledge = MockExecutionPlan(
    repository="test-repo",
    scenario_name="Test scenario",
    target_file="/path/to/steps.ts",
    language="typescript",
    snapshot_path="/path/to/snapshot",
    steps_to_implement=["Given test", "When action", "Then result"],
    feature_content="Feature: Test",
    project_knowledge=knowledge_with_libs
)

print("\nCenário 1: Com ProjectKnowledge preenchido")
print(f"  project_knowledge.http_client = {plan_with_knowledge.project_knowledge.http_client}")
print(f"  project_knowledge.assertion_library = {plan_with_knowledge.project_knowledge.assertion_library}")
print("  → Resultado esperado: HTTP: supertest, Assertions: chai")

# Cenário 2: Sem ProjectKnowledge (fallback para detecção)
plan_without_knowledge = MockExecutionPlan(
    repository="test-repo",
    scenario_name="Test scenario",
    target_file="/path/to/steps.ts",
    language="typescript",
    snapshot_path="/path/to/snapshot",
    steps_to_implement=["Given test", "When action", "Then result"],
    feature_content="Feature: Test",
    project_knowledge=None
)

print("\nCenário 2: Sem ProjectKnowledge (None)")
print(f"  project_knowledge = {plan_without_knowledge.project_knowledge}")
print("  → Resultado esperado: Fallback para _detect_http_library()")

# Cenário 3: ProjectKnowledge com valores None
knowledge_empty = MockProjectKnowledge(
    repository="test-repo",
    language="typescript",
    http_client=None,
    assertion_library=None
)

plan_with_empty_knowledge = MockExecutionPlan(
    repository="test-repo",
    scenario_name="Test scenario",
    target_file="/path/to/steps.ts",
    language="typescript",
    snapshot_path="/path/to/snapshot",
    steps_to_implement=["Given test", "When action", "Then result"],
    feature_content="Feature: Test",
    project_knowledge=knowledge_empty
)

print("\nCenário 3: ProjectKnowledge com http_client=None e assertion_library=None")
print(f"  project_knowledge.http_client = {plan_with_empty_knowledge.project_knowledge.http_client}")
print(f"  project_knowledge.assertion_library = {plan_with_empty_knowledge.project_knowledge.assertion_library}")
print("  → Resultado esperado: Fallback para _detect_http_library() com 'or'")

print("\n" + "=" * 80)
print("LÓGICA DE DETECÇÃO IMPLEMENTADA:")
print("=" * 80)
print("""
if plan.project_knowledge:
    http_lib = plan.project_knowledge.http_client or self._detect_http_library(deps, language)
    assertion_lib = plan.project_knowledge.assertion_library or self._detect_assertion_library(deps, language)
else:
    http_lib = self._detect_http_library(deps, language)
    assertion_lib = self._detect_assertion_library(deps, language)
""")

print("\n✅ Teste de lógica concluído!")
print("Para validar em produção, execute o pipeline e verifique os logs:\n")
print("  python -m src.main <dataset> --use-rag --model <model>")
print("\nBusque por:")
print("  - '⚠️  X warning(s) identificado(s)' seguido de lista numerada")
print("  - '📦 HTTP: supertest, Assertions: chai' (ao invés de 'unknown')")
