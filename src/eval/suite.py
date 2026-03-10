"""
EvalSuite — coleção de tasks para avaliação sistemática do agente BrinAI.

Uma suite é uma coleção de tasks com um objetivo compartilhado:
  - "capability" : mede o que o agente consegue fazer (inicia com pass rate baixo)
  - "regression" : garante que o agente ainda faz o que fazia (≈ 100% pass rate)

Após o agente atingir alto pass rate em uma capability suite, ela pode ser
"graduada" para regression suite — medindo consistência em vez de capacidade.

Carregamento: suporta JSONL (formato nativo do BrinAI) e JSON.

Referência: "Demystifying Evals for AI Agents" — Anthropic Engineering, 2025
  "After an agent is launched and optimized, capability evals with high pass
   rates can 'graduate' to become a regression suite."
  "Start with 20-50 simple tasks drawn from real failures."
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from src.eval.task import EvalTask


class EvalSuite:
    """
    Coleção de tasks de avaliação com metadados de suite.

    Suporta filtragem por linguagem, repositório ou tags,
    iteração, e relatório de composição.
    """

    def __init__(
        self,
        name:        str,
        tasks:       List[EvalTask],
        suite_type:  str = "capability",
        description: str = "",
    ):
        self.name        = name
        self.tasks       = tasks
        self.suite_type  = suite_type
        self.description = description

    def __len__(self) -> int:
        return len(self.tasks)

    def __iter__(self) -> Iterator[EvalTask]:
        return iter(self.tasks)

    def __repr__(self) -> str:
        by_lang = self._count_by_language()
        lang_str = ", ".join(f"{l}:{n}" for l, n in sorted(by_lang.items()))
        return (
            f"EvalSuite(name={self.name!r}, type={self.suite_type!r}, "
            f"n_tasks={len(self.tasks)}, langs=[{lang_str}])"
        )

    # ── Filtragem ─────────────────────────────────────────────────────────────

    def filter_by_language(self, language: str) -> "EvalSuite":
        """Retorna nova suite com apenas tasks da linguagem especificada."""
        filtered = [t for t in self.tasks if t.language.lower() == language.lower()]
        return EvalSuite(
            name       = f"{self.name}[lang={language}]",
            tasks      = filtered,
            suite_type = self.suite_type,
        )

    def filter_by_repository(self, repo: str) -> "EvalSuite":
        """Retorna nova suite com apenas tasks que contêm `repo` no nome do repositório."""
        filtered = [t for t in self.tasks if repo in t.repository]
        return EvalSuite(
            name       = f"{self.name}[repo={repo}]",
            tasks      = filtered,
            suite_type = self.suite_type,
        )

    def filter_by_tag(self, tag: str) -> "EvalSuite":
        filtered = [t for t in self.tasks if tag in t.tags]
        return EvalSuite(
            name       = f"{self.name}[tag={tag}]",
            tasks      = filtered,
            suite_type = self.suite_type,
        )

    def sample(self, n: int, seed: Optional[int] = None) -> "EvalSuite":
        """Retorna nova suite com amostra aleatória de n tasks."""
        import random
        rng = random.Random(seed)
        sampled = rng.sample(self.tasks, min(n, len(self.tasks)))
        return EvalSuite(
            name       = f"{self.name}[sample={n}]",
            tasks      = sampled,
            suite_type = self.suite_type,
        )

    # ── Estatísticas de composição ────────────────────────────────────────────

    def _count_by_language(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for t in self.tasks:
            counts[t.language] = counts.get(t.language, 0) + 1
        return counts

    def composition_summary(self) -> Dict:
        return {
            "name":        self.name,
            "suite_type":  self.suite_type,
            "n_tasks":     len(self.tasks),
            "by_language": self._count_by_language(),
            "description": self.description,
        }

    # ── Carregamento ──────────────────────────────────────────────────────────

    @classmethod
    def from_jsonl(
        cls,
        path:           str | Path,
        suite_name:     str        = "",
        suite_type:     str        = "capability",
        filter_language: Optional[str] = None,
        filter_repo:     Optional[str] = None,
        max_tasks:       Optional[int] = None,
    ) -> "EvalSuite":
        """
        Carrega uma suite a partir de arquivo JSONL (formato nativo BrinAI).

        Cada linha é um snapshot JSON que se torna uma EvalTask.
        O `id` de cada task é gerado como `{repository}::{scenario_name}`.

        Args:
            path:            Caminho para o arquivo .jsonl
            suite_name:      Nome da suite (default: nome do arquivo)
            suite_type:      "capability" | "regression"
            filter_language: Filtra por linguagem (ex.: "nodejs")
            filter_repo:     Filtra por substring no nome do repositório
            max_tasks:       Limita o número de tasks carregadas
        """
        p = Path(path)
        if not suite_name:
            suite_name = p.stem

        with open(p, encoding="utf-8") as f:
            if p.suffix == ".jsonl":
                raw_entries = [json.loads(line) for line in f if line.strip()]
            else:
                content = json.load(f)
                raw_entries = content if isinstance(content, list) else [content]

        tasks: List[EvalTask] = []
        for i, entry in enumerate(raw_entries):
            repo   = entry.get("repository", f"entry_{i}")
            lang   = entry.get("language", "unknown")
            sc     = entry.get("scenario_name", f"scenario_{i}")

            if filter_language and lang.lower() != filter_language.lower():
                continue
            if filter_repo and filter_repo not in repo:
                continue

            task = EvalTask(
                id       = f"{repo}::{sc}",
                snapshot = entry,
                suite_type = suite_type,
                tags     = [lang],
            )
            tasks.append(task)

            if max_tasks and len(tasks) >= max_tasks:
                break

        return cls(
            name        = suite_name,
            tasks       = tasks,
            suite_type  = suite_type,
            description = f"Carregado de {p.name} ({len(tasks)} tasks)",
        )

    @classmethod
    def split_capability_regression(
        cls,
        tasks:       List[EvalTask],
        cap_name:    str = "capability",
        reg_name:    str = "regression",
        reg_fraction: float = 0.2,
        seed:        int = 42,
    ) -> tuple["EvalSuite", "EvalSuite"]:
        """
        Divide uma lista de tasks em capability suite e regression suite.

        A regression suite (menor) representa cenários já bem conhecidos;
        a capability suite (maior) foca nos desafios ainda a conquistar.

        Args:
            tasks:        Lista completa de tasks
            cap_name:     Nome da capability suite
            reg_name:     Nome da regression suite
            reg_fraction: Fração das tasks destinadas à regression (0.0-1.0)
            seed:         Semente aleatória para reprodutibilidade

        Returns:
            (capability_suite, regression_suite)
        """
        import random
        rng = random.Random(seed)
        shuffled = list(tasks)
        rng.shuffle(shuffled)

        n_reg  = max(1, int(len(shuffled) * reg_fraction))
        reg    = shuffled[:n_reg]
        cap    = shuffled[n_reg:]

        for t in reg:
            t.suite_type = "regression"
        for t in cap:
            t.suite_type = "capability"

        return (
            cls(name=cap_name, tasks=cap, suite_type="capability"),
            cls(name=reg_name, tasks=reg, suite_type="regression"),
        )
