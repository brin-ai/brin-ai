"""
ReproductionGrader — grader determinístico baseado em comparação com baseline.

Tipo: code-based (análise estática comparativa)

Avalia quanto o código gerado reproduz o comportamento do código original
através da comparação de funções chamadas em cada step definition.

Baseado no approach do gwt-llms-research, calcula precision, recall e F1
para medir a fidelidade da reprodução.

Referência: "Demystifying Evals for AI Agents" — Anthropic Engineering, 2025
"""

from __future__ import annotations

from src.core.effectiveness import collect_reproduction_metrics
from src.eval.graders.base import BaseGrader
from src.eval.task import Assertion, GraderResult, Trial


class ReproductionGrader(BaseGrader):
    """
    Grader de reprodução: compara código gerado com baseline original.
    
    Mede:
    1. Precision: de cada função chamada no gerado, quantas existem no original?
    2. Recall: de cada função no original, quantas foram reproduzidas?
    3. F1: média harmônica de precision e recall
    
    Score = avg_f1 (média do F1 de todos os step definitions)
    """

    grader_type    = "code"
    pass_threshold = 0.5   # F1 médio >= 50%
    name           = "reproduction"

    def grade(self, trial: Trial) -> GraderResult:
        transcript = trial.transcript
        generated_code = transcript.final_code
        
        if not generated_code:
            return self._make_result(
                score=0.0,
                assertions=[Assertion(
                    name="code_available", passed=False, score=0.0,
                    detail="Nenhum código gerado — trial falhou sem produzir output",
                )],
            )
        
        # Busca código original no snapshot
        snapshot = transcript.pipeline_result
        step_definitions_files = snapshot.get("step_definitions_files", [])
        
        if not step_definitions_files:
            # Tenta formato legado (singular)
            step_def_file = snapshot.get("step_definitions_file")
            if step_def_file:
                step_definitions_files = [step_def_file]
        
        if not step_definitions_files:
            return self._make_result(
                score=0.0,
                assertions=[],
                error="Código original não disponível no snapshot (step_definitions_files ausente)"
            )
        
        # Concatena todos os arquivos de step definitions originais
        original_code = "\n".join(
            sf.get("content", "") for sf in step_definitions_files
        )
        
        if not original_code.strip():
            return self._make_result(
                score=0.0,
                assertions=[],
                error="Código original vazio"
            )
        
        # Coleta métricas de reprodução
        language = transcript.language
        metrics = collect_reproduction_metrics(
            generated_code=generated_code,
            original_code=original_code,
            language=language
        )
        
        repro = metrics.get("reproduction", {})
        step_defs = repro.get("step_definitions", [])
        avg_precision = repro.get("avg_precision", 0.0)
        avg_recall = repro.get("avg_recall", 0.0)
        avg_f1 = repro.get("avg_f1", 0.0)
        
        if not step_defs:
            return self._make_result(
                score=0.0,
                assertions=[Assertion(
                    name="step_definitions_found", passed=False, score=0.0,
                    detail="Nenhum step definition encontrado para comparação",
                )],
            )
        
        # Cria assertions por step definition
        assertions: list[Assertion] = []
        
        for sd in step_defs:
            name = sd.get("name", "unknown")
            f1 = sd.get("f1", 0.0)
            precision = sd.get("precision", 0.0)
            recall = sd.get("recall", 0.0)
            
            passed = f1 >= self.pass_threshold
            
            assertions.append(Assertion(
                name=f"step:{name[:50]}",
                passed=passed,
                score=f1,
                detail=f"P={precision:.2f} R={recall:.2f} F1={f1:.2f}"
            ))
        
        # Assertion geral
        assertions.insert(0, Assertion(
            name="overall_reproduction",
            passed=avg_f1 >= self.pass_threshold,
            score=avg_f1,
            detail=(
                f"Avg: P={avg_precision:.2f} R={avg_recall:.2f} F1={avg_f1:.2f} "
                f"({len(step_defs)} steps)"
            )
        ))
        
        return self._make_result(
            score=avg_f1,
            assertions=assertions,
            details={
                "avg_precision": avg_precision,
                "avg_recall": avg_recall,
                "avg_f1": avg_f1,
                "n_step_definitions": len(step_defs),
                "step_definitions": step_defs,
            },
        )
