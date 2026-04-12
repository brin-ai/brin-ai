"""
Gate de verificação local antes da execução Docker.

Objetivo:
- reduzir tentativas caras desperdiçadas
- tornar a decisão de "rodar Docker ou não" explícita e observável
- registrar sinais locais úteis para análise posterior
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.effectiveness import collect_compilation_metrics
from src.core.language_validators import (
    ValidationSeverity as LanguageValidationSeverity,
    validate_code as validate_language_code,
)
from src.core.pre_execution_checks import infer_pre_execution_checks, run_pre_execution_checks
from src.core.step_coverage import compute_step_coverage
from src.core.syntax_validator import (
    ValidationSeverity as SyntaxValidationSeverity,
    validate_and_fix,
)


def _normalize_language(language: str, file_extension: Optional[str]) -> str:
    lang = (language or "").lower()
    if lang == "nodejs":
        return "typescript" if file_extension == ".ts" else "javascript"
    return lang


def _format_issue(issue: Any) -> str:
    message = getattr(issue, "message", str(issue))
    line = getattr(issue, "line", None)
    suggestion = getattr(issue, "suggestion", None)
    location = f" (linha {line})" if line else ""
    hint = f" | Sugestão: {suggestion}" if suggestion else ""
    return f"{message}{location}{hint}"

def _is_non_blocking_language_error(issue: Any) -> bool:
    """Erros de linguagem cobertos por checks dedicados não devem bloquear duas vezes."""
    message = (getattr(issue, "message", "") or "").lower()
    return "missing cucumber step definitions" in message


def run_pre_execution_gate(
    code: str,
    language: str,
    expected_steps: Optional[List[str]] = None,
    file_extension: Optional[str] = None,
    snapshot_path: Optional[str] = None,
    target_file: Optional[str] = None,
    scenario_name: Optional[str] = None,
    audit_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    normalized_language = _normalize_language(language, file_extension)
    fixed_code, was_fixed, corrections, syntax_issues = validate_and_fix(
        code,
        language=normalized_language,
    )

    syntax_errors = [i for i in syntax_issues if i.severity == SyntaxValidationSeverity.ERROR]
    syntax_warnings = [i for i in syntax_issues if i.severity == SyntaxValidationSeverity.WARNING]

    language_result = validate_language_code(fixed_code, normalized_language)
    language_errors_raw = [
        i for i in language_result.get("issues", [])
        if i.severity == LanguageValidationSeverity.ERROR
    ]
    language_errors = [i for i in language_errors_raw if not _is_non_blocking_language_error(i)]
    language_warnings = [
        i for i in language_result.get("issues", [])
        if i.severity == LanguageValidationSeverity.WARNING
    ] + [i for i in language_errors_raw if _is_non_blocking_language_error(i)]

    coverage = compute_step_coverage(expected_steps or [], fixed_code, normalized_language)
    coverage_ok = (
        coverage["covered_steps"] == coverage["expected_steps"]
        and coverage["detected_step_definitions"] == coverage["expected_steps"]
    )

    compilation_metrics = collect_compilation_metrics(fixed_code, normalized_language)
    compilation_ok = bool(compilation_metrics.get("compilation", False))
    compilation_error = ((compilation_metrics.get("error_details") or {}).get("compilation_error") or "").strip()

    if target_file and fixed_code != code:
        try:
            Path(target_file).write_text(fixed_code, encoding="utf-8")
        except Exception:
            # O pipeline fará uma nova persistência após o gate; aqui é best-effort
            pass

    inferred_checks = infer_pre_execution_checks(
        snapshot_path,
        language=normalized_language,
        target_file=target_file,
        scenario_name=scenario_name,
    )
    project_check_results = run_pre_execution_checks(
        inferred_checks,
        snapshot_path=snapshot_path,
        audit_context=audit_context,
    )

    lint_result = project_check_results.get("lint")
    typecheck_result = project_check_results.get("typecheck")
    focused_tests_result = project_check_results.get("focused_tests")

    stages = [
        {
            "name": "syntax",
            "passed": len(syntax_errors) == 0,
            "blocking": len(syntax_errors) > 0,
            "errors": len(syntax_errors),
            "warnings": len(syntax_warnings),
            "summary": "syntax ok" if not syntax_errors else f"{len(syntax_errors)} syntax error(s)",
        },
        {
            "name": "language",
            "passed": len(language_errors) == 0,
            "blocking": len(language_errors) > 0,
            "errors": len(language_errors),
            "warnings": len(language_warnings),
            "summary": language_result.get("summary", "No issues"),
        },
        {
            "name": "step_coverage",
            "passed": coverage_ok,
            "blocking": not coverage_ok,
            "errors": 0 if coverage_ok else 1,
            "warnings": 0,
            "summary": (
                f"{coverage['covered_steps']}/{coverage['expected_steps']} step(s) covered; "
                f"{coverage['detected_step_definitions']} step def(s) detected"
            ),
        },
        {
            "name": "compilation",
            "passed": compilation_ok,
            "blocking": not compilation_ok,
            "errors": 0 if compilation_ok else 1,
            "warnings": 0,
            "summary": "compilation ok" if compilation_ok else (compilation_error or "compilation failed"),
        },
        (
            lint_result.to_stage_dict()
            if lint_result
            else {
                "name": "lint",
                "passed": True,
                "blocking": False,
                "status": "skipped",
                "errors": 0,
                "warnings": 1,
                "summary": "lint check não inferido para este projeto",
            }
        ),
        (
            typecheck_result.to_stage_dict()
            if typecheck_result
            else {
                "name": "typecheck",
                "passed": True,
                "blocking": False,
                "status": "skipped",
                "errors": 0,
                "warnings": 1,
                "summary": "typecheck check não inferido para este projeto",
            }
        ),
        (
            focused_tests_result.to_stage_dict()
            if focused_tests_result
            else {
                "name": "focused_tests",
                "passed": True,
                "blocking": False,
                "status": "skipped",
                "errors": 0,
                "warnings": 1,
                "summary": "focused tests não inferidos para este projeto",
            }
        ),
    ]

    blocking_reasons: List[Dict[str, Any]] = []
    if syntax_errors:
        blocking_reasons.append({
            "stage": "syntax",
            "message": "Erros sintáticos bloqueantes detectados",
            "issues": [_format_issue(issue) for issue in syntax_errors[:5]],
        })
    if language_errors:
        blocking_reasons.append({
            "stage": "language",
            "message": "Código incompatível com a linguagem alvo",
            "issues": [_format_issue(issue) for issue in language_errors[:5]],
        })
    if not coverage_ok:
        blocking_reasons.append({
            "stage": "step_coverage",
            "message": "Cobertura/localização de steps incompleta",
            "issues": [
                f"detectados={coverage['detected_step_definitions']}, "
                f"cobertos={coverage['covered_steps']}/{coverage['expected_steps']}"
            ],
            "missing_steps": coverage["missing_steps"][:10],
            "patterns": coverage["extracted_patterns"][:10],
        })
    if not compilation_ok:
        blocking_reasons.append({
            "stage": "compilation",
            "message": "Falha de compilação/parse local antes do Docker",
            "issues": [compilation_error or "compilation failed"],
        })
    for stage_name, stage_result, default_message in (
        ("lint", lint_result, "Lint local falhou antes do Docker"),
        ("typecheck", typecheck_result, "Typecheck local falhou antes do Docker"),
        ("focused_tests", focused_tests_result, "Focused tests locais falharam antes do Docker"),
    ):
        if stage_result and stage_result.status == "failed":
            issues = [stage_result.output[-2000:] or stage_result.summary]
            if stage_result.command:
                issues.insert(0, f"command={stage_result.command}")
            blocking_reasons.append({
                "stage": stage_name,
                "message": default_message,
                "issues": issues,
                "origin": stage_result.origin,
            })

    return {
        "final_code": fixed_code,
        "code_changed": was_fixed and fixed_code != code,
        "auto_fixes_applied": corrections,
        "stages": stages,
        "syntax": {
            "errors": len(syntax_errors),
            "warnings": len(syntax_warnings),
            "issues": [_format_issue(issue) for issue in syntax_errors[:5]],
        },
        "language": {
            "valid": bool(language_result.get("valid", False)),
            "errors": len(language_errors),
            "warnings": len(language_warnings),
            "summary": language_result.get("summary", ""),
            "issues": [_format_issue(issue) for issue in language_errors[:5]],
        },
        "step_coverage": coverage,
        "compilation": compilation_metrics,
        "project_checks": {
            stage: {
                "status": result.status,
                "command": result.command,
                "origin": result.origin,
                "summary": result.summary,
                "reason": result.reason,
                "returncode": result.returncode,
                "elapsed_ms": result.elapsed_ms,
                "output_tail": result.output[-2000:],
            }
            for stage, result in project_check_results.items()
        },
        "blocking_reasons": blocking_reasons,
        "should_skip_docker": len(blocking_reasons) > 0,
        "primary_blocker": blocking_reasons[0]["stage"] if blocking_reasons else None,
    }
