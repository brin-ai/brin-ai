"""
Gate de verificação local antes da execução Docker.

Objetivo:
- reduzir tentativas caras desperdiçadas
- tornar a decisão de "rodar Docker ou não" explícita e observável
- registrar sinais locais úteis para análise posterior
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from src.core.language_validators import (
    ValidationIssue as LanguageValidationIssue,
    ValidationSeverity as LanguageValidationSeverity,
    validate_code as validate_language_code,
)
from src.core.pre_execution_checks import (
    PreExecutionCheckResult,
    infer_pre_execution_checks,
    run_pre_execution_checks,
)
from src.core.step_coverage import compute_step_coverage
from src.core.syntax_validator import (
    ValidationSeverity as SyntaxValidationSeverity,
    validate_and_fix,
)
from src.utils.java_targeting import infer_java_package_from_target_file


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


def _is_soft_syntax_issue(issue: Any) -> bool:
    """Heurísticas leves não devem bloquear quando a compilação já validou o código."""
    message = (getattr(issue, "message", "") or "").lower()
    return (
        "linha parece truncada/incompleta" in message
        or "import/export possivelmente truncado" in message
        or "require quebrado/incompleto" in message
        or "import esm sem módulo válido" in message
    )


def _syntax_should_block(normalized_language: str, syntax_errors: List[Any]) -> bool:
    """Define quando erros de sintaxe locais devem impedir a execução Docker."""
    if not syntax_errors:
        return False
    return normalized_language in {"ruby", "java", "javascript", "typescript"}


def _format_step_coverage_summary(coverage: Dict[str, Any]) -> str:
    parts = [
        f"{coverage['covered_steps']}/{coverage['expected_steps']} step(s) covered",
        f"{coverage['detected_step_definitions']} step def(s) detected",
    ]
    ambiguous = int(coverage.get("ambiguous_step_count", 0) or 0)
    if ambiguous:
        parts.append(f"{ambiguous} ambiguous step(s)")
    return "; ".join(parts)


def _skipped_compilation_metrics() -> Dict[str, Any]:
    return {
        "compilation": None,
        "status": "skipped",
        "reason": "docker_is_source_of_truth",
    }


def _skipped_lint_result(summary: str, reason: str) -> PreExecutionCheckResult:
    return PreExecutionCheckResult(
        stage="lint",
        status="skipped",
        command=None,
        origin=None,
        summary=summary,
        reason=reason,
    )


def _build_language_summary(error_count: int, warning_count: int, fallback_summary: str) -> str:
    parts: List[str] = []
    if error_count > 0:
        parts.append(f"{error_count} error(s)")
    if warning_count > 0:
        parts.append(f"{warning_count} warning(s)")
    return ", ".join(parts) if parts else (fallback_summary or "No issues")


def _java_target_class_issues(code: str, target_file: Optional[str], language: str) -> List[LanguageValidationIssue]:
    if language != "java" or not target_file:
        return []

    expected_class_name = Path(target_file).stem.strip()
    if not expected_class_name:
        return []

    match = re.search(
        r"^\s*public\s+(?:final\s+|abstract\s+)*class\s+([A-Za-z_]\w*)\b",
        code,
        flags=re.MULTILINE,
    )
    if not match:
        return [
            LanguageValidationIssue(
                severity=LanguageValidationSeverity.ERROR,
                message=f"Missing required Java public class `{expected_class_name}`",
                suggestion=f"Declare `public class {expected_class_name}` to match the target file",
            )
        ]

    actual_class_name = match.group(1)
    if actual_class_name == expected_class_name:
        return []

    line = code[:match.start(1)].count("\n") + 1
    return [
        LanguageValidationIssue(
            severity=LanguageValidationSeverity.ERROR,
            message=(
                f"Java public class name must match target file: "
                f"expected `{expected_class_name}`, found `{actual_class_name}`"
            ),
            line=line,
            suggestion=f"Rename the public class to `{expected_class_name}`",
        )
    ]


def _java_target_package_issues(code: str, target_file: Optional[str], language: str) -> List[LanguageValidationIssue]:
    if language != "java" or not target_file:
        return []

    expected_package = infer_java_package_from_target_file(target_file)
    if not expected_package:
        return []

    match = re.search(
        r"^\s*package\s+([A-Za-z_][\w.]*)\s*;",
        code,
        flags=re.MULTILINE,
    )
    if not match:
        return [
            LanguageValidationIssue(
                severity=LanguageValidationSeverity.ERROR,
                message=f"Missing required Java package `package {expected_package};`",
                suggestion=f"Add `package {expected_package};` at the top of the file",
            )
        ]

    actual_package = match.group(1)
    if actual_package == expected_package:
        return []

    line = code[:match.start(1)].count("\n") + 1
    return [
        LanguageValidationIssue(
            severity=LanguageValidationSeverity.ERROR,
            message=(
                f"Java package must match target file: "
                f"expected `{expected_package}`, found `{actual_package}`"
            ),
            line=line,
            suggestion=f"Change the package declaration to `package {expected_package};`",
        )
    ]


def run_pre_execution_gate(
    code: str,
    language: str,
    expected_steps: Optional[List[str]] = None,
    file_extension: Optional[str] = None,
    snapshot_path: Optional[str] = None,
    target_file: Optional[str] = None,
    scenario_name: Optional[str] = None,
    audit_context: Optional[Dict[str, Any]] = None,
    enable_host_project_checks: bool = False,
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
    language_errors_raw.extend(_java_target_package_issues(fixed_code, target_file, normalized_language))
    language_errors_raw.extend(_java_target_class_issues(fixed_code, target_file, normalized_language))
    language_errors = [i for i in language_errors_raw if not _is_non_blocking_language_error(i)]
    language_warnings = [
        i for i in language_result.get("issues", [])
        if i.severity == LanguageValidationSeverity.WARNING
    ] + [i for i in language_errors_raw if _is_non_blocking_language_error(i)]
    language_summary = _build_language_summary(
        len(language_errors),
        len(language_warnings),
        str(language_result.get("summary", "") or "No issues"),
    )

    coverage = compute_step_coverage(expected_steps or [], fixed_code, normalized_language)
    coverage_ok = (
        coverage["covered_steps"] == coverage["expected_steps"]
        and int(coverage.get("ambiguous_step_count", 0) or 0) == 0
    )

    compilation_metrics = _skipped_compilation_metrics()

    downgraded = [
        issue for issue in syntax_errors
        if normalized_language in ("typescript", "javascript", "nodejs") and _is_soft_syntax_issue(issue)
    ]
    if downgraded:
        syntax_warnings.extend(downgraded)
        syntax_errors = [issue for issue in syntax_errors if issue not in downgraded]
    syntax_blocking = _syntax_should_block(normalized_language, syntax_errors)

    if target_file and fixed_code != code:
        try:
            Path(target_file).write_text(fixed_code, encoding="utf-8")
        except Exception:
            # O pipeline fará uma nova persistência após o gate; aqui é best-effort
            pass

    if enable_host_project_checks:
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
    else:
        project_check_results = {
            "lint": _skipped_lint_result(
                "lint local ignorado; Docker e a fonte de verdade neste fluxo",
                "docker_is_source_of_truth",
            )
        }
        lint_result = project_check_results["lint"]
    stages = [
        {
            "name": "syntax",
            "passed": len(syntax_errors) == 0,
            "blocking": syntax_blocking,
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
            "summary": language_summary,
        },
        {
            "name": "step_coverage",
            "passed": coverage_ok,
            "blocking": not coverage_ok,
            "errors": 0 if coverage_ok else 1,
            "warnings": 0,
            "summary": _format_step_coverage_summary(coverage),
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
    ]

    blocking_reasons: List[Dict[str, Any]] = []
    if syntax_blocking:
        blocking_reasons.append({
            "stage": "syntax",
            "message": "Código com erro(s) de sintaxe antes do Docker",
            "issues": [_format_issue(issue) for issue in syntax_errors[:5]],
        })
    if language_errors:
        blocking_reasons.append({
            "stage": "language",
            "message": "Código incompatível com a linguagem alvo",
            "issues": [_format_issue(issue) for issue in language_errors[:5]],
        })
    if not coverage_ok:
        issues = [
            f"detectados={coverage['detected_step_definitions']}, "
            f"cobertos={coverage['covered_steps']}/{coverage['expected_steps']}"
        ]
        ambiguous_count = int(coverage.get("ambiguous_step_count", 0) or 0)
        if ambiguous_count:
            issues.append(f"ambiguous_steps={ambiguous_count}")
        duplicate_count = int(coverage.get("duplicate_pattern_count", 0) or 0)
        if duplicate_count:
            issues.append(f"duplicate_patterns={duplicate_count}")
        blocking_reasons.append({
            "stage": "step_coverage",
            "message": "Cobertura ou resolução de steps inválida",
            "issues": issues,
            "missing_steps": coverage["missing_steps"][:10],
            "patterns": coverage["extracted_patterns"][:10],
            "ambiguous_steps": (coverage.get("ambiguous_steps") or [])[:5],
        })
    for stage_name, stage_result, default_message in (
        ("lint", lint_result, "Lint local falhou antes do Docker"),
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
            "valid": len(language_errors) == 0,
            "errors": len(language_errors),
            "warnings": len(language_warnings),
            "summary": language_summary,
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
