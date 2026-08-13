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
import shutil
import subprocess
from typing import Any, Dict, List, Optional
from uuid import uuid4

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
    SyntaxValidator,
    ValidationIssue as SyntaxValidationIssue,
    ValidationSeverity as SyntaxValidationSeverity,
    mask_strings_and_comments,
    validate_and_fix,
)
from src.utils.java_targeting import infer_java_package_from_target_file
from src.utils.syntax_validators import validate_code_syntax_details


def _normalize_language(language: str, file_extension: Optional[str]) -> str:
    lang = (language or "").lower()
    if lang == "nodejs":
        return "typescript" if file_extension == ".ts" else "javascript"
    return lang


def _format_issue(issue: Any) -> str:
    message = getattr(issue, "message", str(issue))
    line = getattr(issue, "line", None)
    suggestion = getattr(issue, "suggestion", None)
    location = f" (line {line})" if line else ""
    hint = f" | Suggestion: {suggestion}" if suggestion else ""
    return f"{message}{location}{hint}"


def _is_non_blocking_language_error(issue: Any) -> bool:
    """Erros de linguagem cobertos por checks dedicados não devem bloquear duas vezes."""
    message = (getattr(issue, "message", "") or "").lower()
    return "missing cucumber step definitions" in message


# Linguagens com parser de sintaxe PURO e confiável no host.
#   ruby       → `ruby -c`
#   javascript → `node --check`
# TypeScript (`node --check` rejeita `interface`/type annotations válidos) e Java
# (`javac` exige o classpath do projeto, não é check de sintaxe puro) NÃO entram:
# um bloqueio local nessas linguagens só criaria novos falsos positivos, então o
# Docker é a autoridade. Ver docs/CHANGES sobre a decisão do gate.
_REAL_SYNTAX_PARSER_LANGUAGES = ("ruby", "javascript")


def _looks_like_linter_diagnostic(message: str) -> bool:
    lowered = (message or "").lower()
    if "offenses:" in lowered or "rubocop" in lowered:
        return True
    return bool(re.search(r":\d+:\d+:\s*[CWEF]:\s+[A-Za-z]+/[A-Za-z]", message or ""))


def _real_parser_syntax_verdict(code: str, normalized_language: str) -> tuple[Optional[bool], str]:
    """Veredito de sintaxe do parser REAL da linguagem (autoridade de bloqueio).

    Retorna:
    - (True, "")            → parser rodou e o código é válido
    - (False, "<mensagem>") → parser rodou e reprovou o código
    - (None, "")            → sem parser confiável (linguagem não suportada, ou a
                              ferramenta não existe no host → resultado é fallback):
                              não bloqueia; o Docker decide.
    """
    if normalized_language not in _REAL_SYNTAX_PARSER_LANGUAGES:
        return None, ""
    details = validate_code_syntax_details(code, normalized_language)
    if details.get("is_fallback", False):
        return None, ""
    is_valid = bool(details.get("is_valid"))
    error_message = str(details.get("error_message") or "")
    if not is_valid and error_message.startswith(("Erro ao validar:", "Validation error:")):
        return None, ""
    if normalized_language == "ruby" and not is_valid and _looks_like_linter_diagnostic(error_message):
        return None, ""
    return is_valid, error_message


def _structural_syntax_issues_without_parser(
    code: str,
    normalized_language: str,
) -> List[SyntaxValidationIssue]:
    """Returns only high-confidence structural syntax errors when no parser exists.

    Heuristic syntax checks are advisory because they can be noisy, but delimiter
    mismatches after deterministic auto-fixes are a strong enough signal to avoid
    selecting a locally broken candidate before Docker.
    """
    if normalized_language not in {"javascript", "typescript"}:
        return []

    structural_markers = (
        "has no matching opener",
        "was not closed",
        "opened on line",
        "não tem abertura correspondente",
        "não foi fechado",
        "aberto na linha",
    )
    return [
        issue for issue in SyntaxValidator().validate(code, normalized_language)
        if issue.severity == SyntaxValidationSeverity.ERROR
        and any(marker in issue.message for marker in structural_markers)
    ]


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


def _ruby_safe_autocorrect(
    code: str,
    normalized_language: str,
    target_file: Optional[str],
    snapshot_path: Optional[str],
) -> tuple[str, List[str]]:
    """Autocorreção determinística de lint Ruby via `rubocop -a` antes do Docker.

    Motivação (empírica): várias falhas Ruby eram PURAMENTE rubocop (Style/RescueModifier,
    Layout/LineLength, Layout/TrailingEmptyLines, ...). O comando de teste do projeto roda
    rubocop e reprova tudo por causa disso; o loop de correção gastava tentativas nisso.
    Corrigir aqui, de forma determinística, evita esse desperdício.

    Segurança:
    - Usa `-a` (autocorreção SEGURA) — NUNCA `-A`/unsafe — então não altera comportamento.
    - Roda num arquivo temporário DENTRO da pasta do alvo, para o rubocop descobrir o
      `.rubocop.yml` do projeto (necessário p/ regras como LineLength Max: 80).
    - Best-effort e não-bloqueante: sem `rubocop` no host, ou qualquer erro → devolve o
      código original inalterado. O Docker continua sendo a autoridade final.
    """
    if normalized_language != "ruby" or not code.strip():
        return code, []
    rubocop = shutil.which("rubocop")
    if not rubocop:
        return code, []

    base_dir: Optional[Path] = None
    if target_file:
        parent = Path(target_file).parent
        if parent.exists():
            base_dir = parent
    if base_dir is None and snapshot_path and Path(snapshot_path).exists():
        base_dir = Path(snapshot_path)
    if base_dir is None:
        return code, []

    tmp = base_dir / f"brinai_autocorrect_{uuid4().hex[:8]}.rb"
    try:
        tmp.write_text(code, encoding="utf-8")
        subprocess.run(
            [rubocop, "-a", "--format", "quiet", str(tmp)],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=str(base_dir),
        )
        fixed = tmp.read_text(encoding="utf-8")
        if fixed and fixed != code:
            return fixed, ["rubocop -a (autocorreção segura, config do projeto) aplicado"]
        return code, []
    except Exception:
        return code, []
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


def _apply_format_guardrails(code: str, normalized_language: str) -> tuple[str, List[str]]:
    """Aplica correções determinísticas baratas que linters costumam exigir."""
    fixed = code or ""
    corrections: List[str] = []

    if fixed and not fixed.endswith("\n"):
        fixed += "\n"
        corrections.append("Adicionada quebra de linha final")

    trailing_trimmed = fixed.rstrip("\n")
    if fixed and fixed.endswith("\n\n"):
        fixed = trailing_trimmed + "\n"
        corrections.append("Removidas quebras de linha extras no fim do arquivo")

    if normalized_language == "ruby":
        lines = fixed.splitlines()
        magic_indexes = [
            idx for idx, line in enumerate(lines)
            if re.match(r"^#\s*frozen_string_literal:\s*(true|false)\s*$", line.strip())
        ]
        if magic_indexes and magic_indexes[0] > 0 and not lines[0].startswith("#!"):
            magic = lines[magic_indexes[0]].strip()
            lines = [line for idx, line in enumerate(lines) if idx not in set(magic_indexes)]
            while lines and not lines[0].strip():
                lines.pop(0)
            lines.insert(0, "")
            lines.insert(0, magic)
            fixed = "\n".join(lines) + ("\n" if fixed.endswith("\n") else "")
            corrections.append("Movido magic comment Ruby para a primeira linha")

        lines = fixed.splitlines()
        if (
            len(lines) > 1
            and re.match(r"^#\s*frozen_string_literal:\s*(true|false)\s*$", lines[0].strip())
            and lines[1].strip()
        ):
            lines.insert(1, "")
            fixed = "\n".join(lines) + ("\n" if fixed.endswith("\n") else "")
            corrections.append("Adicionada linha em branco após magic comment Ruby")

    return fixed, corrections


def _wrap_ruby_line_length(
    code: str, snapshot_path: Optional[str], target_file: Optional[str]
) -> tuple[str, int]:
    """Quebra determinística de linhas Ruby > limite (Layout/LineLength), em Python puro.

    Sem rodar rubocop/Docker. Usa o limite CONHECIDO do repo (config do `.rubocop.yml`
    ou o default do lint_profile). Só roda quando rubocop é detectado no repo — se o
    projeto não linta, não arrisca reescrever nada. Ataca os overshoots de 1-2 colunas
    que o LLM não conta; string longa fica intacta (para o padrão heredoc).
    """
    try:
        from src.core.lint_profile import infer_lint_profile
        from src.core.ruby_line_wrapper import wrap_long_ruby_lines

        profile = infer_lint_profile(snapshot_path or "", "ruby", target_file=target_file)
        max_len = profile.rules.get("Layout/LineLength.Max")
        if not max_len:
            return code, 0  # rubocop não detectado → não reescreve
        return wrap_long_ruby_lines(code, max_len=int(max_len))
    except Exception:
        return code, 0


def _ruby_block_length_issues(
    code: str,
    snapshot_path: Optional[str],
    target_file: Optional[str],
) -> List[str]:
    """Detecta `Metrics/BlockLength` em blocos Cucumber Ruby sem rodar RuboCop."""
    if not code.strip():
        return []
    try:
        from src.core.lint_profile import infer_lint_profile

        profile = infer_lint_profile(snapshot_path or "", "ruby", target_file=target_file)
        max_len = int(profile.rules.get("Metrics/BlockLength.Max") or 0)
        if "rubocop" not in profile.tools or max_len <= 0:
            return []
    except Exception:
        return []

    lines = code.splitlines()
    try:
        masked_lines = mask_strings_and_comments(code, "ruby").splitlines()
    except Exception:
        masked_lines = lines

    if snapshot_path and target_file:
        try:
            display_file = str(Path(target_file).resolve().relative_to(Path(snapshot_path).resolve()))
        except Exception:
            display_file = target_file
    else:
        display_file = target_file or "generated_steps.rb"

    issues: List[str] = []
    step_re = re.compile(r"^\s*(?:Given|When|Then|And|But)\b.*\bdo\b")
    idx = 0
    while idx < len(lines):
        masked = masked_lines[idx] if idx < len(masked_lines) else lines[idx]
        if not step_re.search(masked):
            idx += 1
            continue

        start_idx = idx
        depth = 0
        while idx < len(lines):
            masked_line = masked_lines[idx] if idx < len(masked_lines) else lines[idx]
            code_part = masked_line.split("#", 1)[0]
            depth += len(re.findall(r"\bdo\b", code_part))
            depth -= len(re.findall(r"^\s*end\b", code_part))
            if depth <= 0 and idx > start_idx:
                break
            idx += 1

        body_lines = max(0, idx - start_idx - 1)
        if body_lines > max_len:
            issues.append(
                f"{display_file}:{start_idx + 1}:1: C: Metrics/BlockLength: "
                f"Block has too many lines. [{body_lines}/{max_len}]\n"
                f"{lines[start_idx].strip()} ..."
            )
        idx += 1

    return issues


def _ruby_suppressed_exception_issues(
    code: str,
    snapshot_path: Optional[str],
    target_file: Optional[str],
) -> List[str]:
    """Detecta `Lint/SuppressedException` claro: bloco `rescue` sem corpo."""
    if not code.strip():
        return []
    try:
        from src.core.lint_profile import infer_lint_profile

        profile = infer_lint_profile(snapshot_path or "", "ruby", target_file=target_file)
        if "rubocop" not in profile.tools:
            return []
    except Exception:
        return []

    lines = code.splitlines()
    try:
        masked_lines = mask_strings_and_comments(code, "ruby").splitlines()
    except Exception:
        masked_lines = lines

    if snapshot_path and target_file:
        try:
            display_file = str(Path(target_file).resolve().relative_to(Path(snapshot_path).resolve()))
        except Exception:
            display_file = target_file
    else:
        display_file = target_file or "generated_steps.rb"

    issues: List[str] = []
    rescue_re = re.compile(r"^\s*rescue\b")
    branch_end_re = re.compile(r"^\s*(?:rescue\b|else\b|ensure\b|end\b)")
    for idx, masked in enumerate(masked_lines):
        if not rescue_re.match(masked):
            continue

        body_has_code = False
        scan_idx = idx + 1
        while scan_idx < len(lines):
            raw_line = lines[scan_idx]
            masked_line = masked_lines[scan_idx] if scan_idx < len(masked_lines) else raw_line
            stripped = raw_line.strip()
            masked_stripped = masked_line.strip()
            if not stripped or stripped.startswith("#"):
                scan_idx += 1
                continue
            if branch_end_re.match(masked_line):
                break
            if masked_stripped:
                body_has_code = True
            break

        if not body_has_code:
            source_line = lines[idx].rstrip()
            column = len(source_line) - len(source_line.lstrip()) + 1
            caret_width = max(0, column - 1)
            marker_width = max(1, len(source_line.strip()))
            issues.append(
                f"{display_file}:{idx + 1}:{column}: W: Lint/SuppressedException: "
                "Do not suppress exceptions.\n"
                f"{source_line}\n"
                f"{' ' * caret_width}{'^' * marker_width}"
            )

    return issues


def _ruby_useless_assignment_issues(
    code: str,
    snapshot_path: Optional[str],
    target_file: Optional[str],
) -> List[str]:
    """Detecta assignments locais claramente não lidos dentro de steps Ruby."""
    if not code.strip():
        return []
    try:
        from src.core.lint_profile import infer_lint_profile

        profile = infer_lint_profile(snapshot_path or "", "ruby", target_file=target_file)
        if "rubocop" not in profile.tools:
            return []
    except Exception:
        return []

    lines = code.splitlines()
    try:
        masked_lines = mask_strings_and_comments(code, "ruby").splitlines()
    except Exception:
        masked_lines = lines

    if snapshot_path and target_file:
        try:
            display_file = str(Path(target_file).resolve().relative_to(Path(snapshot_path).resolve()))
        except Exception:
            display_file = target_file
    else:
        display_file = target_file or "generated_steps.rb"

    issues: List[str] = []
    step_re = re.compile(r"^\s*(?:Given|When|Then|And|But)\b.*\bdo\b")
    assignment_re = re.compile(
        r"^(?P<indent>\s*)(?P<var>[a-z][a-zA-Z0-9_]*)\s*=\s*(?!=)"
    )
    idx = 0
    while idx < len(lines):
        masked = masked_lines[idx] if idx < len(masked_lines) else lines[idx]
        if not step_re.search(masked):
            idx += 1
            continue

        start_idx = idx
        depth = 0
        while idx < len(lines):
            masked_line = masked_lines[idx] if idx < len(masked_lines) else lines[idx]
            code_part = masked_line.split("#", 1)[0]
            depth += len(re.findall(r"\bdo\b", code_part))
            depth -= len(re.findall(r"^\s*end\b", code_part))
            if depth <= 0 and idx > start_idx:
                break
            idx += 1

        end_idx = idx
        for line_idx in range(start_idx + 1, end_idx):
            masked_line = masked_lines[line_idx] if line_idx < len(masked_lines) else lines[line_idx]
            match = assignment_re.match(masked_line)
            if not match:
                continue
            variable = match.group("var")
            if variable.startswith("_"):
                continue
            tail = "\n".join(masked_lines[line_idx + 1:end_idx])
            if re.search(rf"\b{re.escape(variable)}\b", tail):
                continue
            original_tail = "\n".join(lines[line_idx + 1:end_idx])
            if re.search(rf"#\{{[^}}]*\b{re.escape(variable)}\b", original_tail):
                continue
            source_line = lines[line_idx].rstrip()
            column = match.start("var") + 1
            issues.append(
                f"{display_file}:{line_idx + 1}:{column}: W: Lint/UselessAssignment: "
                f"Useless assignment to variable - {variable}.\n"
                f"{source_line}\n"
                f"{' ' * (column - 1)}{'^' * len(variable)}"
            )
        idx += 1

    return issues


def _line_for_offset(code: str, offset: int) -> int:
    return code[:offset].count("\n") + 1


def _relative_module_candidates(base_dir: Path, module_path: str, normalized_language: str) -> List[Path]:
    raw = base_dir / module_path
    suffixes = {
        "typescript": [".ts", ".tsx", ".js", ".jsx", ".json"],
        "javascript": [".js", ".cjs", ".mjs", ".ts", ".json"],
        "nodejs": [".js", ".cjs", ".mjs", ".ts", ".json"],
        "ruby": [".rb"],
    }.get(normalized_language, [])

    candidates = [raw]
    if raw.suffix:
        return candidates

    candidates.extend(raw.with_suffix(suffix) for suffix in suffixes)
    candidates.extend((raw / f"index{suffix}") for suffix in suffixes)
    return candidates


def _relative_import_issues(
    code: str,
    target_file: Optional[str],
    normalized_language: str,
) -> List[LanguageValidationIssue]:
    if not target_file or normalized_language not in {"typescript", "javascript", "nodejs", "ruby"}:
        return []

    base_dir = Path(target_file).parent
    if not base_dir.exists():
        return []

    patterns: List[re.Pattern[str]] = []
    if normalized_language in {"typescript", "javascript", "nodejs"}:
        patterns = [
            re.compile(r"\bfrom\s+['\"](\.{1,2}/[^'\"]+)['\"]"),
            re.compile(r"\brequire\(\s*['\"](\.{1,2}/[^'\"]+)['\"]\s*\)"),
        ]
    elif normalized_language == "ruby":
        patterns = [
            re.compile(r"\brequire_relative\s+['\"]([^'\"]+)['\"]"),
        ]

    issues: List[LanguageValidationIssue] = []
    seen_modules: set[str] = set()
    for pattern in patterns:
        for match in pattern.finditer(code or ""):
            module_path = match.group(1).strip()
            if normalized_language != "ruby" and not module_path.startswith((".", "..")):
                continue
            if module_path in seen_modules:
                continue
            seen_modules.add(module_path)
            candidates = _relative_module_candidates(base_dir, module_path, normalized_language)
            # Também aceita quando o caminho aponta para um diretório existente
            # (barrels/pacotes resolvidos por bundler/loader que não batem exatamente
            # com a lista de sufixos aqui) — evita falso positivo.
            if (base_dir / module_path).is_dir() or any(candidate.exists() for candidate in candidates):
                continue
            issues.append(
                LanguageValidationIssue(
                    # WARNING, não ERROR: o resolvedor de import é heurístico (não
                    # entende path alias de tsconfig, barrels não-padrão, etc.). Um
                    # import realmente inexistente é pego pelo Docker, que devolve o
                    # erro real do compilador para a correção. Não bloqueamos localmente.
                    severity=LanguageValidationSeverity.WARNING,
                    message=f"Relative import/require does not resolve: `{module_path}`",
                    line=_line_for_offset(code, match.start(1)),
                    suggestion="Use an existing local file path or remove the invented import",
                )
            )
    return issues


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
    persist_auto_fixes: bool = True,
    write_candidate_for_project_checks: bool = False,
) -> Dict[str, Any]:
    normalized_language = _normalize_language(language, file_extension)
    fixed_code, was_fixed, corrections, syntax_issues = validate_and_fix(
        code,
        language=normalized_language,
    )
    format_fixed_code, format_corrections = _apply_format_guardrails(fixed_code, normalized_language)
    if format_corrections:
        fixed_code = format_fixed_code
        was_fixed = True
        corrections.extend(format_corrections)

    # Autocorreção de lint Ruby (rubocop -a) — determinística, ataca a causa nº1 de
    # falha Ruby observada (rubocop reprovando o teste). Best-effort; ver _ruby_safe_autocorrect.
    rubo_fixed_code, rubo_corrections = _ruby_safe_autocorrect(
        fixed_code, normalized_language, target_file, snapshot_path
    )
    if rubo_corrections:
        fixed_code = rubo_fixed_code
        was_fixed = True
        corrections.extend(rubo_corrections)

    # Quebra determinística de LineLength (puro Python, sem rubocop/Docker). Roda depois
    # do autocorrect: pega o que o `rubocop -a` não quebra (chamadas com args longos) e
    # cobre o caso comum em que o rubocop do host nem existe. Vale para geração E correção
    # (ambas passam pelo gate antes do Docker).
    if normalized_language == "ruby":
        line_wrapped_code, line_wrap_n = _wrap_ruby_line_length(
            fixed_code, snapshot_path, target_file
        )
        if line_wrap_n:
            fixed_code = line_wrapped_code
            was_fixed = True
            corrections.append(
                f"Quebradas {line_wrap_n} linha(s) Ruby acima do limite Layout/LineLength (determinístico)"
            )

    # As heurísticas de regex (SyntaxValidator) viravam falso positivo com frequência
    # (ex.: `Given("I do a GET ...") do` acusado de "aspas não fechadas" porque o texto
    # do step contém "do"; template literals multi-linha; import multi-linha). Elas agora
    # são apenas ADVISORY: nunca bloqueiam. O bloqueio de sintaxe é delegado ao parser
    # real da linguagem (ruby -c / node --check), coerente com "Docker é a fonte de verdade".
    heuristic_syntax_errors = [i for i in syntax_issues if i.severity == SyntaxValidationSeverity.ERROR]
    syntax_warnings = [i for i in syntax_issues if i.severity == SyntaxValidationSeverity.WARNING]
    syntax_warnings.extend(heuristic_syntax_errors)

    language_result = validate_language_code(fixed_code, normalized_language)
    language_errors_raw = [
        i for i in language_result.get("issues", [])
        if i.severity == LanguageValidationSeverity.ERROR
    ]
    # Checagens extra do gate: algumas são WARNING (resolvedor de import) e outras
    # ERROR (nome de classe/pacote Java). Respeita a severidade de cada uma.
    appended_issues: List[LanguageValidationIssue] = []
    appended_issues.extend(_relative_import_issues(fixed_code, target_file, normalized_language))
    appended_issues.extend(_java_target_package_issues(fixed_code, target_file, normalized_language))
    appended_issues.extend(_java_target_class_issues(fixed_code, target_file, normalized_language))
    language_errors_raw.extend(
        i for i in appended_issues if i.severity == LanguageValidationSeverity.ERROR
    )
    appended_warnings = [
        i for i in appended_issues if i.severity == LanguageValidationSeverity.WARNING
    ]
    language_errors = [i for i in language_errors_raw if not _is_non_blocking_language_error(i)]
    language_warnings = [
        i for i in language_result.get("issues", [])
        if i.severity == LanguageValidationSeverity.WARNING
    ] + [i for i in language_errors_raw if _is_non_blocking_language_error(i)] + appended_warnings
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

    # Autoridade de bloqueio de sintaxe: parser real da linguagem (quando confiável e
    # disponível). Só bloqueia quando o parser efetivamente REPROVA o código.
    real_syntax_ok, real_syntax_error = _real_parser_syntax_verdict(fixed_code, normalized_language)
    syntax_blocking = real_syntax_ok is False
    syntax_errors: List[Any] = []
    if syntax_blocking:
        first_line = real_syntax_error.strip().splitlines()[0] if real_syntax_error.strip() else "syntax error"
        syntax_errors = [
            SyntaxValidationIssue(
                severity=SyntaxValidationSeverity.ERROR,
                message=f"Parser {normalized_language} rejected the code: {first_line}",
                suggestion="Fix the syntax error reported by the language parser",
            )
        ]
    elif real_syntax_ok is None:
        structural_syntax_errors = _structural_syntax_issues_without_parser(
            fixed_code,
            normalized_language,
        )
        if structural_syntax_errors:
            syntax_blocking = True
            syntax_errors = structural_syntax_errors[:5]

    if persist_auto_fixes and target_file and fixed_code != code:
        try:
            Path(target_file).write_text(fixed_code, encoding="utf-8")
        except Exception:
            # O pipeline fará uma nova persistência após o gate; aqui é best-effort
            pass

    project_check_results: Dict[str, PreExecutionCheckResult] = {}
    if enable_host_project_checks:
        restore_content: Optional[str] = None
        target_path = Path(target_file) if target_file else None
        wrote_temp_candidate = False
        if write_candidate_for_project_checks and target_path:
            try:
                restore_content = target_path.read_text(encoding="utf-8") if target_path.exists() else None
                target_path.parent.mkdir(parents=True, exist_ok=True)
                target_path.write_text(fixed_code, encoding="utf-8")
                wrote_temp_candidate = True
            except Exception:
                restore_content = None
                wrote_temp_candidate = False
        try:
            inferred_checks = infer_pre_execution_checks(
                snapshot_path,
                language=normalized_language,
                target_file=target_file,
                scenario_name=scenario_name,
            )
            non_lint_checks = {
                stage: check for stage, check in inferred_checks.items()
                if stage != "lint"
            }
            project_check_results = run_pre_execution_checks(
                non_lint_checks,
                snapshot_path=snapshot_path,
                audit_context=audit_context,
            ) if non_lint_checks else {}
        finally:
            if wrote_temp_candidate and target_path:
                try:
                    if restore_content is None:
                        target_path.unlink(missing_ok=True)
                    else:
                        target_path.write_text(restore_content, encoding="utf-8")
                except Exception:
                    pass
    project_check_results["lint"] = _skipped_lint_result(
        "lint local ignorado; Docker e a fonte de verdade neste fluxo",
        "docker_is_source_of_truth",
    )
    ruby_metric_issues: List[str] = []
    ruby_suppressed_exception_issues: List[str] = []
    ruby_useless_assignment_issues: List[str] = []
    if normalized_language == "ruby":
        ruby_metric_issues = _ruby_block_length_issues(
            fixed_code,
            snapshot_path=snapshot_path,
            target_file=target_file,
        )
        ruby_suppressed_exception_issues = _ruby_suppressed_exception_issues(
            fixed_code,
            snapshot_path=snapshot_path,
            target_file=target_file,
        )
        # Blocos longos geram cascatas de assignments não usados; mantenha o blocker
        # primário no cop estrutural primeiro para não poluir a correção.
        if not ruby_metric_issues:
            ruby_useless_assignment_issues = _ruby_useless_assignment_issues(
                fixed_code,
                snapshot_path=snapshot_path,
                target_file=target_file,
            )
        ruby_lint_issues = (
            ruby_metric_issues
            + ruby_suppressed_exception_issues
            + ruby_useless_assignment_issues
        )
        if ruby_lint_issues:
            semantic_lint = bool(ruby_suppressed_exception_issues or ruby_useless_assignment_issues)
            project_check_results["lint"] = PreExecutionCheckResult(
                stage="lint",
                status="failed",
                command=None,
                origin=(
                    "deterministic_ruby_lint"
                    if semantic_lint
                    else "deterministic_ruby_metrics"
                ),
                summary=f"{len(ruby_lint_issues)} RuboCop lint issue(s)",
                output="\n\n".join(ruby_lint_issues),
                reason=(
                    "deterministic_rubocop_lint"
                    if semantic_lint
                    else "deterministic_rubocop_metrics"
                ),
            )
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
                "summary": "lint check not inferred for this project",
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
            "warning_issues": [_format_issue(issue) for issue in language_warnings[:5]],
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
