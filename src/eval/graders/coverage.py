"""
StepCoverageGrader — grader determinístico de cobertura de step definitions.

Tipo: code-based (análise estática do transcript)

Avalia se o código gerado implementa step definitions para TODOS os passos
declarados no arquivo Gherkin (Given/When/Then/And/But).

A análise é language-aware:
  - Node.js / TypeScript : Given('pattern', ...) ou Given(/regex/, ...)
  - Java                 : @Given("pattern") ou @Given("^regex$")
  - Ruby                 : Given('pattern') ou Given(/regex/)

Referência: "Demystifying Evals for AI Agents" — Anthropic Engineering, 2025
  Coding agent evals: "heuristics-based code quality rules can evaluate the
  generated code based on more than passing tests."
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from src.eval.graders.base import BaseGrader
from src.eval.task import Assertion, GraderResult, Trial


# ─────────────────────────────────────────────────────────────────────────────
# Extração de steps Gherkin
# ─────────────────────────────────────────────────────────────────────────────

_GHERKIN_STEP_RE = re.compile(
    r"^\s*(?:Given|When|Then|And|But)\s+(.+)$", re.MULTILINE | re.IGNORECASE
)

# Substitui parâmetros Gherkin (Cucumber Expression / regex comum) por \S+
_PARAM_PATTERNS = [
    (re.compile(r'\{string\}'),  r'(?:["\'][^"\']*["\'])'),
    (re.compile(r'\{int\}'),     r'\d+'),
    (re.compile(r'\{float\}'),   r'[\d.]+'),
    (re.compile(r'\{word\}'),    r'\w+'),
    (re.compile(r'\{[^}]+\}'),   r'.+'),   # parâmetros genéricos
    (re.compile(r'"[^"]+"'),     r'(?:["\'][^"\']*["\'])'),  # valores literais entre ""
]


def _gherkin_to_pattern(step_text: str) -> re.Pattern:
    """
    Converte um texto de step Gherkin em regex para matching aproximado.

    Ex.: 'the user {string} logs in' → r'the user .+ logs in'
    """
    p = re.escape(step_text.strip())
    # Restaura parâmetros que foram escapados
    p = p.replace(r'\{', '{').replace(r'\}', '}')
    p = p.replace(r'\"', '"')
    # Usa lambda para evitar interpretação de backslashes no replacement
    for orig_re, replacement in _PARAM_PATTERNS:
        repl = replacement  # captura no closure
        p = orig_re.sub(lambda m, r=repl: r, p)
    return re.compile(p, re.IGNORECASE)


def extract_gherkin_steps(feature_content: str) -> List[str]:
    """Extrai todos os textos de step do arquivo Gherkin."""
    return [m.group(1).strip() for m in _GHERKIN_STEP_RE.finditer(feature_content)]


# ─────────────────────────────────────────────────────────────────────────────
# Extração de step patterns por linguagem
# ─────────────────────────────────────────────────────────────────────────────

def _extract_nodejs(code: str) -> List[str]:
    """Node.js / TypeScript: Given('pattern') ou Given(/regex/)."""
    patterns: List[str] = []
    # String literals simples ou template
    string_re = re.compile(
        r'''(?:Given|When|Then|And|But)\s*\(\s*['"`]([^'"`]+)['"`]''',
        re.MULTILINE,
    )
    patterns.extend(m.group(1) for m in string_re.finditer(code))
    # Regex literals
    regex_re = re.compile(
        r'(?:Given|When|Then|And|But)\s*\(\s*/\^?([^/]+?)\$?/',
        re.MULTILINE,
    )
    patterns.extend(m.group(1) for m in regex_re.finditer(code))
    return patterns


def _extract_java(code: str) -> List[str]:
    """Java: @Given("pattern") ou @Given("^regex$")."""
    patterns: List[str] = []
    annotation_re = re.compile(
        r'@(?:Given|When|Then|And|But)\s*\(\s*"([^"]+)"',
        re.MULTILINE,
    )
    for m in annotation_re.finditer(code):
        p = m.group(1).lstrip('^').rstrip('$')
        patterns.append(p)
    return patterns


def _extract_ruby(code: str) -> List[str]:
    """Ruby: Given('pattern') { } ou Given(/regex/) { }."""
    patterns: List[str] = []
    string_re = re.compile(
        r'''(?:Given|When|Then|And|But)\s*\(\s*['"]([^'"]+)['"]''',
        re.MULTILINE,
    )
    patterns.extend(m.group(1) for m in string_re.finditer(code))
    regex_re = re.compile(
        r'(?:Given|When|Then|And|But)\s+/\^?([^/]+?)\$?/',
        re.MULTILINE,
    )
    patterns.extend(m.group(1) for m in regex_re.finditer(code))
    return patterns


_EXTRACTORS = {
    "nodejs":      _extract_nodejs,
    "javascript":  _extract_nodejs,
    "typescript":  _extract_nodejs,
    "java":        _extract_java,
    "ruby":        _extract_ruby,
}


def extract_step_patterns(code: str, language: str) -> List[str]:
    """Extrai todos os padrões de step definition do código gerado."""
    lang = language.lower()
    extractor = _EXTRACTORS.get(lang, _extract_nodejs)
    return extractor(code)


# ─────────────────────────────────────────────────────────────────────────────
# Matching: step Gherkin ↔ step pattern
# ─────────────────────────────────────────────────────────────────────────────

# Converte Cucumber Expressions dos patterns em regex para testar contra o step
_CUCUMBER_EXPR_TO_REGEX = [
    (re.compile(r'\{string\}'), r'["\'][^"\']*["\']'),
    (re.compile(r'\{int\}'),    r'\d+'),
    (re.compile(r'\{float\}'),  r'[\d.]+'),
    (re.compile(r'\{word\}'),   r'\w+'),
    (re.compile(r'\{[^}]+\}'),  r'.+'),
]

# Regex patterns em step definitions (captura grupos)
_REGEX_GROUP_RE = re.compile(r'\(([^)]+)\)')


def _pattern_to_regex(step_pattern: str) -> Optional[re.Pattern]:
    """
    Converte um step definition pattern (Cucumber Expression ou regex) em
    um re.Pattern que pode ser testado contra o texto do step Gherkin.
    """
    p = re.escape(step_pattern.strip())
    # Restaura curlies escapadas para tratar Cucumber Expressions
    p = p.replace(r'\{', '{').replace(r'\}', '}')
    for expr_re, repl in _CUCUMBER_EXPR_TO_REGEX:
        p = expr_re.sub(lambda m, r=repl: r, p)
    try:
        return re.compile(p, re.IGNORECASE)
    except re.error:
        return None


def _step_is_covered(gherkin_step: str, step_patterns: List[str]) -> Tuple[bool, Optional[str]]:
    """
    Verifica se um step Gherkin tem uma step definition correspondente.

    Abordagem dupla:
      1. Converte o PATTERN em regex e testa contra o step Gherkin (principal)
      2. Fallback: correspondência textual normalizada

    Retorna (covered, matched_pattern_or_None).
    """
    step_clean = gherkin_step.strip()

    for p in step_patterns:
        # ── 1. Padrão → regex → match com step Gherkin real ─────────────
        regex = _pattern_to_regex(p)
        if regex:
            try:
                if regex.fullmatch(step_clean) or regex.search(step_clean):
                    return True, p
            except re.error:
                pass

        # ── 2. Regex literal do step definition → match com step ─────────
        try:
            if re.search(p, step_clean, re.IGNORECASE):
                return True, p
        except re.error:
            pass

        # ── 3. Correspondência textual normalizada (remove parâmetros) ────
        # Remove valores entre aspas do step Gherkin e {placeholders} do pattern
        norm_step = re.sub(r'"[^"]*"', '', step_clean).lower().strip()
        norm_pat  = re.sub(r'\{[^}]+\}', '', p).lower().strip()
        norm_pat  = re.sub(r'[\\^$()[\]+?.*|]', '', norm_pat).strip()
        if norm_pat and len(norm_pat) >= 4 and norm_pat in norm_step:
            return True, p

    return False, None


# ─────────────────────────────────────────────────────────────────────────────
# Grader
# ─────────────────────────────────────────────────────────────────────────────

class StepCoverageGrader(BaseGrader):
    """
    Grader de cobertura estática: verifica se todos os steps Gherkin
    possuem step definitions no código gerado.

    Score = steps_cobertos / total_steps_gherkin
    """

    grader_type    = "code"
    pass_threshold = 0.8   # 80% de cobertura mínima
    name           = "step_coverage"

    def grade(self, trial: Trial) -> GraderResult:
        transcript = trial.transcript
        feature    = transcript.pipeline_result.get("feature_content", "")

        # Se o feature content não está no pipeline_result, tenta via task_id
        # (o harness injeta via snapshot quando disponível)
        if not feature:
            snapshot = transcript.pipeline_result.get("_snapshot", {})
            feature  = snapshot.get("feature_content", "")

        code     = transcript.final_code or ""
        language = transcript.language

        if not feature:
            return self._make_result(
                score=0.0,
                assertions=[Assertion(
                    name="feature_available", passed=False, score=0.0,
                    detail="Feature content não disponível no transcript",
                )],
                error="feature_content ausente",
            )

        if not code:
            return self._make_result(
                score=0.0,
                assertions=[Assertion(
                    name="code_generated", passed=False, score=0.0,
                    detail="Nenhum código gerado (trial falhou antes da geração)",
                )],
            )

        gherkin_steps   = extract_gherkin_steps(feature)
        step_patterns   = extract_step_patterns(code, language)
        n_steps         = len(gherkin_steps)

        if n_steps == 0:
            return self._make_result(
                score=1.0,
                assertions=[Assertion(
                    name="gherkin_steps_found", passed=True, score=1.0,
                    detail="Nenhum step Gherkin encontrado (feature vazia ou apenas cenário de background)",
                )],
                details={"n_gherkin_steps": 0, "n_defined_patterns": len(step_patterns)},
            )

        assertions: list[Assertion] = []
        covered = 0

        for step in gherkin_steps:
            ok, matched = _step_is_covered(step, step_patterns)
            if ok:
                covered += 1
            assertions.append(Assertion(
                name   = f"step:{step[:60]}",
                passed = ok,
                score  = 1.0 if ok else 0.0,
                detail = f"→ '{matched}'" if ok else "Sem step definition correspondente",
            ))

        coverage = covered / n_steps

        return self._make_result(
            score      = coverage,
            assertions = assertions,
            details    = {
                "n_gherkin_steps":    n_steps,
                "n_covered":          covered,
                "n_missing":          n_steps - covered,
                "n_defined_patterns": len(step_patterns),
                "language":           language,
                "coverage_pct":       round(coverage * 100, 1),
            },
        )
