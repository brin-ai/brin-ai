"""
ProjectInfo — Detecção dinâmica de linguagem, framework e dependências.

Lê os arquivos de configuração do projeto (package.json, pom.xml, build.gradle,
Gemfile) sem assumir nenhuma versão pré-estabelecida. Todas as informações são
extraídas dinamicamente do projeto real.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional


# Extensão de arquivo → linguagem para a cerca de código no prompt. Inclui as
# extensões do sistema-sob-teste (web) para que JS/HTML/CSS não sejam rotulados
# com a linguagem do teste (indutor de contaminação).
_EXT_LANG = {
    ".ts": "typescript", ".tsx": "typescript",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".java": "java",
    ".rb": "ruby",
    ".html": "html", ".htm": "html",
    ".css": "css",
    ".json": "json",
    ".vue": "vue",
}

NO_SYSTEM_CODE_SENTINEL = "NO_SYSTEM_CODE_FILES"
LEGACY_NO_SYSTEM_CODE_SENTINEL = "_Nenhum arquivo de sistema_"


def is_no_system_code(value: object) -> bool:
    text = str(value or "").strip()
    return not text or text in {NO_SYSTEM_CODE_SENTINEL, LEGACY_NO_SYSTEM_CODE_SENTINEL}


class ProjectInfo:
    """Metadados detectados dinamicamente do projeto."""

    def __init__(self, language: str, snapshot_path: str):
        self.language = language.lower()
        self.snapshot_path = Path(snapshot_path)

        # Node.js
        self.is_typescript: bool = False
        self.node_runner: Optional[str] = None      # "ts-node" | "node" | "babel-node"

        # Java
        self.build_tool: Optional[str] = None       # "maven" | "gradle"
        self.java_runner: Optional[str] = None      # "junit4" | "junit5" | "testng"

        # Ruby
        self.ruby_test_framework: Optional[str] = None  # "rspec" | "minitest" | "default"

        # Dependências detectadas dinamicamente (nome → versão declarada)
        self.declared_deps: Dict[str, str] = {}

        # Conteúdo bruto dos arquivos de build (para contexto completo ao LLM)
        self.build_file_name: Optional[str] = None
        self.build_file_content: Optional[str] = None

        self._detect()

    def _detect(self):
        lang = self.language
        if lang in ("nodejs", "node", "javascript", "typescript"):
            self._detect_node()
        elif lang == "java":
            self._detect_java()
        elif lang == "ruby":
            self._detect_ruby()

    # ── Node.js ───────────────────────────────────────────────────────────

    def _detect_node(self):
        pkg_path = self._find_file("package.json")
        if not pkg_path:
            return
        try:
            raw = pkg_path.read_text(encoding="utf-8", errors="replace")
            self.build_file_name    = "package.json"
            self.build_file_content = raw
            pkg = json.loads(raw)
            deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
            self.declared_deps = deps

            # Detecta TypeScript de forma dinâmica
            self.is_typescript = bool(
                "typescript" in deps
                or "ts-node" in deps
                or list(self.snapshot_path.rglob("tsconfig*.json"))[:1]
                or list(self.snapshot_path.rglob("*.ts"))[:1]
            )

            # Runner preferencial
            scripts = pkg.get("scripts", {})
            test_script = scripts.get("test", "") + scripts.get("cucumber", "")
            if "ts-node" in test_script or "ts-node" in deps:
                self.node_runner = "ts-node"
            elif "babel-node" in test_script:
                self.node_runner = "babel-node"
            else:
                self.node_runner = "node"
        except Exception:
            pass

    # ── Java ──────────────────────────────────────────────────────────────

    def _detect_java(self):
        pom    = self._find_file("pom.xml")
        gradle = self._find_file("build.gradle") or self._find_file("build.gradle.kts")

        build_file = pom or gradle
        if not build_file:
            return

        raw = build_file.read_text(encoding="utf-8", errors="replace")
        self.build_file_name    = build_file.name
        self.build_file_content = raw

        if pom:
            self.build_tool = "maven"
            # Detecta runner dinamicamente pelo conteúdo do pom
            if "junit-vintage" in raw or "junit4" in raw.lower():
                self.java_runner = "junit4"
            elif "junit-platform" in raw or "junit5" in raw.lower():
                self.java_runner = "junit5"
            elif "testng" in raw.lower():
                self.java_runner = "testng"
            else:
                self.java_runner = "junit5"

            # Extrai todas as dependências io.cucumber.*
            for m in re.finditer(
                r"<groupId>(io\.cucumber[^<]*)</groupId>\s*<artifactId>([^<]+)</artifactId>\s*<version>([^<]+)</version>",
                raw, re.DOTALL
            ):
                self.declared_deps[f"{m.group(1)}:{m.group(2)}"] = m.group(3).strip()

        elif gradle:
            self.build_tool = "gradle"
            if "junit-platform" in raw:
                self.java_runner = "junit5"
            elif "junit4" in raw.lower() or "junit-vintage" in raw:
                self.java_runner = "junit4"
            else:
                self.java_runner = "junit5"

            for m in re.finditer(
                r"['\"]io\.cucumber:([^'\":\s]+):([^'\"]+)['\"]", raw
            ):
                self.declared_deps[f"io.cucumber:{m.group(1)}"] = m.group(2).strip()

    # ── Ruby ──────────────────────────────────────────────────────────────

    def _detect_ruby(self):
        gemfile = self._find_file("Gemfile")
        if not gemfile:
            return
        raw = gemfile.read_text(encoding="utf-8", errors="replace")
        self.build_file_name    = "Gemfile"
        self.build_file_content = raw

        self.ruby_test_framework = (
            "rspec"    if "rspec"    in raw else
            "minitest" if "minitest" in raw else
            "default"
        )

        # Extrai gems com versão
        for m in re.finditer(r"gem\s+['\"]([^'\"]+)['\"](?:,\s*['\"]([^'\"]+)['\"])?", raw):
            self.declared_deps[m.group(1)] = m.group(2) or "?"

    # ── Utilitários ───────────────────────────────────────────────────────

    def _find_file(self, name: str) -> Optional[Path]:
        direct = self.snapshot_path / name
        if direct.exists():
            return direct
        found = [
            p for p in self.snapshot_path.rglob(name)
            if "node_modules" not in str(p) and ".gradle" not in str(p.parent)
        ]
        return found[0] if found else None

    @property
    def file_extension(self) -> str:
        if self.language in ("nodejs", "node", "javascript", "typescript"):
            return ".ts" if self.is_typescript else ".js"
        if self.language == "java":
            return ".java"
        if self.language == "ruby":
            return ".rb"
        return ".txt"

    def format_deps_for_prompt(self) -> str:
        """Formata dependências para prompts, priorizando sinal útil (nomes) e sem ruído de versão."""
        if not self.declared_deps:
            return ""
        lang = self.language
        names = sorted(self.declared_deps.keys())
        if lang in ("nodejs", "node", "javascript", "typescript"):
            lines = "\n".join(f"  - {name}" for name in names)
            return (
                f"## Available project dependencies (use only these):\n"
                f"{lines}\n\n"
                f"Do not import modules outside this list.\n\n"
            )
        if lang == "java":
            lines = "\n".join(f"  - {name}" for name in names)
            return f"## Detected Java dependencies ({self.build_file_name}):\n{lines}\n\n"
        if lang == "ruby":
            lines = "\n".join(f"  - {name}" for name in names)
            return f"## Available gems (Gemfile):\n{lines}\n\n"
        return ""

    def format_lang_context(self) -> str:
        """Descreve o ambiente com foco em execução (sem detalhamento de versões)."""
        lang = self.language
        if lang in ("nodejs", "node", "javascript", "typescript"):
            runner = self.node_runner or "?"
            return (
                f"## Environment: Node.js {'TypeScript' if self.is_typescript else 'JavaScript'}\n"
                f"- Runner: {runner}\n"
                f"- File language: {'TypeScript (.ts)' if self.is_typescript else 'JavaScript (.js)'}\n"
            )
        if lang == "java":
            return (
                f"## Environment: Java\n"
                f"- Build tool: {self.build_tool or '?'}\n"
                f"- Test runner: {self.java_runner or '?'}\n"
                f"- Cucumber annotations: io.cucumber.java.en\n"
            )
        if lang == "ruby":
            return (
                f"## Environment: Ruby\n"
                f"- Test framework: {self.ruby_test_framework or 'default'}\n"
            )
        return f"## Language: {lang}\n"

    def summary(self) -> str:
        parts = [f"lang={self.language}"]
        if self.language in ("nodejs", "node", "javascript", "typescript"):
            parts += [f"ts={self.is_typescript}", f"runner={self.node_runner or '?'}"]
        elif self.language == "java":
            parts += [f"build={self.build_tool or '?'}", f"runner={self.java_runner or '?'}"]
        elif self.language == "ruby":
            parts += [f"framework={self.ruby_test_framework or '?'}"]
        parts.append(f"deps={len(self.declared_deps)}")
        return " | ".join(parts)


def extract_scenario_steps(feature_content: str, scenario_name: str) -> List[str]:
    """Retorna os steps do cenário alvo, incluindo Background aplicável.

    Anota cada step com sufixo [DataTable] ou [DocString] quando detectado,
    para que o gerador de step definitions saiba que parâmetros são necessários.
    """
    gherkin_step_re = re.compile(
        r"^\s*(Given|When|Then|And|But)\s+(.+)$",
        re.IGNORECASE,
    )
    scenario_re = re.compile(
        r"^\s*Scenario(?:\s+Outline)?:\s*(.+?)\s*$",
        re.IGNORECASE,
    )
    background_re = re.compile(r"^\s*Background:\s*$", re.IGNORECASE)
    rule_re = re.compile(r"^\s*Rule:\s*(.+?)\s*$", re.IGNORECASE)
    table_row_re = re.compile(r"^\s*\|")
    docstring_re = re.compile(r'^\s*"""')

    lines = feature_content.splitlines()
    global_background_steps: List[str] = []
    rule_background_steps: List[str] = []
    active_background_steps: Optional[List[str]] = None
    inside_target_scenario = False
    inside_rule = False
    inside_docstring = False
    steps: List[str] = []

    def _format_step(match: re.Match[str]) -> str:
        keyword, text = match.group(1).strip(), match.group(2).strip()
        return f"{keyword.capitalize()} {text}"

    def _annotate_step_with_attachment(base_step: str, next_lines: List[str]) -> str:
        """Adiciona [DataTable] ou [DocString] ao step se a próxima linha indica isso."""
        for nxt in next_lines:
            stripped_nxt = nxt.strip()
            if not stripped_nxt:
                continue
            if table_row_re.match(nxt):
                return f"{base_step} [DataTable]"
            if docstring_re.match(nxt):
                return f"{base_step} [DocString]"
            break
        return base_step

    for idx, raw_line in enumerate(lines):
        line = raw_line.rstrip()
        stripped = line.strip()

        if docstring_re.match(line):
            inside_docstring = not inside_docstring
            continue

        if inside_docstring:
            continue

        if table_row_re.match(line):
            continue

        scenario_match = scenario_re.match(line)
        if scenario_match:
            if inside_target_scenario:
                break
            active_background_steps = None
            scenario_title = scenario_match.group(1).strip()
            if scenario_title.lower() == scenario_name.strip().lower():
                steps.extend(global_background_steps)
                if inside_rule and rule_background_steps:
                    steps.extend(rule_background_steps)
                inside_target_scenario = True
            continue

        if rule_re.match(line):
            if inside_target_scenario:
                break
            inside_rule = True
            rule_background_steps = []
            active_background_steps = None
            continue

        if background_re.match(line):
            active_background_steps = rule_background_steps if inside_rule else global_background_steps
            active_background_steps.clear()
            continue

        if stripped.startswith("Feature:"):
            if inside_target_scenario:
                break
            active_background_steps = None
            continue

        if stripped.startswith("@"):
            if inside_target_scenario:
                break
            continue

        step_match = gherkin_step_re.match(line)
        if step_match:
            base = _format_step(step_match)
            annotated = _annotate_step_with_attachment(base, lines[idx + 1:idx + 4])
            if inside_target_scenario:
                steps.append(annotated)
            elif active_background_steps is not None:
                active_background_steps.append(annotated)
            continue

        if stripped and active_background_steps is not None:
            active_background_steps = None

    if not steps:
        # fallback: pega todos os steps da feature
        for kw, text in gherkin_step_re.findall(feature_content):
            steps.append(f"{kw.capitalize()} {text.strip()}")
    return steps


def read_system_code_files(
    files: List[dict], file_extension: str, max_chars_per_file: Optional[int] = 3000
) -> str:
    """Formata arquivos de sistema para contexto no prompt.

    A cerca de código e a extração de "surface" usam a extensão REAL de cada arquivo
    (derivada do próprio path), não a linguagem do alvo. Sem isso, o código-fonte do
    sistema-sob-teste (ex.: `.js`/`.html` de um app web) era rotulado com a linguagem
    do teste (ex.: ```ruby) — forte indutor de contaminação de linguagem no prompt.
    """
    default_lang = _EXT_LANG.get(file_extension, "")
    parts = []
    for f in files:
        raw_content = f.get("content") or ""
        if max_chars_per_file is None or max_chars_per_file <= 0:
            content = raw_content
            truncated = False
        else:
            content = raw_content[:max_chars_per_file]
            truncated = len(raw_content) > max_chars_per_file
        note = " [truncated]" if truncated else ""
        display_path = f.get("path") or f.get("name") or "unknown"
        file_ext = Path(display_path).suffix.lower() or (file_extension or "")
        lang = _EXT_LANG.get(file_ext, default_lang)
        surface_lines = _extract_system_surface_lines(raw_content, file_ext, display_path)
        surface_block = ""
        if surface_lines:
            surface_block = "Key surface:\n" + "\n".join(f"- {line}" for line in surface_lines) + "\n"
        parts.append(f"### {display_path}{note}\n{surface_block}```{lang}\n{content}\n```")
    return "\n\n".join(parts) or NO_SYSTEM_CODE_SENTINEL


def _extract_system_surface_lines(
    content: str,
    file_extension: str,
    display_path: str,
    *,
    max_items: int = 6,
) -> List[str]:
    """Extrai linhas de alto sinal de arquivos de sistema para orientar o LLM."""
    ext = (file_extension or "").lower()
    if not content.strip():
        return []

    if ext in {".ts", ".js"}:
        patterns = (
            r"\b(?:export\s+)?(?:abstract\s+)?(?:class|interface|type|enum)\b",
            r"\b(?:public|private|protected|static|readonly|async|get|set)\s+[A-Za-z_]\w*\s*\(",
            r"\b(?:async\s+)?[A-Za-z_]\w*\s*\([^)]*\)\s*(?::\s*[^={]+)?\s*\{",
            r"\b(?:router|app)\.(?:get|post|put|patch|delete)\s*\(",
            r"\b(?:const|let|var)\s+[A-Za-z_]\w*\s*=\s*(?:async\s*)?\([^)]*\)\s*=>",
        )
    elif ext == ".rb":
        patterns = (
            r"^\s*(?:class|module)\s+\w+",
            r"^\s*def\s+[A-Za-z_]\w*[!?=]?\s*(?:\([^)]*\))?",
            r"\b(?:get|post|put|patch|delete)\s+['\"][^'\"]+['\"]",
        )
    elif ext == ".java":
        patterns = (
            r"\b(?:public\s+)?(?:class|interface|enum)\s+\w+",
            r"\b(?:public|protected|private)\s+(?:static\s+)?(?:final\s+)?[\w<>\[\], ?]+\s+[A-Za-z_]\w*\s*\([^)]*\)\s*\{",
            r"\b(?:get|post|put|patch|delete)\s*\(\s*['\"][^'\"]+['\"]",
        )
    else:
        patterns = ()

    extracted: List[str] = []
    seen = set()
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "//", "*", "/*")):
            continue
        if not any(re.search(pattern, line) for pattern in patterns):
            continue
        normalized = re.sub(r"\s+", " ", line)
        method_like = re.match(r"^(?:async\s+)?([A-Za-z_]\w*)\s*\(", normalized)
        if method_like and method_like.group(1) in {"if", "for", "while", "switch", "catch"}:
            continue
        if len(normalized) > 140:
            normalized = normalized[:137] + "..."
        formatted = f"{display_path} :: {normalized}"
        if formatted in seen:
            continue
        seen.add(formatted)
        extracted.append(formatted)
        if len(extracted) >= max_items:
            break
    return extracted
