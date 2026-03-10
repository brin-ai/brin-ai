"""
ProjectInfo — Detecção dinâmica de linguagem, versão, framework e dependências.

Lê os arquivos de configuração do projeto (package.json, pom.xml, build.gradle,
Gemfile) sem assumir nenhuma versão pré-estabelecida. Todas as informações são
extraídas dinamicamente do projeto real.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional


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
        """Formata dependências detectadas para inclusão em prompt — sem versões hardcoded."""
        if not self.declared_deps:
            return ""
        lang = self.language
        if lang in ("nodejs", "node", "javascript", "typescript"):
            lines = "\n".join(
                f"  - \"{name}\": \"{ver}\"" for name, ver in sorted(self.declared_deps.items())
            )
            return (
                f"## ✅ Dependências disponíveis no projeto (use APENAS estas):\n"
                f"{lines}\n\n"
                f"  ⚠️  NÃO importe nenhum módulo que não esteja nesta lista.\n\n"
            )
        if lang == "java":
            lines = "\n".join(
                f"  - {name}: {ver}" for name, ver in sorted(self.declared_deps.items())
            )
            return f"## Dependências Cucumber (do {self.build_file_name}):\n{lines}\n\n"
        if lang == "ruby":
            lines = "\n".join(
                f"  - gem \"{name}\" ({ver})" for name, ver in sorted(self.declared_deps.items())
            )
            return f"## Gems disponíveis (do Gemfile):\n{lines}\n\n"
        return ""

    def format_lang_context(self) -> str:
        """Descreve o ambiente de execução detectado dinamicamente."""
        lang = self.language
        if lang in ("nodejs", "node", "javascript", "typescript"):
            cucumber_ver = self.declared_deps.get("@cucumber/cucumber") or self.declared_deps.get("cucumber") or "?"
            runner = self.node_runner or "?"
            return (
                f"## Ambiente: Node.js {'TypeScript' if self.is_typescript else 'JavaScript'}\n"
                f"- Runner: {runner}\n"
                f"- @cucumber/cucumber: {cucumber_ver}\n"
                f"- Linguagem do arquivo: {'TypeScript (.ts)' if self.is_typescript else 'JavaScript (.js)'}\n"
            )
        if lang == "java":
            cucumber_ver = next(
                (v for k, v in self.declared_deps.items() if "cucumber" in k), "?"
            )
            return (
                f"## Ambiente: Java\n"
                f"- Build tool: {self.build_tool or '?'}\n"
                f"- Test runner: {self.java_runner or '?'}\n"
                f"- Cucumber-JVM: {cucumber_ver}\n"
                f"- Annotations: io.cucumber.java.en (ou .pt se feature em português)\n"
            )
        if lang == "ruby":
            cucumber_ver = self.declared_deps.get("cucumber") or "?"
            return (
                f"## Ambiente: Ruby\n"
                f"- Framework de teste: {self.ruby_test_framework or 'default'}\n"
                f"- cucumber: {cucumber_ver}\n"
            )
        return f"## Linguagem: {lang}\n"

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
    """Retorna todos os steps do cenário alvo, incluindo o keyword Gherkin."""
    _GHERKIN_STEP_RE = re.compile(
        r"^\s*(Given|When|Then|And|But)\s+(.+)$", re.IGNORECASE | re.MULTILINE
    )
    lines = feature_content.splitlines()
    inside, steps = False, []
    last_main_kw = "Given"  # rastreia o keyword principal para resolver "And"/"But"
    for line in lines:
        if re.search(
            r"Scenario(?:\s+Outline)?:\s*" + re.escape(scenario_name), line, re.IGNORECASE
        ):
            inside = True
            continue
        if inside:
            if re.match(r"\s*(?:Scenario|Feature|Background|Rule|@)", line) and line.strip():
                break
            m = _GHERKIN_STEP_RE.match(line)
            if m:
                kw, text = m.group(1).strip(), m.group(2).strip()
                if kw.lower() in ("given", "when", "then"):
                    last_main_kw = kw.capitalize()
                # Usa o keyword real (expande And/But para o último keyword principal)
                resolved_kw = last_main_kw if kw.lower() in ("and", "but") else kw.capitalize()
                steps.append(f"{resolved_kw} {text}")
    if not steps:
        # fallback: pega todos os steps da feature
        for kw, text in _GHERKIN_STEP_RE.findall(feature_content):
            steps.append(f"{kw.capitalize()} {text.strip()}")
    return steps


def read_system_code_files(
    files: List[dict], file_extension: str, max_chars_per_file: int = 3000
) -> str:
    """Formata arquivos de sistema para contexto no prompt."""
    _EXT_LANG = {".ts": "typescript", ".js": "javascript", ".java": "java", ".rb": "ruby"}
    lang  = _EXT_LANG.get(file_extension, "")
    parts = []
    for f in files:
        content   = (f.get("content") or "")[:max_chars_per_file]
        truncated = len(f.get("content", "")) > max_chars_per_file
        note      = " [truncado]" if truncated else ""
        parts.append(f"### {f.get('name','')}{note}\n```{lang}\n{content}\n```")
    return "\n\n".join(parts) or "_Nenhum arquivo de sistema_"
