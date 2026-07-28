"""Project lint profile discovery.

The profile is intentionally lightweight: it extracts stable, prompt-safe facts
from project config files without executing project code.
"""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass(frozen=True)
class LintProfile:
    language: str
    tools: List[str] = field(default_factory=list)
    commands: List[str] = field(default_factory=list)
    rules: Dict[str, Any] = field(default_factory=dict)
    sources: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def has_lint(self) -> bool:
        return bool(self.tools or self.commands or self.rules)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "language": self.language,
            "tools": list(self.tools),
            "commands": list(self.commands),
            "rules": dict(self.rules),
            "sources": list(self.sources),
            "warnings": list(self.warnings),
            "has_lint": self.has_lint,
        }

    def to_prompt_block(self, max_chars: int = 1400) -> str:
        if not self.has_lint:
            return ""

        lines = ["Project lint profile:"]
        if self.tools:
            lines.append(f"- Tools detected: {', '.join(self.tools)}")
        if self.commands:
            lines.append(f"- Relevant command(s): {', '.join(self.commands[:3])}")
        if self.sources:
            lines.append(f"- Config source(s): {', '.join(self.sources[:5])}")

        if self.language == "ruby" and "rubocop" in self.tools:
            max_len = self.rules.get("Layout/LineLength.Max", 80)
            lines.append(
                f"- HARD LIMIT — RuboCop `Layout/LineLength`: EVERY Ruby line must be "
                f"<= {max_len} columns (count carefully; this blocks the run). If a call or "
                f"its arguments exceed it, break them across lines; for a long JavaScript "
                f"string in `execute_script`, move the JS into a heredoc with one statement "
                f"per line: use `<<~'JS'` when there is no Ruby interpolation, or `<<~JS` "
                f"when the script contains `#{{...}}`."
            )
            if self.rules.get("Style/FrozenStringLiteralComment.Enabled") is True:
                lines.append("- Keep `# frozen_string_literal: true` as the first line.")
            if self.rules.get("Layout/EmptyLineAfterMagicComment.Enabled") is not False:
                lines.append("- Leave one blank line after the Ruby magic comment.")
            if self.rules.get("Metrics/MethodLength.Max"):
                lines.append(f"- Keep methods <= {self.rules['Metrics/MethodLength.Max']} lines when adding helpers.")
            block_length_max = self.rules.get("Metrics/BlockLength.Max", 25)
            lines.append(
                f"- Keep each Cucumber step block <= {block_length_max} lines "
                f"(`Metrics/BlockLength`); "
                "extract long setup/JS fallbacks into helper methods placed after the magic comment."
            )
            if self.rules.get("Metrics/AbcSize.Max"):
                lines.append(f"- Keep helper complexity low (`Metrics/AbcSize` max {self.rules['Metrics/AbcSize.Max']}).")
            if not self.rules.get("Metrics/MethodLength.Max") and not self.rules.get("Metrics/AbcSize.Max"):
                lines.append("- Keep methods short and simple (RuboCop Metrics defaults are strict); delegate to helpers/World.")
            lines.append("- JavaScript for Capybara/Selenium is allowed only inside Ruby strings/heredocs passed to `execute_script`; never emit JS declarations as top-level Ruby code.")
            lines.append("- Do not write empty `rescue` blocks or broad `rescue StandardError` fallbacks; handle a specific exception with a real fallback action or re-raise.")
            lines.append("- Do not assign local variables that are never read (`Lint/UselessAssignment`); either use the variable or remove the assignment.")
        elif self.language in {"javascript", "typescript", "nodejs"}:
            if "prettier" in self.tools:
                lines.append("- Keep generated JS/TS compatible with the project's Prettier formatting.")
            if "eslint" in self.tools:
                lines.append("- Keep generated JS/TS ESLint-clean; avoid unused imports/variables.")
            if self.rules.get("printWidth"):
                lines.append(f"- Preferred print width: {self.rules['printWidth']} columns.")
        elif self.language == "java":
            if "spotless" in self.tools:
                lines.append("- Keep Java formatting Spotless-clean.")
            if "checkstyle" in self.tools:
                lines.append("- Keep Java code Checkstyle-clean: short methods, no unused imports, target package/class unchanged.")

        for warning in self.warnings[:3]:
            lines.append(f"- {warning}")

        block = "\n".join(lines)
        return block[:max_chars]


def _normalize_language(language: str) -> str:
    lang = (language or "").lower()
    if lang == "nodejs":
        return "javascript"
    return lang


def _target_relative(repo_path: Path, target_file: Optional[str]) -> Optional[str]:
    if not target_file:
        return None
    try:
        return str(Path(target_file).resolve().relative_to(repo_path.resolve()))
    except Exception:
        return str(Path(target_file))


def _add_unique(items: List[str], value: str) -> None:
    if value and value not in items:
        items.append(value)


def _read_yaml(path: Path) -> Dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _merge_rubocop_rules(config: Dict[str, Any], rules: Dict[str, Any]) -> None:
    interesting_cops = {
        "Layout/LineLength": ("Max", "Enabled"),
        "Layout/EmptyLineAfterMagicComment": ("Enabled",),
        "Style/FrozenStringLiteralComment": ("Enabled",),
        "Metrics/MethodLength": ("Max", "Enabled"),
        "Metrics/BlockLength": ("Max", "Enabled"),
        "Metrics/AbcSize": ("Max", "Enabled"),
        "Metrics/CyclomaticComplexity": ("Max", "Enabled"),
        "Metrics/PerceivedComplexity": ("Max", "Enabled"),
        "Naming/MethodParameterName": ("MinNameLength", "Enabled"),
    }
    all_cops = config.get("AllCops")
    if isinstance(all_cops, dict):
        for key in ("TargetRubyVersion", "NewCops"):
            if key in all_cops:
                rules[f"AllCops.{key}"] = all_cops[key]

    for cop, fields in interesting_cops.items():
        value = config.get(cop)
        if not isinstance(value, dict):
            continue
        for field_name in fields:
            if field_name in value:
                rules[f"{cop}.{field_name}"] = value[field_name]


def _detect_ruby_magic_comment(repo_path: Path, rules: Dict[str, Any], sources: List[str]) -> None:
    if rules.get("Style/FrozenStringLiteralComment.Enabled") is True:
        return
    checked = 0
    for pattern in ("features/**/*.rb", "spec/**/*.rb", "test/**/*.rb"):
        for ruby_file in repo_path.glob(pattern):
            if checked >= 30:
                return
            checked += 1
            try:
                first_lines = "\n".join(ruby_file.read_text(encoding="utf-8", errors="replace").splitlines()[:3])
            except Exception:
                continue
            if "# frozen_string_literal:" in first_lines:
                rules["Style/FrozenStringLiteralComment.Enabled"] = True
                _add_unique(sources, f"{ruby_file.relative_to(repo_path)}:magic_comment")
                return


def _infer_ruby_lint_profile(repo_path: Path, target_file: Optional[str]) -> LintProfile:
    tools: List[str] = []
    commands: List[str] = []
    rules: Dict[str, Any] = {}
    sources: List[str] = []
    warnings: List[str] = []
    target_relative = _target_relative(repo_path, target_file)

    gemfile = repo_path / "Gemfile"
    if gemfile.exists():
        content = gemfile.read_text(encoding="utf-8", errors="replace").lower()
        if "rubocop" in content:
            _add_unique(tools, "rubocop")
            _add_unique(sources, "Gemfile")

    for config_name in (".rubocop.yml", ".rubocop_todo.yml"):
        config_path = repo_path / config_name
        if not config_path.exists():
            continue
        _add_unique(tools, "rubocop")
        _add_unique(sources, config_name)
        _merge_rubocop_rules(_read_yaml(config_path), rules)

    binstub = repo_path / "bin" / "rubocop"
    if binstub.exists():
        command = "bin/rubocop"
        if target_relative:
            command += f" {shlex.quote(target_relative)}"
        _add_unique(commands, command)
        _add_unique(sources, "bin/rubocop")
    elif "rubocop" in tools:
        command = "bundle exec rubocop"
        if target_relative:
            command += f" {shlex.quote(target_relative)}"
        _add_unique(commands, command)

    # Sempre entregar um número CONCRETO ao agente — com ou SEM `.rubocop.yml`. Sem
    # limite na config, assume o default CONSERVADOR (80): gerar linhas <= 80 é seguro
    # sob qualquer limite real (80 <= 120) e ecossistemas Ruby antigos (ruby 2.x) usam
    # 80 por default. Não roda rubocop — o repo é containerizado à parte.
    if "rubocop" in tools and "Layout/LineLength.Max" not in rules:
        rules["Layout/LineLength.Max"] = 80
        warnings.append("Layout/LineLength ausente na config; assumido default conservador de 80 colunas.")
    if "rubocop" in tools and "Metrics/BlockLength.Max" not in rules:
        rules["Metrics/BlockLength.Max"] = 25

    _detect_ruby_magic_comment(repo_path, rules, sources)
    return LintProfile("ruby", tools, commands, rules, sources, warnings)


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return {}


def _infer_node_lint_profile(repo_path: Path, language: str) -> LintProfile:
    tools: List[str] = []
    commands: List[str] = []
    rules: Dict[str, Any] = {}
    sources: List[str] = []

    package_json = repo_path / "package.json"
    if package_json.exists():
        data = _read_json(package_json)
        scripts = data.get("scripts") or {}
        lint_script = scripts.get("lint") or scripts.get("lint:steps") or scripts.get("lint:cucumber")
        if lint_script:
            commands.append(str(lint_script))
            sources.append("package.json")
        dep_names: List[str] = []
        for section in ("dependencies", "devDependencies"):
            dep_names.extend((data.get(section) or {}).keys())
        deps = " ".join(dep_names)
        if "eslint" in deps or "eslint" in str(lint_script or ""):
            tools.append("eslint")
        if "prettier" in deps or "prettier" in str(lint_script or ""):
            tools.append("prettier")

    for name in (".prettierrc", ".prettierrc.json"):
        config_path = repo_path / name
        if config_path.exists():
            data = _read_json(config_path)
            if "printWidth" in data:
                rules["printWidth"] = data["printWidth"]
            _add_unique(tools, "prettier")
            _add_unique(sources, name)

    for name in (".eslintrc", ".eslintrc.json", "eslint.config.js", "eslint.config.mjs"):
        if (repo_path / name).exists():
            _add_unique(tools, "eslint")
            _add_unique(sources, name)

    return LintProfile(language, tools, commands, rules, sources, [])


def _infer_java_lint_profile(repo_path: Path) -> LintProfile:
    tools: List[str] = []
    commands: List[str] = []
    sources: List[str] = []

    for build_name in ("pom.xml", "build.gradle", "build.gradle.kts"):
        build_file = repo_path / build_name
        if not build_file.exists():
            continue
        content = build_file.read_text(encoding="utf-8", errors="replace").lower()
        if "spotless" in content:
            _add_unique(tools, "spotless")
            _add_unique(sources, build_name)
        if "checkstyle" in content:
            _add_unique(tools, "checkstyle")
            _add_unique(sources, build_name)

    if (repo_path / "mvnw").exists():
        if "spotless" in tools:
            commands.append("./mvnw -q -DskipTests spotless:check")
        if "checkstyle" in tools:
            commands.append("./mvnw -q -DskipTests checkstyle:check")
    elif (repo_path / "gradlew").exists():
        if "spotless" in tools:
            commands.append("./gradlew spotlessCheck")
        if "checkstyle" in tools:
            commands.append("./gradlew checkstyleMain")

    return LintProfile("java", tools, commands, {}, sources, [])


def infer_lint_profile(
    snapshot_path: Optional[str],
    language: str,
    *,
    target_file: Optional[str] = None,
) -> LintProfile:
    normalized = _normalize_language(language)
    if not snapshot_path:
        return LintProfile(normalized)

    repo_path = Path(snapshot_path)
    if not repo_path.exists():
        return LintProfile(normalized)

    if normalized == "ruby":
        return _infer_ruby_lint_profile(repo_path, target_file)
    if normalized in {"javascript", "typescript"}:
        return _infer_node_lint_profile(repo_path, normalized)
    if normalized == "java":
        return _infer_java_lint_profile(repo_path)
    return LintProfile(normalized)
