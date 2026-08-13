"""
CodebaseContextBuilder — Extrai padrões de código existente no repositório.

Este componente analisa o repositório para encontrar:
- Outros step definitions existentes
- Padrões de uso de HTTP (como fazer requests)
- Helpers e utilities disponíveis
- Configurações de ambiente (base_url, etc)

Isso fornece contexto rico para o LLM gerar código mais alinhado com o projeto.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from src.utils.logger import log


class CodebaseContextBuilder:
    """Extrai contexto de código existente para ajudar na geração."""
    
    def build_context(
        self, 
        repo_path: Path, 
        language: str, 
        target_file: Path,  # CRÍTICO: arquivo que estamos gerando - DEVE SER EXCLUÍDO
        scenario_name: str = "",
        feature_content: str = "",
        max_files: int = 5,
    ) -> str:
        """
        Constrói contexto de código existente.
        
        ATENÇÃO: NÃO DEVE incluir o arquivo target (ground truth) no contexto!
        
        Args:
            repo_path: Caminho do repositório
            language: Linguagem detectada
            target_file: Arquivo que estamos gerando - SERÁ EXCLUÍDO do contexto
            max_files: Número máximo de arquivos exemplo para incluir
            
        Returns:
            String formatada para inclusão em prompt
        """
        log.info(f"  📚 Extraindo contexto do codebase...")
        log.warning(f"  ⚠️  EXCLUINDO do contexto: {target_file.name} (ground truth)")
        
        context_parts = []

        # 1. Buscar step definitions existentes (SEM O TARGET FILE!)
        step_inspection = self.inspect_step_definitions(
            repo_path,
            language,
            target_file,
            scenario_name=scenario_name,
            feature_content=feature_content,
            max_files=max_files,
        )
        if step_inspection["style_hints"]:
            context_parts.append("PROJECT STEP PATTERNS:")
            context_parts.extend(f"- {hint}" for hint in step_inspection["style_hints"])
            context_parts.append("")

        if step_inspection.get("support_hints"):
            context_parts.append("PROJECT SUPPORT PATTERNS:")
            context_parts.extend(f"- {hint}" for hint in step_inspection["support_hints"])
            context_parts.append("")

        existing_steps = self._format_step_examples(step_inspection["examples"])
        if existing_steps:
            context_parts.append("EXISTING STEP DEFINITIONS IN PROJECT:")
            context_parts.append(existing_steps)
            context_parts.append("")

        support_examples = self._format_step_examples(step_inspection.get("support_examples", []))
        if support_examples:
            context_parts.append("SUPPORT / HOOK FILES IN PROJECT:")
            context_parts.append(support_examples)
            context_parts.append("")

        scenario_terms = step_inspection["scenario_terms"]
        related_examples = self._find_related_examples(
            repo_path,
            language,
            target_file,
            scenario_terms=scenario_terms,
            max_examples=max(1, min(3, max_files)),
        )
        if related_examples:
            context_parts.append("RELATED PROJECT EXAMPLES:")
            context_parts.append(related_examples)
            context_parts.append("")
        
        # 2. Buscar helpers/utilities
        helpers = self._find_helpers(repo_path, language)
        if helpers:
            context_parts.append("AVAILABLE HELPERS:")
            context_parts.append(helpers)
            context_parts.append("")
        
        # 3. Buscar configurações de ambiente
        env_config = self._find_env_config(repo_path, language)
        if env_config:
            context_parts.append("ENVIRONMENT CONFIGURATION:")
            context_parts.append(env_config)
            context_parts.append("")
        
        if context_parts:
            result = "\n".join(context_parts)
            log.info(f"  ✅ Contexto extraído: {len(result)} caracteres")
            return result
        else:
            log.info(f"  ℹ️  Nenhum contexto adicional encontrado")
            return ""

    def inspect_step_definitions(
        self,
        repo_path: Path,
        language: str,
        target_file: Path,
        scenario_name: str = "",
        feature_content: str = "",
        max_files: int = 5,
    ) -> dict:
        """Retorna visão estruturada das step definitions existentes no projeto."""
        scenario_terms = self._extract_terms(scenario_name, feature_content)
        examples = self._collect_step_examples(
            repo_path,
            language,
            target_file,
            max_files=max_files,
            scenario_terms=scenario_terms,
        )

        signature_counts: dict[str, int] = {}
        for example in examples:
            for line in example["signature_lines"]:
                signature_counts[line] = signature_counts.get(line, 0) + 1

        common_signature_lines = [
            line
            for line, count in sorted(signature_counts.items(), key=lambda item: (-item[1], len(item[0])))
            if count >= 2
        ][:4]

        support_examples = self._collect_support_examples(
            repo_path,
            language,
            target_file,
            max_files=max(1, min(3, max_files)),
            scenario_terms=scenario_terms,
        )

        return {
            "scenario_terms": list(scenario_terms),
            "example_count": len(examples),
            "style_hints": self._summarize_step_style_hints(examples, language),
            "common_signature_lines": common_signature_lines,
            "examples": examples,
            "recommended_reads": self._build_recommended_reads(
                examples,
                support_examples,
                max_reads=max(2, min(4, max_files)),
            ),
            "support_example_count": len(support_examples),
            "support_hints": self._summarize_support_hints(support_examples, language),
            "support_examples": support_examples,
        }
    
    # Máximo de arquivos que abrimos/lemos para classificar como step definitions.
    _STEP_SCAN_CAP = 150

    @staticmethod
    def _language_source_suffixes(language: str) -> set:
        if language == "java":
            return {".java"}
        if language == "ruby":
            return {".rb"}
        return {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"}

    @staticmethod
    def _looks_like_step_definitions(content: str, language: str) -> bool:
        """Detecta um arquivo de step definitions por CONTEÚDO (não por path/nome).

        Sinal robusto e cross-language — evita depender de `**/step_definitions/**` ou
        `*_steps.rb`, que perdem step defs em layouts fora do padrão:
        - JS/TS : import/require de '@cucumber/cucumber' OU chamadas Given/When/Then(
        - Java  : import io.cucumber... (ou cucumber.api.java) OU anotações @Given/@When/@Then
        - Ruby  : NÃO importa cucumber — identifica-se pelo DSL Given/When/Then no início da linha
        """
        if not content:
            return False
        if language == "ruby":
            return bool(re.search(r"^\s*(?:Given|When|Then|And|But)\s*[\(/\"']", content, re.MULTILINE))
        if language in ("typescript", "javascript", "nodejs"):
            if "@cucumber/cucumber" in content:
                return True
            return bool(re.search(r"^\s*(?:Given|When|Then|And|But)\s*\(", content, re.MULTILINE))
        if language == "java":
            if re.search(r"import\s+io\.cucumber", content) or "cucumber.api.java" in content:
                return True
            return bool(re.search(r"@\s*(?:Given|When|Then|And|But)\s*\(", content))
        return bool(re.search(r"(?:^|\s)(?:Given|When|Then)\s*\(", content, re.MULTILINE))

    @staticmethod
    def _step_path_priority(path: Path) -> int:
        """Prioriza caminhos prováveis, para não perder step defs padrão se bater o cap."""
        p = str(path).lower().replace("\\", "/")
        score = 0
        if "/step_definitions/" in p or "/steps/" in p:
            score += 3
        if "/features/" in p:
            score += 2
        if path.stem.lower().endswith("_steps") or path.stem.lower().endswith(".steps"):
            score += 1
        if "/support/" in p:
            score -= 1
        return score

    def _collect_step_examples(
        self,
        repo_path: Path,
        language: str,
        target_file: Path,
        max_files: int,
        scenario_terms: Sequence[str],
    ) -> List[dict]:
        """
        Descobre step definitions IRMÃS por CONTEÚDO (import cucumber / DSL de step),
        não por path/nome — cobre layouts fora do padrão em qualquer linguagem.

        CRÍTICO: NUNCA inclui o target_file (ground truth).
        """
        target_resolved = target_file.resolve()
        suffixes = self._language_source_suffixes(language)

        candidates: List[Path] = []
        seen = set()
        for path in repo_path.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in suffixes:
                continue
            if self._should_skip(path):
                continue
            resolved = path.resolve()
            if resolved == target_resolved or resolved in seen:
                continue
            seen.add(resolved)
            candidates.append(path)

        # Abre os caminhos prováveis primeiro (não perder os padrão se cortar no cap).
        candidates.sort(key=self._step_path_priority, reverse=True)

        step_files: List[Tuple[int, Path, str]] = []
        opened = 0
        for path in candidates:
            if opened >= self._STEP_SCAN_CAP:
                break
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            opened += 1
            if not self._looks_like_step_definitions(content[:8000], language):
                continue
            score = self._score_candidate(
                path,
                content,
                target_file,
                scenario_terms,
                language=language,
                prefer_same_dir=True,
            )
            step_files.append((score, path, content))

        if not step_files:
            return []

        step_files.sort(
            key=lambda item: (
                self._step_example_bucket(item[1]),
                -item[0],
                len(str(item[1])),
            )
        )
        examples: List[dict] = []
        seen_examples: set[tuple[str, tuple[str, ...]]] = set()
        for _score, step_file, content in step_files:
            snippet = self._extract_relevant_snippet(content, scenario_terms)
            if not self._is_useful_example_snippet(snippet):
                continue
            step_patterns = self._extract_step_patterns(
                content,
                language,
                scenario_terms,
            )
            dedupe_key = (
                step_file.name,
                tuple(pattern.get("pattern", "") for pattern in step_patterns[:8]),
            )
            if dedupe_key in seen_examples:
                continue
            seen_examples.add(dedupe_key)
            rel_path = str(step_file.relative_to(repo_path))
            examples.append(
                {
                    "path": rel_path,
                    "score": _score,
                    "signals": self._detect_step_style_signals(content, language),
                    "signature_lines": self._extract_signature_lines(content, language),
                    "step_patterns": step_patterns,
                    "read_file_hint": {
                        "tool": "repo_navigation_tool",
                        "action": "read_file",
                        "path": rel_path,
                    },
                    "snippet": snippet,
                }
            )
            if len(examples) >= max_files:
                break
        return examples

    def _collect_support_examples(
        self,
        repo_path: Path,
        language: str,
        target_file: Path,
        max_files: int,
        scenario_terms: Sequence[str],
    ) -> List[dict]:
        """Busca arquivos de suporte/hook/helper que ajudam a inferir APIs e convencoes locais."""
        support_files: List[Tuple[int, Path, str]] = []
        seen = {target_file.resolve()}

        for pattern_str in self._support_example_patterns(language):
            try:
                for file_path in repo_path.glob(pattern_str):
                    if not file_path.is_file() or self._should_skip(file_path):
                        continue
                    resolved = file_path.resolve()
                    if resolved in seen:
                        continue
                    seen.add(resolved)
                    try:
                        content = file_path.read_text(encoding="utf-8", errors="replace")
                    except Exception:
                        continue
                    score = self._score_candidate(
                        file_path,
                        content,
                        target_file,
                        scenario_terms,
                        language=language,
                        prefer_same_dir=True,
                    )
                    score += self._support_file_bonus(file_path, language)
                    support_files.append((score, file_path, content))
            except Exception:
                pass

        support_files.sort(key=lambda item: (-item[0], len(str(item[1]))))
        examples: List[dict] = []
        for _score, file_path, content in support_files[:max_files]:
            snippet = self._extract_support_snippet(content, language, scenario_terms)
            if not self._is_useful_support_snippet(snippet, file_path, language):
                continue
            rel_path = str(file_path.relative_to(repo_path))
            examples.append(
                {
                    "path": rel_path,
                    "score": _score,
                    "signals": self._detect_support_signals(content, language),
                    "signature_lines": self._extract_support_signature_lines(content, language),
                    "read_file_hint": {
                        "tool": "repo_navigation_tool",
                        "action": "read_file",
                        "path": rel_path,
                    },
                    "snippet": snippet,
                }
            )
        return examples

    def _format_step_examples(self, examples: Sequence[dict]) -> str:
        formatted: List[str] = []
        for example in examples:
            formatted.append(f"# Example from {example['path']}:")
            signature_lines = example.get("signature_lines", []) or []
            if signature_lines:
                formatted.append(f"# Signature: {' | '.join(signature_lines[:3])}")
            formatted.append(example.get("snippet", ""))
            formatted.append("")
        return "\n".join(formatted)

    def _find_related_examples(
        self,
        repo_path: Path,
        language: str,
        target_file: Path,
        *,
        scenario_terms: Sequence[str],
        max_examples: int,
    ) -> str:
        candidate_patterns = self._related_example_patterns(language)
        ranked: List[Tuple[int, Path]] = []
        seen = {target_file.resolve()}

        for pattern in candidate_patterns:
            for file_path in repo_path.glob(pattern):
                if not file_path.is_file() or self._should_skip(file_path):
                    continue
                resolved = file_path.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                try:
                    content = file_path.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue
                score = self._score_candidate(
                    file_path,
                    content,
                    target_file,
                    scenario_terms,
                    language=language,
                )
                if score <= 0:
                    continue
                ranked.append((score, file_path))

        ranked.sort(key=lambda item: (-item[0], len(str(item[1]))))
        examples: List[str] = []
        for _score, file_path in ranked[:max_examples]:
            try:
                content = file_path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            snippet = self._extract_relevant_snippet(content, scenario_terms)
            if not self._is_useful_example_snippet(snippet):
                continue
            examples.append(f"# Related example from {file_path.relative_to(repo_path)}:")
            examples.append(snippet)
            examples.append("")
        return "\n".join(examples)

    @staticmethod
    def _should_skip(path: Path) -> bool:
        skipped_parts = {
            "node_modules",
            ".git",
            ".tmp",
            "coverage",
            "dist",
            "build",
            "vendor",
            "__pycache__",
        }
        return any(part in skipped_parts for part in path.parts)

    def _related_example_patterns(self, language: str) -> Iterable[str]:
        if language == "java":
            return [
                "**/*Factory.java",
                "**/*Arranger.java",
                "**/*Helper.java",
                "**/src/test/java/**/*.java",
            ]
        if language == "ruby":
            return [
                "**/*_factory.rb",
                "**/*_helper.rb",
                "**/features/support/*.rb",
                "**/spec/**/*.rb",
                "**/test/**/*.rb",
            ]
        return [
            "**/*Factory.ts",
            "**/*Factory.js",
            "**/*Arranger.ts",
            "**/*Arranger.js",
            "**/*Helper*.ts",
            "**/*Helper*.js",
            "**/*World.ts",
            "**/*World.js",
            "**/*Hooks.ts",
            "**/*Hooks.js",
            "**/tests/**/*.ts",
            "**/tests/**/*.js",
            "**/test/**/*.ts",
            "**/test/**/*.js",
        ]

    def _support_example_patterns(self, language: str) -> Iterable[str]:
        if language == "java":
            return [
                "**/src/test/java/**/*Hooks.java",
                "**/src/test/java/**/*Config.java",
                "**/src/test/java/**/*Helper.java",
                "**/src/test/java/**/*World*.java",
            ]
        if language == "ruby":
            return [
                "**/features/support/*.rb",
                "**/*_helper.rb",
                "**/*_helpers.rb",
            ]
        return [
            "**/features/support/*.ts",
            "**/features/support/*.js",
            "**/*World.ts",
            "**/*World.js",
            "**/*Hooks.ts",
            "**/*Hooks.js",
            "**/*Helper*.ts",
            "**/*Helper*.js",
        ]

    @staticmethod
    def _extract_terms(scenario_name: str, feature_content: str) -> List[str]:
        raw_terms = re.findall(r"[A-Za-z][A-Za-z0-9_/-]{2,}", f"{scenario_name}\n{feature_content}")
        stopwords = {
            "given",
            "when",
            "then",
            "and",
            "but",
            "feature",
            "scenario",
            "background",
            "should",
            "the",
            "are",
            "was",
            "were",
            "has",
            "had",
            "can",
            "could",
            "would",
            "with",
            "from",
            "into",
            "that",
            "this",
            "will",
            "have",
        }
        seen = set()
        terms: List[str] = []
        for term in raw_terms:
            lowered = term.lower()
            if lowered in stopwords or lowered in seen:
                continue
            seen.add(lowered)
            terms.append(term)
            if len(terms) >= 16:
                break
        return terms

    @staticmethod
    def _feature_root(path: Path) -> Optional[Path]:
        for parent in path.parents:
            if parent.name == "features":
                return parent.parent
        return None

    @staticmethod
    def _is_under(path: Path, root: Path) -> bool:
        try:
            path.resolve().relative_to(root.resolve())
            return True
        except Exception:
            return False

    @staticmethod
    def _step_example_bucket(file_path: Path) -> int:
        return 1 if "_snapshot_steps" in file_path.name else 0

    def _score_candidate(
        self,
        file_path: Path,
        content: str,
        target_file: Path,
        scenario_terms: Sequence[str],
        *,
        language: str,
        prefer_same_dir: bool = False,
    ) -> int:
        score = 0
        target_feature_root = self._feature_root(target_file)
        if prefer_same_dir and file_path.parent == target_file.parent:
            score += 12
        elif target_file.parent in file_path.parents:
            score += 2
        if target_feature_root is not None:
            if self._is_under(file_path, target_feature_root):
                score += 12
            elif "_snapshot_steps" in file_path.name:
                score -= 80

        lowered_path = self._rankable_path_text(file_path).lower()
        category_path = str(file_path).lower().replace("\\", "/")
        lowered_content = content.lower()
        for term in scenario_terms:
            lowered_term = term.lower()
            if lowered_term in lowered_path:
                score += 2
            if lowered_content and lowered_term in lowered_content:
                score += 1

        name = file_path.name.lower()
        if any(marker in name for marker in ("factory", "arranger", "world", "hook", "helper", "mother")):
            score += 2
        if any(marker in category_path for marker in ("/tests/", "/test/", "/spec/")):
            score += 1
        if any(marker in category_path for marker in ("/bdd-test/", "/src/test/", "/features/")):
            score += 2
        if "/proto/" in category_path:
            score -= 3
        score += self._score_step_pattern_matches(
            content,
            language=language,
            scenario_terms=scenario_terms,
        )
        return score

    def _build_recommended_reads(
        self,
        examples: Sequence[dict],
        support_examples: Sequence[dict],
        *,
        max_reads: int,
    ) -> List[dict]:
        reads: List[dict] = []
        seen: set[str] = set()

        def add(example: dict, purpose: str) -> None:
            path = str(example.get("path") or "")
            if not path or path in seen or len(reads) >= max_reads:
                return
            seen.add(path)
            step_patterns = example.get("step_patterns") or []
            matched = [
                pattern.get("pattern")
                for pattern in step_patterns
                if pattern.get("matched_terms")
            ][:3]
            reads.append(
                {
                    "tool": "repo_navigation_tool",
                    "action": "read_file",
                    "path": path,
                    "purpose": purpose,
                    "reason": (
                        "contains scenario-related existing step patterns"
                        if matched
                        else "high-ranked project style/reference file"
                    ),
                    "matched_step_patterns": matched,
                }
            )

        for example in sorted(
            examples,
            key=lambda item: (
                -len([p for p in item.get("step_patterns", []) if p.get("matched_terms")]),
                -int(item.get("score") or 0),
                str(item.get("path") or ""),
            ),
        ):
            add(example, "inspect complete existing step definitions before writing code")

        for example in sorted(
            support_examples,
            key=lambda item: (-int(item.get("score") or 0), str(item.get("path") or "")),
        ):
            add(example, "inspect support/World/hooks used by existing steps")

        return reads

    @staticmethod
    def _rankable_path_text(file_path: Path) -> str:
        """Use local file identity for ranking, not the full snapshot path.

        Snapshot directories often contain the scenario name. Scoring the full path
        would make every sibling file look relevant to that scenario.
        """
        parent_name = file_path.parent.name
        path_bits = [file_path.name]
        if parent_name.lower() not in {"step_definitions", "steps", "support", "features"}:
            path_bits.append(parent_name)
        return " ".join(path_bits)

    def _score_step_pattern_matches(
        self,
        content: str,
        *,
        language: str,
        scenario_terms: Sequence[str],
    ) -> int:
        score = 0
        for item in self._extract_step_patterns(
            content,
            language,
            scenario_terms,
            max_patterns=20,
        ):
            matched_terms = item.get("matched_terms") or []
            if matched_terms:
                score += 3 + (2 * len(matched_terms))
        return score

    @staticmethod
    def _extract_step_patterns(
        content: str,
        language: str,
        scenario_terms: Sequence[str],
        max_patterns: int = 12,
    ) -> List[dict]:
        patterns: List[dict] = []
        lang = (language or "").lower()
        rx_by_language = {
            "ruby": re.compile(
                r"^\s*(Given|When|Then|And|But)\s*(?:\(\s*)?"
                r"(?P<pattern>/.*?/|%r\{.*?\}|['\"].*?['\"])",
                re.MULTILINE,
            ),
            "java": re.compile(
                r"^\s*@\s*(Given|When|Then|And|But)\s*\(\s*"
                r"(?P<pattern>\".*?\"|'.*?')",
                re.MULTILINE,
            ),
            "node": re.compile(
                r"^\s*(Given|When|Then|And|But)\s*\(\s*"
                r"(?P<pattern>`.*?`|\".*?\"|'.*?'|/.*?/)",
                re.MULTILINE,
            ),
        }
        if lang in ("typescript", "javascript", "nodejs"):
            rx = rx_by_language["node"]
        else:
            rx = rx_by_language.get(lang, rx_by_language["node"])

        lowered_terms = [
            term.lower()
            for term in scenario_terms
            if term and len(term) >= 3
        ]
        for match in rx.finditer(content or ""):
            raw_pattern = (match.group("pattern") or "").strip()
            pattern_text = CodebaseContextBuilder._strip_pattern_delimiters(raw_pattern)
            lowered_pattern = pattern_text.lower()
            matched_terms = [
                term
                for term in scenario_terms
                if term
                and len(term) >= 3
                and term.lower() in lowered_pattern
            ][:8]
            patterns.append(
                {
                    "line": content.count("\n", 0, match.start()) + 1,
                    "keyword": match.group(1),
                    "pattern": pattern_text,
                    "matched_terms": matched_terms,
                }
            )
            if len(patterns) >= max_patterns and not lowered_terms:
                break

        patterns.sort(
            key=lambda item: (
                -len(item.get("matched_terms") or []),
                int(item.get("line") or 0),
            )
        )
        return patterns[:max_patterns]

    @staticmethod
    def _strip_pattern_delimiters(raw_pattern: str) -> str:
        pattern = (raw_pattern or "").strip()
        if len(pattern) >= 2 and pattern[0] == pattern[-1] and pattern[0] in {"'", '"', "`"}:
            return pattern[1:-1]
        if pattern.startswith("/") and pattern.endswith("/"):
            return pattern[1:-1]
        if pattern.startswith("%r{") and pattern.endswith("}"):
            return pattern[3:-1]
        return pattern

    @staticmethod
    def _support_file_bonus(file_path: Path, language: str) -> int:
        lowered_name = file_path.name.lower()
        lowered_path = str(file_path).lower()

        bonus = 0
        if "/features/support/" in lowered_path.replace("\\", "/"):
            bonus += 5
        if any(marker in lowered_name for marker in ("env.rb", "aruba.rb", "world", "hook", "helper", "config")):
            bonus += 4
        if language == "ruby" and lowered_name in {"env.rb", "aruba.rb"}:
            bonus += 4
        return bonus

    @staticmethod
    def _extract_relevant_snippet(content: str, scenario_terms: Sequence[str], max_lines: int = 60) -> str:
        lines = content.splitlines()
        if not lines:
            return ""

        focus_index = 0
        lowered_terms = [term.lower() for term in scenario_terms if term]
        for idx, line in enumerate(lines):
            lowered = line.lower()
            if any(term in lowered for term in lowered_terms):
                focus_index = idx
                break
            if re.search(r"\b(export|class|function|Given|When|Then|describe|it)\b", line):
                focus_index = idx
                break

        start = max(0, focus_index - 3)
        end = min(len(lines), start + max_lines)
        return "\n".join(lines[start:end])

    @staticmethod
    def _extract_support_snippet(content: str, language: str, scenario_terms: Sequence[str], max_lines: int = 24) -> str:
        lines = content.splitlines()
        if not lines:
            return ""

        focus_tokens = list(scenario_terms)
        if language == "ruby":
            focus_tokens.extend(["Aruba.configure", "World(", "Before do", "After do", "require 'aruba", "working_directory"])
        elif language == "java":
            focus_tokens.extend(["@Before", "@After", "@CucumberContextConfiguration", "@SpringBootTest"])
        else:
            focus_tokens.extend(["setWorldConstructor", "Before(", "After(", "@cucumber/cucumber", "World"])

        focus_index = 0
        lowered_tokens = [token.lower() for token in focus_tokens if token]
        for idx, line in enumerate(lines):
            lowered = line.lower()
            if any(token in lowered for token in lowered_tokens):
                focus_index = idx
                break

        start = max(0, focus_index - 2)
        end = min(len(lines), start + max_lines)
        return "\n".join(lines[start:end])

    @staticmethod
    def _is_useful_example_snippet(snippet: str) -> bool:
        nonempty = [line.strip() for line in (snippet or "").splitlines() if line.strip()]
        if len(nonempty) < 3:
            return False
        if len(snippet.strip()) < 40:
            return False
        signal_tokens = (
            "@Given",
            "@When",
            "@Then",
            "Given(",
            "When(",
            "Then(",
            "Given /",
            "When /",
            "Then /",
            "And /",
            "Given '",
            "When '",
            "Then '",
            "class ",
            "def ",
            "function ",
        )
        return any(token in snippet for token in signal_tokens)

    @staticmethod
    def _is_useful_support_snippet(snippet: str, file_path: Path, language: str) -> bool:
        nonempty = [line.strip() for line in (snippet or "").splitlines() if line.strip()]
        if len(nonempty) < 2:
            return False
        if len(snippet.strip()) < 30:
            return False

        file_hint = file_path.name.lower()
        if file_hint in {"env.rb", "aruba.rb"}:
            return True

        signal_tokens = {
            "ruby": ("Aruba.configure", "World(", "Before do", "After do", "require 'aruba", "working_directory", "def "),
            "java": ("@Before", "@After", "@CucumberContextConfiguration", "@SpringBootTest", "class "),
            "nodejs": ("setWorldConstructor", "Before(", "After(", "@cucumber/cucumber", "function ", "class "),
        }
        tokens = signal_tokens.get(language if language != "javascript" else "nodejs", signal_tokens["nodejs"])
        return any(token in snippet for token in tokens)

    def _detect_step_style_signals(self, content: str, language: str) -> List[str]:
        signals = set()
        lowered = content.lower()

        if language in ("typescript", "javascript", "nodejs"):
            if re.search(r"\basync function\b|\bawait\b", content):
                signals.add("async_steps")
            if "this." in content:
                signals.add("shared_world_state")
            if re.search(r"^\s*import\s+", content, re.MULTILINE):
                signals.add("esm_imports")
            if "require(" in content:
                signals.add("commonjs_requires")
        elif language == "ruby":
            if re.search(r"^\s*(Given|When|Then|And|But)\s*\(?\s*/", content, re.MULTILINE):
                signals.add("regex_steps")
            if re.search(r"^\s*(Given|When|Then|And|But)\s*[\(\"']", content, re.MULTILINE):
                signals.add("cucumber_expressions")
            if re.search(r"@[A-Za-z_][A-Za-z0-9_]*", content):
                signals.add("instance_state")
            if "# frozen_string_literal:" in "\n".join(content.splitlines()[:3]):
                signals.add("frozen_string_literal")
            if "require_relative " in content:
                signals.add("local_helper_imports")
        elif language == "java":
            if re.search(r"@\s*(Given|When|Then|And|But)\s*\(", content):
                signals.add("annotation_steps")
            if re.search(r"\b(private|protected)\s+[A-Za-z0-9_<>, ?\[\]]+\s+[a-zA-Z_][A-Za-z0-9_]*\s*;", content):
                signals.add("class_state")
        if re.search(r"\b(get|post|put|patch|delete)\b", lowered) or re.search(r"['\"]/+[A-Za-z0-9_./{}-]+['\"]", content):
            signals.add("http_calls")
        if re.search(r"helper|factory|arranger|world|hook", lowered):
            signals.add("helper_usage")
        return sorted(signals)

    def _extract_signature_lines(self, content: str, language: str, max_lines: int = 4) -> List[str]:
        signature_lines: List[str] = []
        for raw_line in content.splitlines()[:16]:
            line = raw_line.strip()
            if not line:
                continue
            if language in ("typescript", "javascript", "nodejs"):
                if line.startswith("import ") or "require(" in line:
                    signature_lines.append(line)
            elif language == "ruby":
                if line.startswith("# frozen_string_literal:") or line.startswith("require ") or line.startswith("require_relative "):
                    signature_lines.append(line)
            elif language == "java":
                if line.startswith("package ") or line.startswith("import "):
                    signature_lines.append(line)
            if len(signature_lines) >= max_lines:
                break
        return signature_lines

    def _extract_support_signature_lines(self, content: str, language: str, max_lines: int = 4) -> List[str]:
        signature_lines: List[str] = []
        for raw_line in content.splitlines()[:20]:
            line = raw_line.strip()
            if not line:
                continue
            if language == "ruby":
                if (
                    line.startswith("# frozen_string_literal:")
                    or line.startswith("require ")
                    or line.startswith("require_relative ")
                    or line.startswith("Aruba.configure")
                    or line.startswith("World(")
                    or line.startswith("Before do")
                    or line.startswith("After do")
                ):
                    signature_lines.append(line)
            elif language == "java":
                if (
                    line.startswith("package ")
                    or line.startswith("import ")
                    or line.startswith("@Before")
                    or line.startswith("@After")
                    or line.startswith("@CucumberContextConfiguration")
                    or line.startswith("@SpringBootTest")
                ):
                    signature_lines.append(line)
            else:
                if (
                    line.startswith("import ")
                    or "require(" in line
                    or "setWorldConstructor" in line
                    or line.startswith("Before(")
                    or line.startswith("After(")
                ):
                    signature_lines.append(line)
            if len(signature_lines) >= max_lines:
                break
        return signature_lines

    def _summarize_step_style_hints(self, examples: Sequence[dict], language: str) -> List[str]:
        signal_counts: dict[str, int] = {}
        for example in examples:
            for signal in example.get("signals", []):
                signal_counts[signal] = signal_counts.get(signal, 0) + 1

        hints: List[str] = []
        if signal_counts.get("regex_steps"):
            hints.append("Project examples often use regex-based step patterns.")
        if signal_counts.get("cucumber_expressions"):
            hints.append("Project examples already use Cucumber expressions and parameterized captures.")
        if signal_counts.get("shared_world_state"):
            hints.append("Existing Node.js steps share scenario state through `this`.")
        if signal_counts.get("instance_state"):
            hints.append("Existing Ruby steps share state through instance variables like `@response`.")
        if signal_counts.get("class_state"):
            hints.append("Existing Java steps keep shared state in class fields between step methods.")
        if signal_counts.get("helper_usage") or signal_counts.get("local_helper_imports"):
            hints.append("Existing steps reuse local helpers/support files instead of inlining everything.")
        if signal_counts.get("async_steps"):
            hints.append("Existing Node.js steps are asynchronous and await project calls.")
        if signal_counts.get("frozen_string_literal"):
            hints.append("Ruby step files commonly start with `# frozen_string_literal: true`.")
        if signal_counts.get("http_calls"):
            hints.append("Existing steps already encode HTTP route/request patterns worth mirroring.")

        signature_counts: dict[str, int] = {}
        for example in examples:
            for line in example.get("signature_lines", []):
                signature_counts[line] = signature_counts.get(line, 0) + 1
        repeated_signature_lines = [
            line
            for line, count in sorted(signature_counts.items(), key=lambda item: (-item[1], len(item[0])))
            if count >= 2
        ][:2]
        for line in repeated_signature_lines:
            hints.append(f"Repeated file header/import pattern: `{line}`")

        return hints[:6]

    def _detect_support_signals(self, content: str, language: str) -> List[str]:
        signals = set()

        if language == "ruby":
            if "aruba/cucumber" in content or "aruba/api" in content:
                signals.add("aruba_helpers")
            if "Aruba.configure" in content:
                signals.add("aruba_configuration")
            if "working_directory" in content:
                signals.add("working_directory")
            if re.search(r"^\s*World\b", content, re.MULTILINE):
                signals.add("shared_world")
            if re.search(r"^\s*(Before|After)\b", content, re.MULTILINE):
                signals.add("cucumber_hooks")
            if re.search(r"^\s*require(_relative)?\s+", content, re.MULTILINE):
                signals.add("support_requires")
        elif language == "java":
            if re.search(r"@\s*(Before|After)\b", content):
                signals.add("cucumber_hooks")
            if "@CucumberContextConfiguration" in content or "@SpringBootTest" in content:
                signals.add("test_context")
        else:
            if "setWorldConstructor" in content:
                signals.add("shared_world")
            if re.search(r"\b(Before|After|BeforeAll|AfterAll)\s*\(", content):
                signals.add("cucumber_hooks")
            if "@cucumber/cucumber" in content or "require('@cucumber/cucumber')" in content or 'require("@cucumber/cucumber")' in content:
                signals.add("support_requires")

        return sorted(signals)

    def _summarize_support_hints(self, examples: Sequence[dict], language: str) -> List[str]:
        signal_counts: dict[str, int] = {}
        for example in examples:
            for signal in example.get("signals", []):
                signal_counts[signal] = signal_counts.get(signal, 0) + 1

        hints: List[str] = []
        if language == "ruby" and signal_counts.get("aruba_helpers"):
            hints.append("Ruby support files already load Aruba helpers; prefer Aruba APIs for files, commands, and output assertions.")
        if language == "ruby" and (signal_counts.get("aruba_configuration") or signal_counts.get("working_directory")):
            hints.append("Ruby support config defines an Aruba working directory, so generated files should be created relative to that sandbox.")
        if signal_counts.get("shared_world"):
            if language == "ruby":
                hints.append("Project support already exposes shared helper methods/state through World/support modules.")
            elif language == "java":
                hints.append("Java support code already exposes shared test context that step classes can reuse.")
            else:
                hints.append("Node.js support already defines shared World state/helpers for steps.")
        if signal_counts.get("cucumber_hooks"):
            hints.append("Project support already defines Cucumber hooks; avoid duplicating lifecycle/setup logic inside each generated step.")
        if signal_counts.get("support_requires"):
            hints.append("Support files already centralize imports/requires and project setup; reuse those conventions instead of inlining setup.")
        if language == "java" and signal_counts.get("test_context"):
            hints.append("Java support code already bootstraps the test context/DI container for step classes.")
        return hints[:6]
    
    def _find_helpers(self, repo_path: Path, language: str) -> str:
        """Busca helpers/utilities disponíveis."""
        helpers_info = []
        
        # Ruby: env.rb, support/
        if language == "ruby":
            for env_rb in repo_path.glob("**/features/support/env.rb"):
                try:
                    content = env_rb.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue
                rel = env_rb.relative_to(repo_path)
                if "@base_url" in content:
                    helpers_info.append(f"- {rel}: @base_url configured (reuse it; do not hardcode URLs)")
                if "DatabaseCleaner" in content:
                    helpers_info.append(f"- {rel}: DatabaseCleaner available (use it to reset state)")
                if "Capybara" in content:
                    helpers_info.append(
                        f"- {rel}: Capybara configured — use its DSL (visit, find, click, double_click, "
                        "fill_in, has_content?) instead of reimplementing browser interactions"
                    )
                if "selenium" in content.lower():
                    helpers_info.append(
                        f"- {rel}: Selenium WebDriver available — use its API / ActionBuilder "
                        "(e.g. double_click) for gestures rather than a custom helper"
                    )
        
        # Java: support classes
        elif language == "java":
            # Buscar classes em src/test/java
            test_path = repo_path / "src" / "test" / "java"
            if test_path.exists():
                for java_file in test_path.rglob("*Helper.java"):
                    helpers_info.append(f"- {java_file.stem} (helper class available)")
                    if len(helpers_info) >= 5:
                        break
        
        # Node.js: support/world.ts, hooks.ts
        else:
            support_patterns = [
                "**/features/support/world.ts",
                "**/features/support/world.js",
                "**/features/support/hooks.ts",
                "**/features/support/hooks.js",
            ]
            for pattern in support_patterns:
                for file_path in repo_path.glob(pattern):
                    helpers_info.append(f"- {file_path.relative_to(repo_path)} (configured)")
        
        if helpers_info:
            return "\n".join(helpers_info)
        return ""
    
    def _find_env_config(self, repo_path: Path, language: str) -> str:
        """Busca configurações de ambiente."""
        config_info = []
        
        # Procurar .env, config files
        env_file = repo_path / ".env"
        if env_file.exists():
            try:
                content = env_file.read_text()
                # Extrair algumas variáveis relevantes
                for line in content.splitlines()[:10]:
                    if "BASE_URL" in line or "API_URL" in line:
                        config_info.append(f"  {line.strip()}")
            except Exception:
                pass
        
        # Ruby: config/
        if language == "ruby":
            for config_yml in repo_path.glob("**/config/cucumber.yml"):
                config_info.append(f"- Cucumber configuration in {config_yml.relative_to(repo_path)}")
        
        # Node.js: cucumber.js
        elif language in ("typescript", "javascript"):
            for cucumber_js in repo_path.glob("**/cucumber.js"):
                config_info.append(f"- Cucumber configuration in {cucumber_js.relative_to(repo_path)}")
        
        if config_info:
            return "\n".join(config_info)
        return ""
