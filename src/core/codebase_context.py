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
        scenario_terms = self._extract_terms(scenario_name, feature_content)
        existing_steps = self._find_existing_steps(
            repo_path,
            language,
            target_file,
            max_files=max_files,
            scenario_terms=scenario_terms,
        )
        if existing_steps:
            context_parts.append("EXISTING STEP DEFINITIONS IN PROJECT:")
            context_parts.append(existing_steps)
            context_parts.append("")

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
    
    def _find_existing_steps(
        self, 
        repo_path: Path, 
        language: str, 
        target_file: Path,
        max_files: int,
        scenario_terms: Sequence[str],
    ) -> str:
        """
        Busca step definitions existentes.
        
        CRÍTICO: NUNCA inclui o target_file (ground truth).
        """
        step_files: List[Tuple[int, Path]] = []
        seen = set()
        
        # Normalizar caminhos para comparação
        target_resolved = target_file.resolve()
        
        # Padrões de busca por linguagem
        if language == "java":
            patterns = ["**/step_definitions/**/*.java", "**/*Steps.java"]
        elif language == "ruby":
            patterns = ["**/step_definitions/**/*.rb", "**/*_steps.rb"]
        else:  # TypeScript/JavaScript
            patterns = [
                "**/step_definitions/**/*.ts",
                "**/step_definitions/**/*.js",
                "**/*.steps.ts",
                "**/*.steps.js",
            ]
        
        # Buscar arquivos
        for pattern_str in patterns:
            try:
                for file_path in repo_path.glob(pattern_str):
                    # CRÍTICO: Pular o arquivo target (ground truth)
                    if file_path.resolve() == target_resolved:
                        log.info(f"  🚫 EXCLUÍDO do contexto: {file_path.name} (ground truth)")
                        continue
                    if not file_path.is_file() or self._should_skip(file_path):
                        continue

                    resolved = file_path.resolve()
                    if resolved in seen:
                        continue
                    seen.add(resolved)
                    score = self._score_candidate(file_path, "", target_file, scenario_terms, prefer_same_dir=True)
                    step_files.append((score, file_path))
            except Exception:
                pass

        if not step_files:
            return ""

        step_files.sort(key=lambda item: (-item[0], len(str(item[1]))))
        examples = []
        for _score, step_file in step_files[:max_files]:
            try:
                content = step_file.read_text(encoding="utf-8", errors="replace")
                snippet = self._extract_relevant_snippet(content, scenario_terms)
                if not self._is_useful_example_snippet(snippet):
                    continue
                examples.append(f"# Example from {step_file.relative_to(repo_path)}:")
                examples.append(snippet)
                examples.append("")
            except Exception:
                pass
        
        return "\n".join(examples)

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
                score = self._score_candidate(file_path, content, target_file, scenario_terms)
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

    def _score_candidate(
        self,
        file_path: Path,
        content: str,
        target_file: Path,
        scenario_terms: Sequence[str],
        *,
        prefer_same_dir: bool = False,
    ) -> int:
        score = 0
        if prefer_same_dir and file_path.parent == target_file.parent:
            score += 5
        elif target_file.parent in file_path.parents:
            score += 2

        lowered_path = str(file_path).lower()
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
        if any(marker in lowered_path for marker in ("/tests/", "/test/", "/spec/")):
            score += 1
        if any(marker in lowered_path for marker in ("/bdd-test/", "/src/test/", "/features/")):
            score += 2
        if "/proto/" in lowered_path:
            score -= 3
        return score

    @staticmethod
    def _extract_relevant_snippet(content: str, scenario_terms: Sequence[str], max_lines: int = 28) -> str:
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
    def _is_useful_example_snippet(snippet: str) -> bool:
        nonempty = [line.strip() for line in (snippet or "").splitlines() if line.strip()]
        if len(nonempty) < 4:
            return False
        if len(snippet.strip()) < 80:
            return False
        signal_tokens = (
            "@Given",
            "@When",
            "@Then",
            "Given(",
            "When(",
            "Then(",
            "Given '",
            "When '",
            "Then '",
            "class ",
            "def ",
            "function ",
        )
        return any(token in snippet for token in signal_tokens)
    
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
                if "@base_url" in content:
                    helpers_info.append(f"- {env_rb.relative_to(repo_path)}: @base_url configured")
                if "DatabaseCleaner" in content:
                    helpers_info.append(f"- {env_rb.relative_to(repo_path)}: DatabaseCleaner available")
                if "Capybara" in content:
                    helpers_info.append(f"- {env_rb.relative_to(repo_path)}: Capybara configured")
        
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
