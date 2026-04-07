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
from typing import List, Optional

from src.utils.logger import log


class CodebaseContextBuilder:
    """Extrai contexto de código existente para ajudar na geração."""
    
    def build_context(
        self, 
        repo_path: Path, 
        language: str, 
        target_file: Path,  # CRÍTICO: arquivo que estamos gerando - DEVE SER EXCLUÍDO
        max_files: int = 5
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
        existing_steps = self._find_existing_steps(repo_path, language, target_file, max_files)
        if existing_steps:
            context_parts.append("EXISTING STEP DEFINITIONS IN PROJECT:")
            context_parts.append(existing_steps)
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
        max_files: int
    ) -> str:
        """
        Busca step definitions existentes.
        
        CRÍTICO: NUNCA inclui o target_file (ground truth).
        """
        step_files = []
        
        # Normalizar caminhos para comparação
        target_resolved = target_file.resolve()
        
        # Padrões de busca por linguagem
        if language == "java":
            pattern = "**/step_definitions/**/*.java"
            alternative = "**/*Steps.java"
        elif language == "ruby":
            pattern = "**/step_definitions/**/*.rb"
            alternative = "**/*_steps.rb"
        else:  # TypeScript/JavaScript
            pattern = "**/step_definitions/**/*.{ts,js}"
            alternative = "**/*.steps.{ts,js}"
        
        # Buscar arquivos
        for pattern_str in [pattern, alternative]:
            try:
                for file_path in repo_path.glob(pattern_str):
                    # CRÍTICO: Pular o arquivo target (ground truth)
                    if file_path.resolve() == target_resolved:
                        log.info(f"  🚫 EXCLUÍDO do contexto: {file_path.name} (ground truth)")
                        continue
                    
                    if file_path.is_file() and len(step_files) < max_files:
                        step_files.append(file_path)
                        log.info(f"  ✅ Incluído no contexto: {file_path.name}")
            except Exception:
                pass
        
        if not step_files:
            return ""
        
        examples = []
        for step_file in step_files[:max_files]:
            try:
                content = step_file.read_text()
                # Pegar primeiras 30 linhas como exemplo
                lines = content.splitlines()[:30]
                snippet = "\n".join(lines)
                
                examples.append(f"# Example from {step_file.name}:")
                examples.append(snippet)
                examples.append("")
            except Exception:
                pass
        
        return "\n".join(examples)
    
    def _find_helpers(self, repo_path: Path, language: str) -> str:
        """Busca helpers/utilities disponíveis."""
        helpers_info = []
        
        # Ruby: env.rb, support/
        if language == "ruby":
            env_rb = repo_path / "features" / "support" / "env.rb"
            if env_rb.exists():
                try:
                    content = env_rb.read_text()
                    
                    # Procurar variáveis globais ou constantes
                    if "@base_url" in content:
                        helpers_info.append("- @base_url (configured in env.rb)")
                    if "DatabaseCleaner" in content:
                        helpers_info.append("- DatabaseCleaner (available)")
                    if "Capybara" in content:
                        helpers_info.append("- Capybara (configured)")
                except Exception:
                    pass
        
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
            support_files = ["world.ts", "world.js", "hooks.ts", "hooks.js"]
            for support_file in support_files:
                file_path = repo_path / "features" / "support" / support_file
                if file_path.exists():
                    helpers_info.append(f"- {support_file} (configured)")
        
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
            config_yml = repo_path / "config" / "cucumber.yml"
            if config_yml.exists():
                config_info.append("- Cucumber configuration in config/cucumber.yml")
        
        # Node.js: cucumber.js
        elif language in ("typescript", "javascript"):
            cucumber_js = repo_path / "cucumber.js"
            if cucumber_js.exists():
                config_info.append("- Cucumber configuration in cucumber.js")
        
        if config_info:
            return "\n".join(config_info)
        return ""
