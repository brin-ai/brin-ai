"""
LanguageRouter — Detecta linguagem e retorna agente unificado.

Este componente é responsável por:
1. Detectar a linguagem do arquivo target (Java, Ruby, TypeScript, JavaScript)
2. Validar consistência com arquivos de build do projeto
3. Retornar o UnifiedStepsAgent que se adapta à linguagem detectada

ATUALIZAÇÃO: Agora usa UnifiedStepsAgent ao invés de agentes especializados separados.
Isso garante consistência na geração e facilita avaliação comparativa entre linguagens.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Dict

from src.utils.logger import log

if TYPE_CHECKING:
    from src.agents.planning_agent import ExecutionPlan
    from src.agents.unified_steps_agent import UnifiedStepsAgent


class LanguageDetectionError(Exception):
    """Erro ao detectar linguagem do projeto."""
    pass


class LanguageRouter:
    """
    Router que detecta linguagem e retorna agente especializado.
    
    Detecção em 3 camadas:
    1. Extensão do arquivo (.java, .rb, .ts, .js)
    2. Arquivos de build (pom.xml, Gemfile, package.json)
    3. Padrões no código existente (imports, sintaxe)
    """
    
    # Mapeamento de extensões para linguagens
    EXT_TO_LANG: Dict[str, str] = {
        ".java": "java",
        ".rb": "ruby",
        ".ts": "typescript",
        ".js": "javascript",
    }
    
    # Arquivos de build por linguagem
    BUILD_FILES: Dict[str, list[str]] = {
        "java": ["pom.xml", "build.gradle", "build.gradle.kts"],
        "ruby": ["Gemfile", "Gemfile.lock"],
        "nodejs": ["package.json", "tsconfig.json"],
    }
    
    def __init__(self):
        """Inicializa o router."""
        self._cache: Dict[str, str] = {}
    
    def detect_language(self, plan: ExecutionPlan) -> str:
        """
        Detecta a linguagem do projeto.
        
        Args:
            plan: ExecutionPlan contendo target_file e repo_path
            
        Returns:
            str: "java", "ruby", "typescript" ou "javascript"
            
        Raises:
            LanguageDetectionError: Se não conseguir detectar ou houver inconsistência
        """
        target_file = Path(plan.target_file)
        repo_path = Path(plan.snapshot_path)
        
        target_for_cache = (
            target_file if target_file.is_absolute() else repo_path / target_file
        )
        # Inclui o alvo porque monorepos podem ter raízes de build diferentes
        # para arquivos com a mesma extensão.
        cache_key = f"{repo_path}:{target_for_cache}:{target_file.suffix}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        # 1. Detecção por extensão
        ext = target_file.suffix
        if ext not in self.EXT_TO_LANG:
            raise LanguageDetectionError(
                f"Extensão não suportada: {ext}. "
                f"Suportadas: {list(self.EXT_TO_LANG.keys())}"
            )
        
        lang_from_ext = self.EXT_TO_LANG[ext]
        log.info(f"  🔍 Extensão detectada: {ext} → {lang_from_ext}")
        
        # 2. Validação com arquivos de build
        build_lang = self._detect_from_build_files(repo_path, target_file)
        if build_lang:
            log.info(f"  📦 Build file detectado: {build_lang}")
            
            # Validar consistência
            if not self._languages_compatible(lang_from_ext, build_lang):
                raise LanguageDetectionError(
                    f"Inconsistência: arquivo {ext} em projeto {build_lang}. "
                    f"Esperado: {self._expected_extensions(build_lang)}"
                )
        
        # TypeScript vs JavaScript - refinar
        if lang_from_ext in ("typescript", "javascript"):
            refined = self._refine_nodejs_language(repo_path, lang_from_ext)
            log.info(f"  🎯 Node.js refinado: {refined}")
            lang_from_ext = refined
        
        # Cache e retorna
        self._cache[cache_key] = lang_from_ext
        return lang_from_ext
    
    def _detect_from_build_files(
        self,
        repo_path: Path,
        target_file: Optional[Path] = None,
    ) -> Optional[str]:
        """Detecta linguagem pelo build file mais próximo do arquivo alvo."""
        for directory in self._build_search_dirs(repo_path, target_file):
            lang = self._detect_build_lang_in_dir(directory)
            if lang:
                return lang
        return None

    def _build_search_dirs(
        self,
        repo_path: Path,
        target_file: Optional[Path],
    ) -> list[Path]:
        """Retorna diretórios pais do alvo, do mais próximo até a raiz."""
        if target_file is None:
            return [repo_path]

        target_path = (
            target_file if target_file.is_absolute() else repo_path / target_file
        )
        start_dir = target_path if target_path.is_dir() else target_path.parent

        try:
            repo_root = repo_path.resolve()
            current = start_dir.resolve()
            current.relative_to(repo_root)
        except Exception:
            return [repo_path]

        dirs: list[Path] = []
        while True:
            dirs.append(current)
            if current == repo_root:
                break
            parent = current.parent
            if parent == current:
                break
            current = parent
        return dirs

    def _detect_build_lang_in_dir(self, directory: Path) -> Optional[str]:
        """Detecta linguagem baseado em arquivos de build em um diretório."""
        for lang, build_files in self.BUILD_FILES.items():
            for build_file in build_files:
                if (directory / build_file).exists():
                    return lang if lang != "nodejs" else "javascript"
        return None
    
    def _languages_compatible(self, file_lang: str, build_lang: str) -> bool:
        """Verifica se linguagem do arquivo é compatível com projeto."""
        compatibility = {
            "java": ["java"],
            "ruby": ["ruby"],
            "javascript": ["javascript", "typescript"],  # Node.js aceita ambos
            "typescript": ["javascript", "typescript"],
        }
        
        return file_lang in compatibility.get(build_lang, [])
    
    def _expected_extensions(self, build_lang: str) -> list[str]:
        """Retorna extensões esperadas para uma linguagem de build."""
        mapping = {
            "java": [".java"],
            "ruby": [".rb"],
            "javascript": [".js", ".ts"],
        }
        return mapping.get(build_lang, [])
    
    def _refine_nodejs_language(self, repo_path: Path, initial: str) -> str:
        """
        Refina detecção entre TypeScript e JavaScript.
        
        Verifica:
        1. Presença de tsconfig.json
        2. Dependencies em package.json
        3. Maioria dos arquivos no projeto
        """
        # TypeScript explícito
        if (repo_path / "tsconfig.json").exists():
            return "typescript"
        
        # Verificar package.json
        package_json = repo_path / "package.json"
        if package_json.exists():
            try:
                import json
                with open(package_json) as f:
                    data = json.load(f)
                    
                # Tem typescript ou ts-node nas deps?
                all_deps = {
                    **data.get("dependencies", {}),
                    **data.get("devDependencies", {}),
                }
                if "typescript" in all_deps or "ts-node" in all_deps:
                    return "typescript"
            except Exception:
                pass
        
        # Fallback para extensão original
        return initial
    
    def route(
        self,
        plan: ExecutionPlan,
        llm: Any,
        *,
        timeout_seconds: Optional[int] = None,
    ) -> "UnifiedStepsAgent":
        """
        Detecta linguagem e retorna agente especializado.
        
        ATUALIZAÇÃO: Agora retorna sempre UnifiedStepsAgent que se adapta à linguagem.
        A detecção de linguagem ainda é feita para validação e contexto.
        
        Args:
            plan: ExecutionPlan
            llm: LLM instance (ChatOllama, etc)
            timeout_seconds: timeout máximo para chamadas LLM/ReAct
            
        Returns:
            UnifiedStepsAgent configurado para a linguagem detectada
            
        Raises:
            LanguageDetectionError: Se não conseguir rotear
        """
        language = self.detect_language(plan)
        
        log.info(f"  🎯 Roteando para agente unificado: {language.upper()}")
        
        # Import lazy para evitar circular dependency
        from src.agents.unified_steps_agent import UnifiedStepsAgent
        
        return UnifiedStepsAgent(llm, timeout_seconds=timeout_seconds)
