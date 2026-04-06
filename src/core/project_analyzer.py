"""
ProjectAnalyzer — Sistema de análise e compreensão de projetos.

Inspirado em SWE-Agent, OpenHands/AutoDevin e Copilot, este módulo:
1. Analisa estrutura do repositório
2. Extrai utilities, helpers e padrões disponíveis
3. Identifica bibliotecas e frameworks
4. Cria knowledge base para guiar geração de código

CRÍTICO: NUNCA olha para step definitions originais (ground truth).
Apenas analisa: support files, package files, helpers, utilities.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

from src.utils.logger import log


@dataclass
class ProjectKnowledge:
    """
    Conhecimento extraído de um projeto.
    
    Contém informações sobre utilities, helpers, padrões e bibliotecas
    que podem ajudar na geração de código de step definitions.
    """
    repository: str
    language: str
    
    # Arquivos de suporte (helpers, utilities)
    support_files: List[str] = field(default_factory=list)
    
    # Imports/requires comuns encontrados no projeto
    common_imports: List[str] = field(default_factory=list)
    
    # Utilities disponíveis (funções helper detectadas)
    available_utilities: Dict[str, str] = field(default_factory=dict)  # nome -> assinatura
    
    # Padrões de código identificados
    code_patterns: List[str] = field(default_factory=list)
    
    # Setup/teardown patterns (BeforeAll, AfterAll, etc)
    setup_patterns: List[str] = field(default_factory=list)
    
    # Exemplos de uso de bibliotecas (não de steps!)
    library_usage_examples: Dict[str, str] = field(default_factory=dict)
    
    # HTTP client usado (axios, fetch, supertest, etc)
    http_client: Optional[str] = None
    
    # Assertion library (chai, jest, etc)
    assertion_library: Optional[str] = None
    
    # Database helpers detectados
    db_helpers: List[str] = field(default_factory=list)
    
    def to_context_string(self, max_chars: int = 2000) -> str:
        """Formata conhecimento para injeção em prompts."""
        lines = [f"## 📚 Conhecimento do Projeto: {self.repository}"]
        
        if self.common_imports:
            lines.append("\n### Imports Comuns (use estes):")
            for imp in self.common_imports[:10]:
                lines.append(f"  - {imp}")
        
        if self.http_client:
            lines.append(f"\n### 🌐 HTTP Client: Use `{self.http_client}` para requests HTTP")
        
        if self.assertion_library:
            lines.append(f"### ✅ Assertions: Use `{self.assertion_library}` para validações")
        
        if self.available_utilities:
            lines.append("\n### 🛠️ Utilities Disponíveis:")
            for name, sig in list(self.available_utilities.items())[:5]:
                lines.append(f"  - {sig}")
        
        if self.setup_patterns:
            lines.append("\n### ⚙️ Setup/Teardown Patterns:")
            for pattern in self.setup_patterns[:3]:
                lines.append(f"  - {pattern}")
        
        if self.library_usage_examples:
            lines.append("\n### 📖 Exemplos de Uso:")
            for lib, example in list(self.library_usage_examples.items())[:2]:
                lines.append(f"  - {lib}: {example[:100]}")
        
        result = "\n".join(lines)
        if len(result) > max_chars:
            result = result[:max_chars] + "\n[... conhecimento truncado ...]"
        
        return result


class ProjectAnalyzer:
    """
    Analisa repositório para extrair conhecimento útil para geração de código.
    
    Estratégia:
    1. Identifica arquivos de suporte (support/, helpers/, utils/)
    2. Extrai padrões de imports
    3. Detecta utilities e funções helper
    4. Identifica bibliotecas usadas
    5. NUNCA olha step definitions (ground truth)
    """
    
    # Padrões de arquivos a IGNORAR (ground truth e irrelevantes)
    IGNORE_PATTERNS = [
        r'steps?\.ts$',
        r'steps?\.js$',
        r'step[-_]?definitions?\.ts$',
        r'step[-_]?definitions?\.js$',
        r'step[-_]?defs?\.ts$',
        r'step[-_]?defs?\.js$',
        r'\.feature$',
        r'node_modules/',
        r'\.git/',
        r'dist/',
        r'build/',
        r'coverage/',
    ]
    
    # Padrões de arquivos a ANALISAR (helpers, support, utils)
    INCLUDE_PATTERNS = [
        r'support/',
        r'helpers?/',
        r'utils?/',
        r'lib/',
        r'common/',
        r'shared/',
        r'fixtures?/',
        r'hooks?\.ts$',
        r'hooks?\.js$',
        r'setup\.ts$',
        r'setup\.js$',
        r'world\.ts$',
        r'world\.js$',
    ]
    
    def __init__(self, snapshot_path: str, language: str = "nodejs"):
        self.snapshot_path = Path(snapshot_path)
        self.language = language.lower()
        self.knowledge: Optional[ProjectKnowledge] = None
    
    def analyze(self, repository: str) -> ProjectKnowledge:
        """
        Executa análise completa do projeto.
        
        Returns:
            ProjectKnowledge com informações extraídas
        """
        log.info(f"  🔍 Analisando projeto: {repository}")
        
        knowledge = ProjectKnowledge(repository=repository, language=self.language)
        
        # 1. Encontra arquivos de suporte
        support_files = self._find_support_files()
        knowledge.support_files = [str(f) for f in support_files]
        log.info(f"    📁 {len(support_files)} arquivo(s) de suporte encontrados")
        
        # 2. Analisa cada arquivo de suporte
        for file_path in support_files:
            self._analyze_file(file_path, knowledge)
        
        # 3. Analisa package.json/Gemfile para dependências
        self._analyze_dependencies(knowledge)
        
        # 4. Detecta bibliotecas principais
        self._detect_main_libraries(knowledge)
        
        # 5. Extrai padrões comuns
        self._extract_patterns(knowledge)
        
        self.knowledge = knowledge
        
        log.info(f"    ✅ Análise completa:")
        log.info(f"       - {len(knowledge.common_imports)} imports comuns")
        log.info(f"       - {len(knowledge.available_utilities)} utilities")
        log.info(f"       - HTTP: {knowledge.http_client or 'não detectado'}")
        log.info(f"       - Assertions: {knowledge.assertion_library or 'não detectado'}")
        
        return knowledge
    
    def _find_support_files(self) -> List[Path]:
        """Encontra arquivos de suporte (NÃO step definitions)."""
        support_files = []
        
        for root, dirs, files in os.walk(self.snapshot_path):
            # Ignora diretórios irrelevantes
            dirs[:] = [d for d in dirs if not any(
                re.search(pattern, d) for pattern in ['node_modules', '.git', 'dist', 'build']
            )]
            
            for file in files:
                file_path = Path(root) / file
                relative_path = file_path.relative_to(self.snapshot_path)
                path_str = str(relative_path)
                
                # Ignora step definitions e arquivos irrelevantes
                if any(re.search(pattern, path_str, re.IGNORECASE) for pattern in self.IGNORE_PATTERNS):
                    continue
                
                # Inclui arquivos de suporte
                if any(re.search(pattern, path_str, re.IGNORECASE) for pattern in self.INCLUDE_PATTERNS):
                    support_files.append(file_path)
                    continue
                
                # Inclui package.json, Gemfile, etc
                if file in ['package.json', 'Gemfile', 'requirements.txt', 'pom.xml']:
                    support_files.append(file_path)
        
        return support_files
    
    def _analyze_file(self, file_path: Path, knowledge: ProjectKnowledge) -> None:
        """Analisa um arquivo de suporte e extrai informações."""
        try:
            content = file_path.read_text(encoding='utf-8', errors='ignore')
        except Exception as e:
            log.debug(f"    ⚠️  Erro ao ler {file_path}: {e}")
            return
        
        # Extrai imports
        self._extract_imports(content, knowledge)
        
        # Extrai funções helper
        self._extract_utilities(content, knowledge, file_path.name)
        
        # Extrai setup/teardown patterns
        self._extract_setup_patterns(content, knowledge)
        
        # Extrai exemplos de uso de bibliotecas
        self._extract_library_examples(content, knowledge)
    
    def _extract_imports(self, content: str, knowledge: ProjectKnowledge) -> None:
        """Extrai imports/requires do código."""
        # TypeScript/JavaScript
        # import { X } from 'module';
        # import X from 'module';
        # const { X } = require('module');
        
        import_patterns = [
            r"import\s+{([^}]+)}\s+from\s+['\"]([^'\"]+)['\"]",
            r"import\s+(\w+)\s+from\s+['\"]([^'\"]+)['\"]",
            r"const\s+{([^}]+)}\s*=\s*require\(['\"]([^'\"]+)['\"]\)",
            r"const\s+(\w+)\s*=\s*require\(['\"]([^'\"]+)['\"]\)",
        ]
        
        for pattern in import_patterns:
            for match in re.finditer(pattern, content):
                module = match.group(2) if len(match.groups()) >= 2 else match.group(1)
                
                # Ignora imports relativos internos
                if module.startswith('.') or module.startswith('/'):
                    continue
                
                # Monta import statement
                if '{' in match.group(0):
                    symbols = match.group(1).strip()
                    import_stmt = f"import {{ {symbols} }} from '{module}';"
                else:
                    symbol = match.group(1).strip()
                    import_stmt = f"import {symbol} from '{module}';"
                
                if import_stmt not in knowledge.common_imports:
                    knowledge.common_imports.append(import_stmt)
    
    def _extract_utilities(self, content: str, knowledge: ProjectKnowledge, filename: str) -> None:
        """Extrai funções helper/utility."""
        # TypeScript/JavaScript: export function name(...) ou export const name = (...) =>
        
        function_patterns = [
            r"export\s+(?:async\s+)?function\s+(\w+)\s*\(([^)]*)\)",
            r"export\s+const\s+(\w+)\s*=\s*(?:async\s+)?\([^)]*\)\s*=>",
        ]
        
        for pattern in function_patterns:
            for match in re.finditer(pattern, content):
                func_name = match.group(1)
                params = match.group(2) if len(match.groups()) >= 2 else ""
                
                signature = f"{func_name}({params})"
                
                # Adiciona contexto do arquivo
                key = f"{filename}::{func_name}"
                knowledge.available_utilities[key] = signature
    
    def _extract_setup_patterns(self, content: str, knowledge: ProjectKnowledge) -> None:
        """Extrai padrões de setup/teardown."""
        setup_keywords = ['BeforeAll', 'AfterAll', 'Before', 'After', 'setWorldConstructor']
        
        for keyword in setup_keywords:
            if keyword in content:
                # Tenta extrair o pattern de uso
                pattern_match = re.search(
                    rf"{keyword}\s*\([^)]*\)\s*=>",
                    content
                )
                if pattern_match:
                    pattern = pattern_match.group(0)
                    if pattern not in knowledge.setup_patterns:
                        knowledge.setup_patterns.append(f"{keyword} usage detected")
    
    def _extract_library_examples(self, content: str, knowledge: ProjectKnowledge) -> None:
        """Extrai exemplos de uso de bibliotecas populares."""
        # Axios usage
        if 'axios' in content.lower():
            axios_match = re.search(r'axios\.(get|post|put|delete)\([^)]+\)', content)
            if axios_match:
                example = axios_match.group(0)
                knowledge.library_usage_examples['axios'] = example
        
        # Supertest usage
        if 'supertest' in content.lower() or 'request(' in content:
            supertest_match = re.search(r'request\([^)]+\)\.(get|post|put|delete)\([^)]+\)', content)
            if supertest_match:
                example = supertest_match.group(0)
                knowledge.library_usage_examples['supertest'] = example
        
        # Chai/expect usage
        if 'expect' in content:
            expect_match = re.search(r'expect\([^)]+\)\.(to|toBe|toEqual)[^;]+', content)
            if expect_match:
                example = expect_match.group(0)
                knowledge.library_usage_examples['expect'] = example
    
    def _analyze_dependencies(self, knowledge: ProjectKnowledge) -> None:
        """Analisa arquivo de dependências (package.json, Gemfile, etc)."""
        if self.language in ('nodejs', 'node', 'javascript', 'typescript'):
            package_json = self.snapshot_path / 'package.json'
            if package_json.exists():
                try:
                    data = json.loads(package_json.read_text())
                    deps = {**data.get('dependencies', {}), **data.get('devDependencies', {})}
                    
                    # Detecta principais bibliotecas
                    if 'axios' in deps:
                        knowledge.http_client = 'axios'
                    elif 'supertest' in deps:
                        knowledge.http_client = 'supertest'
                    elif 'node-fetch' in deps:
                        knowledge.http_client = 'fetch'
                    
                    if 'chai' in deps:
                        knowledge.assertion_library = 'chai'
                    elif '@jest/globals' in deps or 'jest' in deps:
                        knowledge.assertion_library = 'jest'
                    
                    # Database helpers
                    for dep in deps:
                        if any(db in dep.lower() for db in ['mongoose', 'sequelize', 'typeorm', 'prisma']):
                            knowledge.db_helpers.append(dep)
                    
                except Exception as e:
                    log.debug(f"    ⚠️  Erro ao analisar package.json: {e}")
    
    def _detect_main_libraries(self, knowledge: ProjectKnowledge) -> None:
        """Detecta bibliotecas principais baseado em imports comuns."""
        import_str = " ".join(knowledge.common_imports).lower()
        
        # HTTP clients
        if not knowledge.http_client:
            if 'axios' in import_str:
                knowledge.http_client = 'axios'
            elif 'supertest' in import_str:
                knowledge.http_client = 'supertest'
            elif 'node-fetch' in import_str or 'fetch' in import_str:
                knowledge.http_client = 'fetch'
        
        # Assertion libraries
        if not knowledge.assertion_library:
            if 'chai' in import_str:
                knowledge.assertion_library = 'chai'
            elif 'jest' in import_str or '@jest/globals' in import_str:
                knowledge.assertion_library = 'jest'
    
    def _extract_patterns(self, knowledge: ProjectKnowledge) -> None:
        """Extrai padrões comuns de código."""
        # Pattern: uso de async/await
        if any('async' in imp for imp in knowledge.common_imports):
            knowledge.code_patterns.append("Usa async/await para operações assíncronas")
        
        # Pattern: TypeScript
        if self.language in ('typescript', 'nodejs') and any(
            '.ts' in sf for sf in knowledge.support_files
        ):
            knowledge.code_patterns.append("Projeto TypeScript - use tipagem")
        
        # Pattern: HTTP testing
        if knowledge.http_client:
            knowledge.code_patterns.append(
                f"Use {knowledge.http_client} para chamadas HTTP nos steps"
            )
        
        # Pattern: Assertions
        if knowledge.assertion_library:
            knowledge.code_patterns.append(
                f"Use {knowledge.assertion_library} para assertions/validações"
            )


def analyze_project(snapshot_path: str, repository: str, language: str = "nodejs") -> ProjectKnowledge:
    """
    Função helper para análise rápida de projeto.
    
    Args:
        snapshot_path: Caminho para o snapshot do repositório
        repository: Nome do repositório
        language: Linguagem do projeto
        
    Returns:
        ProjectKnowledge com informações extraídas
    """
    analyzer = ProjectAnalyzer(snapshot_path, language)
    return analyzer.analyze(repository)
