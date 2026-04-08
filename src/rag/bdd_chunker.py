"""
BDD-Specific Chunker - Chunking inteligente para step definitions.

Preserva unidades semânticas completas (1 step = 1 chunk).
Baseado em:
- Feng et al. (2020) - CodeBERT: "Preserve syntactic units"
- Husain et al. (2019) - CodeSearchNet: "Pair docstring+code as unit"
- Cambronero et al. (2019): "Semantic completeness > size limits"
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.utils.logger import log
from src.rag.domain_inference import infer_domain_from_step, infer_domain_from_text


@dataclass
class BDDStep:
    """Representa um step definition completo."""
    
    step_type: str  # Given / When / Then / And / But
    step_pattern: str  # "I am on {string} page"
    step_code: str  # Código completo do step
    full_code: str  # Pattern + code (para chunking)
    
    # Metadados extraídos
    keywords: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    assertion_lib: Optional[str] = None
    interaction_type: Optional[str] = None  # ui/api/db/hybrid


class BDDStepParser:
    """
    Parser específico por linguagem para extrair steps individuais.
    
    Regex patterns baseados em sintaxe Cucumber para cada linguagem.
    """
    
    # Patterns por linguagem (grupos: type, pattern, code)
    RUBY_PATTERN = re.compile(
        r'(Given|When|Then|And|But)\s*\(\s*["\'](.+?)["\']\s*\)\s+do\s+(.*?)\s+end',
        re.DOTALL | re.MULTILINE
    )
    
    TYPESCRIPT_PATTERN = re.compile(
        r'(Given|When|Then|And|But)\s*\(\s*["\'](.+?)["\']\s*,\s*.*?(?:=>)?\s*\{(.*?)\n\s*\}\s*\)',
        re.DOTALL | re.MULTILINE
    )
    
    JAVASCRIPT_PATTERN = re.compile(
        r'(Given|When|Then|And|But)\s*\(\s*["\'](.+?)["\']\s*,\s*.*?(?:=>)?\s*\{(.*?)\n\s*\}\s*\)',
        re.DOTALL | re.MULTILINE
    )
    
    JAVA_PATTERN = re.compile(
        r'@(Given|When|Then|And|But)\s*\(\s*"(.+?)"\s*\)\s+public\s+void\s+\w+\s*\([^)]*\)\s*\{(.*?)\n\s*\}',
        re.DOTALL | re.MULTILINE
    )
    
    def parse_steps(self, code: str, language: str) -> List[BDDStep]:
        """
        Extrai todos os steps de um arquivo de step definitions.
        
        Args:
            code: Conteúdo do arquivo
            language: ruby/typescript/javascript/java
            
        Returns:
            Lista de BDDSteps parseados
        """
        language = language.lower()
        
        if language == "ruby":
            return self._parse_ruby(code)
        elif language in ["typescript", "nodejs"]:
            return self._parse_typescript(code)
        elif language == "javascript":
            return self._parse_javascript(code)
        elif language == "java":
            return self._parse_java(code)
        else:
            log.warning(f"⚠️  BDDParser: linguagem '{language}' não suportada, fallback para regex genérico")
            return self._parse_generic(code)
    
    def _parse_ruby(self, code: str) -> List[BDDStep]:
        """Parse Ruby: Given("pattern") do ... end"""
        steps = []
        
        for match in self.RUBY_PATTERN.finditer(code):
            step_type = match.group(1)
            pattern = match.group(2)
            step_code = match.group(3).strip()
            
            full_code = f'{step_type}("{pattern}") do\n{step_code}\nend'
            
            steps.append(BDDStep(
                step_type=step_type,
                step_pattern=pattern,
                step_code=step_code,
                full_code=full_code,
                keywords=self._extract_keywords(pattern),
                dependencies=self._extract_ruby_dependencies(code),
                assertion_lib=self._detect_ruby_assertions(step_code),
                interaction_type=self._classify_interaction(step_code),
            ))
        
        return steps
    
    def _parse_typescript(self, code: str) -> List[BDDStep]:
        """Parse TypeScript: Given("pattern", () => { ... })"""
        steps = []
        
        for match in self.TYPESCRIPT_PATTERN.finditer(code):
            step_type = match.group(1)
            pattern = match.group(2)
            step_code = match.group(3).strip()
            
            full_code = f'{step_type}("{pattern}", () => {{\n{step_code}\n}})'
            
            steps.append(BDDStep(
                step_type=step_type,
                step_pattern=pattern,
                step_code=step_code,
                full_code=full_code,
                keywords=self._extract_keywords(pattern),
                dependencies=self._extract_nodejs_dependencies(code),
                assertion_lib=self._detect_nodejs_assertions(step_code),
                interaction_type=self._classify_interaction(step_code),
            ))
        
        return steps
    
    def _parse_javascript(self, code: str) -> List[BDDStep]:
        """Parse JavaScript: Given("pattern", function() { ... })"""
        # Similar ao TypeScript, pode ter function() ou arrow function
        return self._parse_typescript(code)  # Reusa pattern
    
    def _parse_java(self, code: str) -> List[BDDStep]:
        """Parse Java: @Given("pattern") public void method() { ... }"""
        steps = []
        
        for match in self.JAVA_PATTERN.finditer(code):
            step_type = match.group(1)
            pattern = match.group(2)
            step_code = match.group(3).strip()
            
            full_code = f'@{step_type}("{pattern}")\npublic void step() {{\n{step_code}\n}}'
            
            steps.append(BDDStep(
                step_type=step_type,
                step_pattern=pattern,
                step_code=step_code,
                full_code=full_code,
                keywords=self._extract_keywords(pattern),
                dependencies=self._extract_java_dependencies(code),
                assertion_lib=self._detect_java_assertions(step_code),
                interaction_type=self._classify_interaction(step_code),
            ))
        
        return steps
    
    def _parse_generic(self, code: str) -> List[BDDStep]:
        """Fallback: tenta extrair steps com regex mais flexível."""
        # Tenta todos os patterns
        steps = []
        for pattern in [self.RUBY_PATTERN, self.TYPESCRIPT_PATTERN, self.JAVA_PATTERN]:
            steps.extend(self._extract_with_pattern(code, pattern))
        return steps
    
    def _extract_with_pattern(self, code: str, pattern: re.Pattern) -> List[BDDStep]:
        """Helper para extrair com pattern específico."""
        steps = []
        for match in pattern.finditer(code):
            try:
                steps.append(BDDStep(
                    step_type=match.group(1),
                    step_pattern=match.group(2),
                    step_code=match.group(3).strip(),
                    full_code=match.group(0),
                ))
            except Exception:
                continue
        return steps
    
    def _extract_keywords(self, pattern: str) -> List[str]:
        """
        Extrai keywords importantes do step pattern.
        Remove stop words, substitui placeholders.
        """
        # Substitui placeholders por token genérico
        text = re.sub(r'\{[^}]+\}', '<PARAM>', pattern.lower())
        text = re.sub(r'"[^"]*"', '<STRING>', text)
        text = re.sub(r"'[^']*'", '<STRING>', text)
        
        # Remove pontuação
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # Tokeniza e remove stop words
        stop_words = {
            'i', 'a', 'an', 'the', 'is', 'are', 'am', 'be', 'to', 'of', 'in', 'on', 'at',
            'for', 'with', 'by', 'from', 'as', 'that', 'this', 'it', 'has', 'have', 'had'
        }
        
        tokens = [
            word for word in text.split()
            if word and word not in stop_words and word != '<param>' and word != '<string>'
        ]
        
        return tokens
    
    def _extract_ruby_dependencies(self, code: str) -> List[str]:
        """Extrai requires/gems do código Ruby."""
        deps = []
        for match in re.finditer(r"require\s+['\"]([^'\"]+)['\"]", code):
            deps.append(match.group(1))
        return deps
    
    def _extract_nodejs_dependencies(self, code: str) -> List[str]:
        """Extrai imports do código Node.js."""
        deps = []
        # import ... from 'package'
        for match in re.finditer(r"from\s+['\"]([^'\"]+)['\"]", code):
            deps.append(match.group(1))
        # require('package')
        for match in re.finditer(r"require\s*\(\s*['\"]([^'\"]+)['\"]\s*\)", code):
            deps.append(match.group(1))
        return deps
    
    def _extract_java_dependencies(self, code: str) -> List[str]:
        """Extrai imports do código Java."""
        deps = []
        for match in re.finditer(r"import\s+([\w.]+);", code):
            deps.append(match.group(1))
        return deps
    
    def _detect_ruby_assertions(self, code: str) -> Optional[str]:
        """Detecta biblioteca de assertions em Ruby."""
        if re.search(r'\bexpect\s*\(', code):
            return "rspec"
        elif re.search(r'\.should\b', code):
            return "rspec-should"
        elif re.search(r'\bassert', code):
            return "test-unit"
        return None
    
    def _detect_nodejs_assertions(self, code: str) -> Optional[str]:
        """Detecta biblioteca de assertions em Node.js."""
        if re.search(r'\bexpect\s*\(', code):
            return "chai"
        elif re.search(r'\bassert\.', code):
            return "assert"
        elif re.search(r'\.toEqual\(', code):
            return "jest"
        return None
    
    def _detect_java_assertions(self, code: str) -> Optional[str]:
        """Detecta biblioteca de assertions em Java."""
        if re.search(r'Assert\.assertEquals', code):
            return "junit"
        elif re.search(r'assertThat\(', code):
            return "assertj"
        elif re.search(r'Assert\.', code):
            return "testng"
        return None
    
    def _classify_interaction(self, code: str) -> str:
        """
        Classifica tipo de interação do step.
        
        Returns:
            'ui' / 'api' / 'db' / 'hybrid' / 'unknown'
        """
        ui_keywords = ['visit', 'click', 'fill_in', 'page', 'element', 'button', 'selenium', 'capybara']
        api_keywords = ['request', 'response', 'http', 'get', 'post', 'api', 'axios', 'fetch']
        db_keywords = ['query', 'database', 'sql', 'insert', 'select', 'update', 'delete', 'activerecord']
        
        code_lower = code.lower()
        
        is_ui = any(kw in code_lower for kw in ui_keywords)
        is_api = any(kw in code_lower for kw in api_keywords)
        is_db = any(kw in code_lower for kw in db_keywords)
        
        count = sum([is_ui, is_api, is_db])
        
        if count == 0:
            return "unknown"
        elif count > 1:
            return "hybrid"
        elif is_ui:
            return "ui"
        elif is_api:
            return "api"
        else:
            return "db"


class BDDStepChunker:
    """
    Chunker específico para BDD que preserva steps completos.
    
    Estratégia:
    1. Parse step definitions em steps individuais
    2. Cada step = 1 chunk (unidade semântica atômica)
    3. Associa feature context correspondente
    4. Gera metadados ricos para busca híbrida
    """
    
    def __init__(self):
        self.parser = BDDStepParser()
    
    def chunk_entry(self, entry: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Divide uma entry do RAGDataset em chunks por step.
        
        Args:
            entry: Entry do RAGDataset.jsonl
            
        Returns:
            Lista de chunks (dicts) prontos para embedding
        """
        chunks = []
        
        language = entry["language"]
        step_defs_content = entry.get("step_definitions_content", "")
        feature_content = entry.get("feature_content", "")
        
        if not step_defs_content:
            log.warning(f"⚠️  Entry sem step_definitions_content: {entry.get('repository', 'unknown')}")
            return chunks
        
        # Parse steps
        steps = self.parser.parse_steps(step_defs_content, language)
        
        if not steps:
            log.warning(f"⚠️  Nenhum step parseado em {entry.get('repository', 'unknown')}")
            return chunks
        
        log.debug(f"📦 BDDChunker: {len(steps)} steps parseados de {entry.get('step_definitions_file', 'unknown')}")
        
        # Extrai feature name (uma vez, vale para todos os steps)
        feature_name = self._extract_feature_name(feature_content)
        
        # Cria chunk por step
        for idx, step in enumerate(steps):
            # Encontra contexto correspondente no feature
            feature_context = self._find_matching_feature_context(
                feature_content, 
                step.step_pattern,
                step.step_type
            )
            
            # Extrai scenario name do contexto
            scenario_name = self._extract_scenario_name(feature_context)
            
            # Infere domínio (ui/api/db/cli/general)
            domain = infer_domain_from_step(
                step_pattern=step.step_pattern,
                step_code=step.step_code,
                feature_context=feature_content,
            )
            
            chunk = {
                "content": step.full_code,
                "language": language,
                "chunk_type": "step_definition",
                "repository": entry["repository"],
                "source_file": entry.get("step_definitions_file", "unknown"),
                "chunk_index": idx,
                
                # 🆕 Feature-aware fields (Phase 1)
                "feature_name": feature_name,
                "scenario_name": scenario_name,
                "feature_text": feature_content,  # Para semantic search
                "domain": domain,
                
                # Metadados BDD-specific
                "step_type": step.step_type,
                "step_pattern": step.step_pattern,
                "step_keywords": step.keywords,
                "feature_context": feature_context,
                "dependencies": step.dependencies,
                "assertion_lib": step.assertion_lib or "unknown",
                "interaction_type": step.interaction_type or "unknown",
                
                # Para busca
                "searchable_text": self._build_searchable_text(step, feature_context),
            }
            
            chunks.append(chunk)
        
        return chunks
    
    def _find_matching_feature_context(
        self, 
        feature_content: str, 
        pattern: str, 
        step_type: str
    ) -> str:
        """
        Encontra o step correspondente no feature file.
        
        Retorna snippet do Scenario que contém o step.
        """
        if not feature_content:
            return ""
        
        lines = feature_content.split('\n')
        
        # Procura por step similar no feature
        pattern_normalized = pattern.lower().replace('{', '').replace('}', '')
        
        for i, line in enumerate(lines):
            line_lower = line.strip().lower()
            
            # Verifica se linha começa com step type
            if line_lower.startswith(step_type.lower()):
                # Verifica similaridade (keywords comuns)
                if self._is_similar(line_lower, pattern_normalized):
                    # Retorna contexto: 3 linhas antes + linha + 2 depois
                    start = max(0, i - 3)
                    end = min(len(lines), i + 3)
                    return '\n'.join(lines[start:end])
        
        return ""
    
    def _is_similar(self, line: str, pattern: str) -> bool:
        """Verifica se linha e pattern são similares (keywords comuns)."""
        line_words = set(re.findall(r'\w+', line.lower()))
        pattern_words = set(re.findall(r'\w+', pattern.lower()))
        
        common = line_words & pattern_words
        return len(common) >= 2  # Pelo menos 2 palavras em comum
    
    def _extract_feature_name(self, feature_content: str) -> Optional[str]:
        """
        Extrai o nome do Feature.
        
        Returns:
            Feature name ou None se não encontrado
        """
        if not feature_content:
            return None
        
        match = re.search(r'^Feature:\s*(.+)$', feature_content, re.MULTILINE)
        if match:
            return match.group(1).strip()
        return None
    
    def _extract_scenario_name(self, feature_context: str) -> Optional[str]:
        """
        Extrai nome do Scenario a partir de um contexto de feature.
        
        Args:
            feature_context: Snippet do feature contendo o step
            
        Returns:
            Scenario name ou None
        """
        if not feature_context:
            return None
        
        # Procura por "Scenario:" ou "Scenario Outline:"
        match = re.search(r'(?:Scenario(?: Outline)?|Example):\s*(.+)$', feature_context, re.MULTILINE)
        if match:
            return match.group(1).strip()
        return None
    
    def _build_searchable_text(self, step: BDDStep, feature_context: str) -> str:
        """
        Constrói texto otimizado para busca híbrida.
        
        Combina: pattern + keywords + feature context
        """
        parts = [
            step.step_pattern,
            ' '.join(step.keywords),
            feature_context,
        ]
        
        return ' '.join(p for p in parts if p)
