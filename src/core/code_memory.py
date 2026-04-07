"""
CodeMemory — Sistema de memória de códigos gerados com sucesso.

Mantém histórico de códigos que funcionaram para aprender padrões:
- Padrões de implementação que passaram nos testes
- Bibliotecas que funcionaram bem
- Estruturas de código efetivas

Isso permite que o sistema aprenda com sucessos anteriores e melhore
progressivamente a qualidade do código gerado.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict

from src.utils.logger import log


@dataclass
class SuccessfulCode:
    """Representa um código que foi gerado com sucesso."""
    repository: str
    language: str
    scenario_name: str
    code: str
    target_file: str
    dependencies_used: List[str]
    http_library: Optional[str]
    assertion_library: Optional[str]
    num_steps: int
    compilation_success: bool
    tests_passed: bool
    f1_score: float
    timestamp: str
    
    def to_dict(self) -> dict:
        """Converte para dicionário."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: dict) -> SuccessfulCode:
        """Cria instância a partir de dicionário."""
        return cls(**data)


class CodeMemory:
    """
    Sistema de memória de códigos bem-sucedidos.
    
    Armazena códigos que passaram nos testes para aprendizado futuro.
    """
    
    def __init__(self, memory_file: Path = Path("data/code_memory.jsonl")):
        """
        Inicializa memória.
        
        Args:
            memory_file: Arquivo JSONL para persistir memória
        """
        self.memory_file = memory_file
        self.memory_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Cache em memória
        self._cache: List[SuccessfulCode] = []
        self._load_from_disk()
    
    def _load_from_disk(self):
        """Carrega memória do disco."""
        if not self.memory_file.exists():
            log.info(f"  📝 Criando novo arquivo de memória: {self.memory_file}")
            return
        
        try:
            with open(self.memory_file) as f:
                for line in f:
                    if line.strip():
                        data = json.loads(line)
                        self._cache.append(SuccessfulCode.from_dict(data))
            
            log.info(f"  📚 Memória carregada: {len(self._cache)} códigos bem-sucedidos")
        except Exception as e:
            log.warning(f"  ⚠️  Erro ao carregar memória: {e}")
    
    def add_success(
        self,
        repository: str,
        language: str,
        scenario_name: str,
        code: str,
        target_file: str,
        dependencies_used: List[str],
        http_library: Optional[str] = None,
        assertion_library: Optional[str] = None,
        num_steps: int = 0,
        compilation_success: bool = True,
        tests_passed: bool = True,
        f1_score: float = 0.0,
    ):
        """
        Adiciona código bem-sucedido à memória.
        
        Args:
            repository: Nome do repositório
            language: Linguagem (java, ruby, typescript, javascript)
            scenario_name: Nome do cenário
            code: Código gerado
            target_file: Arquivo target
            dependencies_used: Lista de dependências utilizadas
            http_library: Biblioteca HTTP usada
            assertion_library: Biblioteca de assertions usada
            num_steps: Número de steps
            compilation_success: Se compilou com sucesso
            tests_passed: Se testes passaram
            f1_score: F1 score de reprodução
        """
        success = SuccessfulCode(
            repository=repository,
            language=language,
            scenario_name=scenario_name,
            code=code,
            target_file=target_file,
            dependencies_used=dependencies_used,
            http_library=http_library,
            assertion_library=assertion_library,
            num_steps=num_steps,
            compilation_success=compilation_success,
            tests_passed=tests_passed,
            f1_score=f1_score,
            timestamp=datetime.now().isoformat(),
        )
        
        # Adiciona ao cache
        self._cache.append(success)
        
        # Persiste no disco (append)
        try:
            with open(self.memory_file, "a") as f:
                f.write(json.dumps(success.to_dict()) + "\n")
            log.info(f"  💾 Código salvo na memória: {language} / {scenario_name}")
        except Exception as e:
            log.warning(f"  ⚠️  Erro ao salvar memória: {e}")
    
    def get_similar_examples(
        self,
        language: str,
        repository: Optional[str] = None,
        max_examples: int = 3,
        min_f1_score: float = 0.5,
    ) -> List[SuccessfulCode]:
        """
        Retorna exemplos similares da memória.
        
        Args:
            language: Linguagem alvo
            repository: Nome do repositório (opcional - priorizará mesmo repo)
            max_examples: Número máximo de exemplos
            min_f1_score: F1 score mínimo para considerar
            
        Returns:
            Lista de códigos bem-sucedidos similares
        """
        # Filtrar por linguagem e F1 score
        candidates = [
            c for c in self._cache
            if c.language == language
            and c.tests_passed
            and c.f1_score >= min_f1_score
        ]
        
        if not candidates:
            return []
        
        # Ordenar: mesmo repo primeiro, depois por F1 score
        def sort_key(code: SuccessfulCode) -> tuple:
            same_repo = 1 if repository and code.repository == repository else 0
            return (same_repo, code.f1_score)
        
        candidates.sort(key=sort_key, reverse=True)
        
        return candidates[:max_examples]
    
    def get_stats_by_language(self) -> Dict[str, dict]:
        """Retorna estatísticas por linguagem."""
        stats = {}
        
        for code in self._cache:
            lang = code.language
            if lang not in stats:
                stats[lang] = {
                    "total": 0,
                    "tests_passed": 0,
                    "avg_f1_score": 0.0,
                    "http_libraries": set(),
                    "assertion_libraries": set(),
                }
            
            stats[lang]["total"] += 1
            if code.tests_passed:
                stats[lang]["tests_passed"] += 1
            stats[lang]["avg_f1_score"] += code.f1_score
            
            if code.http_library:
                stats[lang]["http_libraries"].add(code.http_library)
            if code.assertion_library:
                stats[lang]["assertion_libraries"].add(code.assertion_library)
        
        # Calcular médias
        for lang in stats:
            if stats[lang]["total"] > 0:
                stats[lang]["avg_f1_score"] /= stats[lang]["total"]
            stats[lang]["http_libraries"] = list(stats[lang]["http_libraries"])
            stats[lang]["assertion_libraries"] = list(stats[lang]["assertion_libraries"])
        
        return stats
    
    def format_for_prompt(
        self,
        examples: List[SuccessfulCode],
        include_full_code: bool = False,
    ) -> str:
        """
        Formata exemplos para inclusão em prompt.
        
        Args:
            examples: Lista de exemplos
            include_full_code: Se deve incluir código completo (vs apenas padrões)
            
        Returns:
            String formatada para prompt
        """
        if not examples:
            return ""
        
        lines = ["SUCCESSFUL CODE PATTERNS FROM MEMORY:"]
        lines.append("")
        lines.append("These patterns have been proven to work in previous tests:")
        lines.append("")
        
        for i, example in enumerate(examples, 1):
            lines.append(f"Example {i} ({example.language} - F1: {example.f1_score:.2f}):")
            
            if example.http_library:
                lines.append(f"  HTTP library that worked: {example.http_library}")
            if example.assertion_library:
                lines.append(f"  Assertion library that worked: {example.assertion_library}")
            
            if example.dependencies_used:
                lines.append(f"  Dependencies used: {', '.join(example.dependencies_used[:5])}")
            
            if include_full_code:
                # Incluir código completo (limitado)
                code_lines = example.code.splitlines()[:40]
                lines.append("  Code snippet:")
                for code_line in code_lines:
                    lines.append(f"    {code_line}")
            else:
                # Apenas padrões extraídos
                patterns = self._extract_patterns(example.code, example.language)
                if patterns:
                    lines.append("  Patterns that worked:")
                    for pattern in patterns:
                        lines.append(f"    • {pattern}")
            
            lines.append("")
        
        lines.append("⚠️  Use similar patterns in your implementation!")
        return "\n".join(lines)
    
    def _extract_patterns(self, code: str, language: str) -> List[str]:
        """Extrai padrões úteis do código."""
        patterns = []
        
        if language == "java":
            if "RestAssured" in code or "given()" in code:
                patterns.append("Uses REST Assured for HTTP")
            if "assertEquals" in code:
                patterns.append("Uses JUnit assertions")
            if "Response response" in code:
                patterns.append("Stores HTTP response in variable")
        
        elif language == "ruby":
            if "HTTParty" in code:
                patterns.append("Uses HTTParty for HTTP")
            if "expect(" in code:
                patterns.append("Uses RSpec expectations")
            if "@response" in code:
                patterns.append("Stores response in instance variable")
        
        elif language in ("typescript", "javascript"):
            if "axios" in code:
                patterns.append("Uses axios for HTTP")
            if "expect(" in code and "to.equal" in code:
                patterns.append("Uses Chai assertions")
            if "async function" in code or "async (" in code:
                patterns.append("Uses async/await pattern")
        
        return patterns
    
    def clear(self):
        """Limpa memória (uso em testes)."""
        self._cache.clear()
        if self.memory_file.exists():
            self.memory_file.unlink()
        log.info(f"  🗑️  Memória limpa")
