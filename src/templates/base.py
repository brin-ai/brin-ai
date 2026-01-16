"""
Template base para geração de Step Definitions
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class StepPattern:
    """Representa um padrão extraído de um step Gherkin"""
    original_step: str
    step_type: str  # Given, When, Then, And, But
    pattern_regex: str
    parameters: List[Dict[str, str]]  # [{name, type, position}]
    
    
class LanguageTemplate(ABC):
    """Template base para geração de step definitions específicos por linguagem"""
    
    @property
    @abstractmethod
    def language_name(self) -> str:
        """Nome da linguagem"""
        pass
    
    @property
    @abstractmethod
    def file_extension(self) -> str:
        """Extensão do arquivo"""
        pass
    
    @abstractmethod
    def generate_imports(self) -> str:
        """Gera imports necessários para a linguagem"""
        pass
    
    @abstractmethod
    def generate_step_definition(
        self, 
        step_pattern: StepPattern,
        implementation_hint: Optional[str] = None
    ) -> str:
        """Gera um step definition individual"""
        pass
    
    @abstractmethod
    def extract_parameter_pattern(self, step:  str) -> StepPattern:
        """Extrai padrões de parâmetros do step Gherkin"""
        pass
    
    @abstractmethod
    def generate_file_header(self, feature_name: Optional[str] = None) -> str:
        """Gera cabeçalho do arquivo (comentários, metadata)"""
        pass
    
    @abstractmethod
    def generate_file_footer(self) -> str:
        """Gera rodapé do arquivo se necessário"""
        pass
    
    def wrap_step_definitions(self, steps: List[str]) -> str:
        """Envolve múltiplos steps com estrutura completa do arquivo"""
        parts = [
            self.generate_file_header(),
            self.generate_imports(),
            "",
            "\n\n".join(steps),
            self.generate_file_footer(),
        ]
        return "\n". join(filter(None, parts))
    
    @staticmethod
    def detect_step_type(step: str) -> str:
        """Detecta tipo do step (Given/When/Then)"""
        step = step.strip()
        for keyword in ["Given", "When", "Then", "And", "But"]: 
            if step.startswith(keyword + " "):
                return keyword
        return "Given"  # default
    
    @staticmethod
    def identify_parameters(step: str) -> List[Dict[str, str]]: 
        """Identifica parâmetros no step (strings, números, etc)"""
        import re
        parameters = []
        
        # String entre aspas duplas
        for match in re.finditer(r'"([^"]*)"', step):
            parameters.append({
                "type": "string",
                "value": match.group(1),
                "position": match.start(),
                "name": f"param{len(parameters) + 1}"
            })
        
        # String entre aspas simples
        for match in re.finditer(r"'([^']*)'", step):
            if not any(p["position"] == match.start() for p in parameters):
                parameters.append({
                    "type": "string",
                    "value":  match.group(1),
                    "position": match.start(),
                    "name": f"param{len(parameters) + 1}"
                })
        
        # Números inteiros
        for match in re. finditer(r'\b(\d+)\b', step):
            if not any(abs(p["position"] - match.start()) < 2 for p in parameters):
                parameters.append({
                    "type": "int",
                    "value": match.group(1),
                    "position": match.start(),
                    "name": f"count{len([p for p in parameters if p['type'] == 'int']) + 1}"
                })
        
        # Números decimais
        for match in re.finditer(r'\b(\d+\.\d+)\b', step):
            if not any(abs(p["position"] - match. start()) < 2 for p in parameters):
                parameters.append({
                    "type": "float",
                    "value":  match.group(1),
                    "position": match.start(),
                    "name": f"value{len([p for p in parameters if p['type'] == 'float']) + 1}"
                })
        
        # Ordena por posição
        parameters.sort(key=lambda p: p["position"])
        
        return parameters