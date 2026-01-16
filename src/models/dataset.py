from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class SystemCodeFile(BaseModel):
    """Representa um arquivo de código do sistema"""
    name: str
    path: str
    content: str


class CucumberExample(BaseModel):
    """Representa um exemplo completo do dataset"""
    repository: str
    language: str
    normalized_repo_path: str
    feature_file: str
    feature_content: str
    step_definitions_file: str
    step_definitions_content: str
    system_code_files: List[SystemCodeFile] = Field(default_factory=list)


class CucumberDataset(BaseModel):
    """Dataset completo de exemplos Cucumber"""
    examples: List[CucumberExample]
    
    @classmethod
    def from_json_file(cls, file_path: str) -> "CucumberDataset":
        """Carrega dataset de arquivo JSON"""
        import json
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls(examples=data)


# ✅ NOVO: Modelo para dataset de saída
class GeneratedExample(BaseModel):
    """Representa um exemplo gerado pelo sistema"""
    index: int
    repository: str
    language: str
    feature_file: str
    feature_content: str
    generated_step_definitions_file: str
    generated_step_definitions_content: str
    original_step_definitions_file: str
    original_step_definitions_content: str
    system_code_files: List[dict] = Field(default_factory=list)
    status: str  # "success" ou "error"
    error: Optional[str] = None


class GeneratedDataset(BaseModel):
    """Dataset de saída com exemplos gerados"""
    metadata: dict
    examples: List[GeneratedExample]