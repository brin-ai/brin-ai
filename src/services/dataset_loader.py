import json
from pathlib import Path
from typing import List, Optional
from rich.console import Console
from src.models.dataset import CucumberDataset, CucumberExample

console = Console()


class DatasetLoader:
    """Carrega e gerencia o dataset de exemplos Cucumber"""
    
    def __init__(self, dataset_path: str = "data/cucumber_dataset. json"):
        self.dataset_path = Path(dataset_path)
        self._dataset:  Optional[CucumberDataset] = None
    
    def _normalize_language(self, example: CucumberExample) -> str:
        """
        Normaliza a linguagem detectando automaticamente nodejs -> javascript/typescript
        """
        language = example.language.lower()
        
        # Se for nodejs, detecta se é JS ou TS
        if language == "nodejs":
            # Verifica extensão do step definitions file
            step_file = example.step_definitions_file. lower()
            
            if step_file.endswith('.ts'):
                return "typescript"
            elif step_file.endswith('.  js'):
                # Verifica se há imports ES6 ou tipos
                content = example.step_definitions_content
                if 'import ' in content and ' from ' in content:
                    # Pode ser TypeScript ou JavaScript ES6
                    # Verifica se tem tipos
                    if ':  string' in content or ': number' in content or 'interface ' in content:
                        return "typescript"
                return "javascript"
            
            # Verifica system_code_files
            for file in example.system_code_files:
                if file['path'].endswith('.ts'):
                    return "typescript"
            
            # Default para JavaScript
            return "javascript"
        
        return language
    
    def load(self) -> CucumberDataset:
        """Carrega dataset do arquivo JSON"""
        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"❌ Dataset não encontrado: {self.dataset_path}"
            )
        
        console.print(f"📂 Carregando dataset de {self.dataset_path}...")
        
        with open(self.dataset_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self._dataset = CucumberDataset(examples=data)
        
        # ✅ Normaliza linguagens
        for example in self._dataset.examples:
            original_lang = example.language
            normalized_lang = self._normalize_language(example)
            if original_lang != normalized_lang: 
                console.print(f"   🔄 {original_lang} → {normalized_lang}:  {example.feature_file}")
                example.language = normalized_lang
        
        console.print(
            f"✅ Dataset carregado:  {len(self._dataset.examples)} exemplos"
        )
        
        return self._dataset
    
    def get_examples_by_language(self, language:  str) -> List[CucumberExample]:
        """Filtra exemplos por linguagem"""
        if self._dataset is None:
            self.load()
        
        return [
            ex for ex in self._dataset.examples 
            if ex.language. lower() == language.lower()
        ]
    
    def get_example_by_index(self, index: int) -> CucumberExample:
        """Retorna exemplo por índice"""
        if self._dataset is None:
            self. load()
        
        return self._dataset.examples[index]