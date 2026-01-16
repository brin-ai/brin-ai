from pathlib import Path
from typing import Optional, Dict, List
import json
from datetime import datetime
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from src.services.ollama_client import get_ollama_client
from src.services.dataset_loader import DatasetLoader
from src.agents.step_definitions import StepDefinitionAgent
from src.models.dataset import CucumberExample
from src.templates import get_template

console = Console()


class CucumberOrchestrator:
    """Orquestrador principal para geração de Step Definitions"""
    
    def __init__(
        self,
        dataset_path: str = "data/GivenWhenThen.json",
        output_dataset_path: str = None,  # ✅ NOVO: caminho do dataset de saída
        model_name: str = "qwen2.5-coder:14b"
    ):
        self.dataset_loader = DatasetLoader(dataset_path)
        
        # ✅ Define caminho do dataset de saída
        if output_dataset_path:
            self.output_dataset_path = Path(output_dataset_path)
        else:
            # Default: mesmo diretório do input com sufixo _generated
            input_path = Path(dataset_path)
            self.output_dataset_path = input_path.parent / f"{input_path.stem}_generated.json"
        
        # Cria diretório se não existir
        self.output_dataset_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.ollama_client = get_ollama_client()
        self.model_name = model_name
        self.step_agent: Optional[StepDefinitionAgent] = None
        
        # Lista para armazenar resultados
        self.generation_results: List[Dict] = []
    
    def setup(self) -> bool:
        """Inicializa o sistema e valida conexões"""
        console.print("\n🚀 Iniciando BrinAI POC...")
        
        console.print("🔌 Testando conexão com Ollama...")
        if not self.ollama_client.test_connection():
            console.print("❌ Falha ao conectar com Ollama. Verifique se está rodando.")
            return False
        console.print("✅ Ollama conectado")
        
        try:
            self.dataset_loader.load()
        except Exception as e:
            console.print(f"❌ Erro ao carregar dataset: {e}")
            return False
        
        console.print("🤖 Inicializando Step Definition Agent...")
        llm = self.ollama_client.get_llm(self.model_name)
        self.step_agent = StepDefinitionAgent(llm)
        console.print("✅ Agente inicializado")
        
        # ✅ Mostra onde será salvo o dataset
        console.print(f"\n📁 Dataset de saída: {self.output_dataset_path}")
        
        return True
    
    def generate_from_example(
        self,
        example: CucumberExample,
        use_existing_steps: bool = True,
        use_system_code: bool = True
    ) -> str:
        """Gera step definitions a partir de um exemplo do dataset"""
        
        if self.step_agent is None:
            raise RuntimeError("Agente não inicializado. Execute setup() primeiro.")
        
        console.print(f"\n📝 Processando: {example.feature_file}")
        console.print(f"   Repositório: {example.repository}")
        console.print(f"   Linguagem: {example.language}")
        
        feature_name = Path(example.feature_file).stem
        
        # Prepara contexto
        existing_steps = example.step_definitions_content if use_existing_steps else ""
        
        # Adiciona system code como contexto
        system_code = ""
        if use_system_code and example.system_code_files:
            console.print(f"   📦 System code files: {len(example.system_code_files)}")
            for i, code_file in enumerate(example.system_code_files[:3]):
                system_code += f"\n// File: {code_file.path}\n{code_file.content[:500]}\n"
        
        generated_code = self.step_agent.generate_step_definitions(
            feature_content=example.feature_content,
            language=example.language,
            existing_steps=existing_steps,
            system_code=system_code,
            feature_name=feature_name
        )
        
        return generated_code
    
    def batch_generate(
        self,
        language: Optional[str] = None,
        max_examples: int = None,
        start_index: int = 0
    ):
        """
        Gera step definitions em lote e cria dataset de saída
        
        Args:
            language: Filtrar por linguagem específica
            max_examples: Número máximo de exemplos (None = todos)
            start_index: Índice inicial (para continuar processamento)
        """
        
        if language:
            examples = self.dataset_loader.get_examples_by_language(language)
            console.print(f"\n🔍 Filtrado por linguagem: {language}")
        else:
            examples = self.dataset_loader._dataset.examples
        
        # Aplica limite se especificado
        if max_examples:
            examples = examples[start_index:start_index + max_examples]
        else:
            examples = examples[start_index:]
        
        console.print(f"📦 Processando {len(examples)} exemplos (início: {start_index})...")
        
        # Limpa resultados anteriores
        self.generation_results = []
        stats = {
            "success": 0,
            "error": 0,
            "total_chars_generated": 0
        }
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console
        ) as progress:
            task = progress.add_task("Gerando...", total=len(examples))
            
            for i, example in enumerate(examples):
                actual_index = start_index + i
                
                try:
                    # Gera step definitions
                    generated_code = self.generate_from_example(example)
                    
                    # Valida extensão
                    try:
                        template = get_template(example.language)
                        ext = template.file_extension
                    except ValueError:
                        ext = "txt"
                    
                    # ✅ Armazena resultado (SEM salvar arquivo)
                    self.generation_results.append({
                        "index": actual_index,
                        "repository": example.repository,
                        "language": example.language,
                        "normalized_repo_path": example.normalized_repo_path,
                        "feature_file": example.feature_file,
                        "feature_content": example.feature_content,
                        "generated_step_definitions_content": generated_code,
                        "generated_step_definitions_extension": ext,
                        "original_step_definitions_file": example.step_definitions_file,
                        "original_step_definitions_content": example.step_definitions_content,
                        "system_code_files": [
                            {
                                "name": f.name,
                                "path": f.path,
                                "content": f.content
                            }
                            for f in example.system_code_files
                        ],
                        "status": "success",
                        "error": None,
                        "generated_chars": len(generated_code)
                    })
                    
                    stats["success"] += 1
                    stats["total_chars_generated"] += len(generated_code)
                    
                    progress.update(
                        task,
                        advance=1,
                        description=f"✅ [{actual_index}] {Path(example.feature_file).name}"
                    )
                    
                except Exception as e:
                    # Armazena erro no dataset
                    self.generation_results.append({
                        "index": actual_index,
                        "repository": example.repository,
                        "language": example.language,
                        "normalized_repo_path": example.normalized_repo_path,
                        "feature_file": example.feature_file,
                        "feature_content": example.feature_content,
                        "original_step_definitions_file": example.step_definitions_file,
                        "status": "error",
                        "error": str(e),
                        "generated_chars": 0
                    })
                    
                    stats["error"] += 1
                    console.print(f"\n❌ Erro no exemplo {actual_index}: {e}")
                    progress.update(task, advance=1)
        
        console.print(f"\n📊 Resultados:")
        console.print(f"   ✅ Sucesso: {stats['success']}")
        console.print(f"   ❌ Erros: {stats['error']}")
        console.print(f"   📝 Total gerado: {stats['total_chars_generated']:,} caracteres")
        
        # Salva dataset de saída
        self._save_output_dataset()
    
    def _save_output_dataset(self):
        """Salva dataset JSON com os resultados da geração"""
        
        # Calcula estatísticas por linguagem
        languages_stats = {}
        for result in self.generation_results:
            lang = result.get("language", "unknown")
            if lang not in languages_stats:
                languages_stats[lang] = {"success": 0, "error": 0, "total": 0}
            
            languages_stats[lang]["total"] += 1
            if result["status"] == "success":
                languages_stats[lang]["success"] += 1
            else:
                languages_stats[lang]["error"] += 1
        
        dataset_output = {
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "model": self.model_name,
                "total_examples": len(self.generation_results),
                "successful": sum(1 for r in self.generation_results if r["status"] == "success"),
                "failed": sum(1 for r in self.generation_results if r["status"] == "error"),
                "total_chars_generated": sum(r.get("generated_chars", 0) for r in self.generation_results),
                "languages_stats": languages_stats
            },
            "examples": self.generation_results
        }
        
        # Salva com formatação legível
        with open(self.output_dataset_path, 'w', encoding='utf-8') as f:
            json.dump(dataset_output, f, indent=2, ensure_ascii=False)
        
        file_size_mb = self.output_dataset_path.stat().st_size / (1024 * 1024)
        
        console.print(f"\n💾 Dataset de saída salvo:")
        console.print(f"   📁 {self.output_dataset_path}")
        console.print(f"   📊 {dataset_output['metadata']['total_examples']} exemplos")
        console.print(f"   ✅ {dataset_output['metadata']['successful']} sucessos")
        console.print(f"   ❌ {dataset_output['metadata']['failed']} erros")
        console.print(f"   💿 {file_size_mb:.2f} MB")
        console.print(f"\n📈 Por linguagem:")
        for lang, stats in languages_stats.items():
            console.print(f"   • {lang}: {stats['success']}/{stats['total']} sucessos")