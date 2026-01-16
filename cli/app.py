import typer
from pathlib import Path
from rich.console import Console
from rich.table import Table

import sys
from pathlib import Path

# Adicionar diretório raiz ao PYTHONPATH
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.orchestrator import CucumberOrchestrator

app = typer.Typer(
    name="BrinAI",
    help="🥒 BrinAI: Gerador de Step Definitions com IA",
    add_completion=False,
)

console = Console()


@app.command()
def setup(
    dataset: str = typer.Option(
        "data/GivenWhenThen.json",
        "--dataset", "-d",
        help="Caminho para o dataset JSON de entrada"
    ),
    output_dataset: str = typer.Option(
        None,
        "--output-dataset", "-o",
        help="Caminho para o dataset JSON de saída (default: <input>_generated.json)"
    ),
    model: str = typer.Option(
        "qwen2.5-coder:14b",
        "--model", "-m",
        help="Modelo Ollama a usar"
    ),
):
    """
    🔧 Configura e valida o ambiente
    """
    orchestrator = CucumberOrchestrator(
        dataset_path=dataset,
        output_dataset_path=output_dataset,
        model_name=model
    )
    
    if orchestrator.setup():
        console.print("\n✅ Setup concluído com sucesso!")
    else:
        console.print("\n❌ Setup falhou. Verifique os logs acima.")
        raise typer.Exit(1)


@app.command()
def batch(
    dataset: str = typer.Option(
        "data/GivenWhenThen.json",
        "--dataset", "-d",
        help="Caminho para o dataset JSON de entrada"
    ),
    output_dataset: str = typer.Option(
        None,
        "--output-dataset", "-o",
        help="Caminho para o dataset JSON de saída (default: <input>_generated.json)"
    ),
    language: str = typer.Option(
        None,
        "--language", "-l",
        help="Filtrar por linguagem (javascript, java, ruby, typescript)"
    ),
    max_examples: int = typer.Option(
        None,
        "--max", "-n",
        help="Número máximo de exemplos a processar (None = todos)"
    ),
    start_index: int = typer.Option(
        0,
        "--start", "-s",
        help="Índice inicial (para continuar processamento)"
    ),
    model: str = typer.Option(
        "qwen2.5-coder:14b",
        "--model", "-m",
        help="Modelo Ollama"
    ),
):
    """
    📦 Gera step definitions em lote e cria dataset de saída
    
    Exemplos:
      brinai batch --max 10
      brinai batch --language ruby --max 50
      brinai batch --output-dataset output/results.json
      brinai batch --start 100 --max 50  (processa índices 100-149)
    """
    orchestrator = CucumberOrchestrator(
        dataset_path=dataset,
        output_dataset_path=output_dataset,
        model_name=model
    )
    
    if not orchestrator.setup():
        raise typer.Exit(1)
    
    orchestrator.batch_generate(
        language=language,
        max_examples=max_examples,
        start_index=start_index
    )
    
    console.print("\n✅ Processamento em lote concluído!")


@app.command()
def list_dataset(
    dataset: str = typer.Option(
        "data/GivenWhenThen.json",
        "--dataset", "-d",
        help="Caminho para o dataset JSON"
    ),
    language: str = typer.Option(
        None,
        "--language", "-l",
        help="Filtrar por linguagem"
    ),
    limit: int = typer.Option(
        20,
        "--limit",
        help="Número máximo de exemplos a mostrar"
    ),
):
    """
    📋 Lista exemplos disponíveis no dataset
    """
    from src.services.dataset_loader import DatasetLoader
    
    loader = DatasetLoader(dataset)
    dataset_obj = loader.load()
    
    examples = dataset_obj.examples
    if language:
        examples = [ex for ex in examples if ex.language.lower() == language.lower()]
    
    # Mostra estatísticas gerais
    console.print(f"\n📊 Estatísticas do dataset:")
    console.print(f"   Total de exemplos: {len(examples)}")
    
    # Conta por linguagem
    lang_count = {}
    for ex in examples:
        lang_count[ex.language] = lang_count.get(ex.language, 0) + 1
    
    console.print(f"   Por linguagem:")
    for lang, count in sorted(lang_count.items()):
        console.print(f"      • {lang}: {count}")
    
    # Tabela de exemplos
    table = Table(title=f"\nPrimeiros {min(limit, len(examples))} exemplos")
    table.add_column("Índice", style="cyan", justify="right", width=8)
    table.add_column("Repositório", style="green", width=35)
    table.add_column("Lang", style="yellow", width=10)
    table.add_column("Feature File", style="blue")
    
    for i, ex in enumerate(examples[:limit]):
        repo_short = ex.repository[:32] + "..." if len(ex.repository) > 35 else ex.repository
        file_short = ex.feature_file.split('/')[-1]
        
        table.add_row(
            str(i),
            repo_short,
            ex.language,
            file_short
        )
    
    console.print(table)
    
    if len(examples) > limit:
        console.print(f"\n... e mais {len(examples) - limit} exemplos")


@app.command()
def info():
    """
    ℹ️ Mostra informações sobre o BrinAI
    """
    info_text = """
    🥒 [bold green]BrinAI POC[/bold green]
    
    Gerador de Step Definitions usando IA (Ollama)
    
    [bold]Características:[/bold]
    ✅ Geração direta com LLM (sem agentes complexos)
    ✅ Dataset de saída em JSON com todos os resultados
    ✅ Suporte multi-linguagem (JS, Java, Ruby, TypeScript)
    ✅ Análise de padrões e parametrização automática
    ✅ Uso de system code como contexto
    
    [bold]Stack:[/bold]
    • LangChain (LLM)
    • Ollama (LLM local)
    • Typer + Rich (CLI)
    
    [bold]Uso Básico:[/bold]
    1. brinai setup
    2. brinai list-dataset
    3. brinai batch --max 10
    
    [bold]Exemplo Completo:[/bold]
    brinai batch \\
      --dataset data/input.json \\
      --output-dataset output/results.json \\
      --language typescript \\
      --max 100
    """
    console.print(info_text)


if __name__ == "__main__":
    app()