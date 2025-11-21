"""CLI principal do BDD Agent."""

import sys

import typer
from rich.console import Console
from rich.panel import Panel

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
    
from commands.setup import setup_command

app = typer.Typer(
    name="bdd-agent",
    help="🤖 BDD Agent - Geração automática de testes BDD com IA",
    add_completion=False
)

console = Console()

@app.command()
def setup(
    dataset_path: str = typer.Option("./dataset/GivenWhenThen.json"),
    skip_dataset: bool = typer.Option(False, "--skip-dataset"),
    docs: bool = typer.Option(True, "--docs/--no-docs"),
    cache: bool = typer.Option(True, "--cache/--no-cache"),
    max_pages: int = typer.Option(100, "--max-pages"),
    force: bool = typer.Option(False, "--force", "-f")
):
    """🔧 Setup inicial (indexa dataset + documentação Cucumber)."""
    setup_command(dataset_path, skip_dataset, docs, cache, max_pages, force)


@app.command()
def version():
    """📋 Versão do sistema."""
    console.print(Panel.fit(
        "[bold blue]BDD Agent v5.0[/bold blue]\n"
        "FastMCP 2.0 + React Agents + RAG\n"
        "Author: lucianobajr\n\n"
        "[dim]Refatoração com create_agent + Cucumber Docs[/dim]",
        border_style="blue"
    ))

if __name__ == "__main__":
    app()
