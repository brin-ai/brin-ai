"""Comando CLI para setup inicial."""
import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from indexing.manager import get_indexing_manager

console = Console()

def setup_command(
    dataset_path: str = typer.Option("./dataset/GivenWhenThen.json.json"),
    skip_dataset: bool = typer.Option(False, "--skip-dataset"),
    index_docs: bool = typer.Option(True, "--docs/--no-docs"),
    use_cache: bool = typer.Option(True, "--cache/--no-cache"),
    max_pages: int = typer.Option(100, "--max-pages"),
    force: bool = typer.Option(False, "--force", "-f")
):
    """
    🔧 Setup inicial do sistema.
    
    Indexa:
    - Dataset de exemplos BDD (241 casos reais)
    - Documentação oficial do Cucumber (crawler automático)
    
    Flags:
    --skip-dataset: Pula indexação do dataset
    --no-docs: Não indexa documentação
    --force: Força reindexação mesmo se já existir
    --no-cache: Não usa cache (força download)
    --max-pages N: Limite de páginas da documentação (padrão: 100)
    """
    console.print("\n[bold]🔧 Setup do Sistema BDD Agent[/bold]\n")
    
    manager = get_indexing_manager()
    
    # ================================================================
    # 1. INDEXAR DATASET
    # ================================================================
    if not skip_dataset:
        console.print("[bold cyan]📊 DATASET DE EXEMPLOS[/bold cyan]")
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Verificando...", total=None)
            
            report = manager.index_dataset(dataset_path, force=force)
            
            if report["status"] == "skipped":
                progress.update(task, description="⏭️  Já indexado", completed=100)
            else:
                progress.update(task, description="✅ Concluído", completed=100)
        
        if report["status"] == "skipped":
            console.print(f"[yellow]⏭️  Dataset já indexado[/yellow]")
            console.print(f"  [dim]• Última indexação: {report.get('last_indexed', 'N/A')}[/dim]")
            console.print(f"  [dim]• Documentos: {report.get('doc_count', 0)}[/dim]")
            console.print(f"  [dim]• Use --force para reindexar[/dim]")
        else:
            console.print(f"[green]✅ Dataset indexado: {report['doc_count']} documentos[/green]")
            if 'entries' in report:
                console.print(f"  [dim]• Entries processadas: {report['entries']}[/dim]")
        
        console.print()
    else:
        console.print("[dim]⏭️  Dataset pulado (--skip-dataset)[/dim]\n")
    
    # ================================================================
    # 2. INDEXAR DOCUMENTAÇÃO CUCUMBER
    # ================================================================
    if index_docs:
        console.print("[bold cyan]📚 DOCUMENTAÇÃO CUCUMBER[/bold cyan]")
        
        # O crawler mostra seu próprio progresso
        docs_report = manager.index_cucumber_docs(
            force=force, 
            use_cache=use_cache,
            max_pages=max_pages
        )
        
        if docs_report["status"] == "skipped":
            console.print(f"[yellow]⏭️  Documentação já indexada[/yellow]")
            console.print(f"  [dim]• Última indexação: {docs_report.get('indexed_at', 'N/A')}[/dim]")
            console.print(f"  [dim]• Páginas: {docs_report.get('pages', 0)}[/dim]")
            console.print(f"  [dim]• Documentos: {docs_report.get('doc_count', 0)}[/dim]")
            console.print(f"  [dim]• Use --force para reindexar[/dim]")
        else:
            console.print(f"[green]✅ Docs indexadas: {docs_report['pages']} páginas, {docs_report['doc_count']} documentos[/green]")
    else:
        console.print("[dim]⏭️  Documentação não indexada (--no-docs)[/dim]")
    
    console.print()
    console.print("[bold green]🎉 Setup concluído![/bold green]")
    console.print("\n[dim]Próximos passos:[/dim]")
    console.print("[dim]  • Ver status: bdd-agent status[/dim]")
    console.print("[dim]  • Gerar teste: bdd-agent generate 'seu requisito'[/dim]\n")