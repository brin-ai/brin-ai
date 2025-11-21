"""Indexador do dataset de exemplos BDD."""
import json
from pathlib import Path
from typing import Dict, Any
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.redis_client import get_redis_client
from src.embeddings_client import get_embeddings_client

console = Console()

class DatasetIndexer:
    """Indexa o dataset de casos reais BDD."""

    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)
        self.redis = get_redis_client()
        self.embeddings = get_embeddings_client()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        console.print(f"[dim]📂 Dataset path: {self.dataset_path}[/dim]")

    def index(self, index_name: str) -> Dict[str, Any]:
        """Indexa o dataset com logs detalhados."""
        console.print(f"\n[bold cyan]🔍 Carregando dataset...[/bold cyan]")

        # 1. Carregar dataset
        with open(self.dataset_path) as f:
            dataset = json.load(f)

        entries = dataset.get("entries", [])
        console.print(
            f"[green]✓[/green] {len(entries)} entradas encontradas no dataset")

        # 2. Processar entradas
        console.print(f"\n[bold cyan]📊 Processando entradas...[/bold cyan]")

        documents = []
        stats = {
            "total_entries": len(entries),
            "entries_with_features": 0,
            "entries_with_steps": 0,
            "entries_with_system_code": 0,
            "total_chunks": 0,
            "repositories": set(),
            "frameworks": set(),
        }

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console
        ) as progress:
            task = progress.add_task(
                "[cyan]Processando...", total=len(entries))

            for entry in entries:
                repo = entry.get('repository', 'unknown')
                framework = entry.get('framework', 'behave')

                stats["repositories"].add(repo)
                stats["frameworks"].add(framework)

                # Combina feature + steps + system code
                content_parts = []

                # Header
                content_parts.append(f"# Repository: {repo}")
                content_parts.append(f"# Framework: {framework}")
                content_parts.append("")

                # Feature
                if entry.get('feature_content'):
                    stats["entries_with_features"] += 1
                    content_parts.append("## Feature")
                    content_parts.append(entry['feature_content'])
                    content_parts.append("")

                # Steps
                if entry.get('step_definitions_content'):
                    stats["entries_with_steps"] += 1
                    content_parts.append("## Steps")
                    content_parts.append(entry['step_definitions_content'])
                    content_parts.append("")

                # System code files
                system_files = entry.get('system_code_files', [])
                if system_files:
                    stats["entries_with_system_code"] += 1
                    for code_file in system_files:
                        content_parts.append(
                            f"## {code_file.get('name', 'file')}")
                        content_parts.append(code_file.get('content', ''))
                        content_parts.append("")

                content = '\n'.join(content_parts)

                # Chunking
                chunks = self.splitter.split_text(content)
                stats["total_chunks"] += len(chunks)

                for i, chunk in enumerate(chunks):
                    documents.append({
                        "content": chunk,
                        "source": f"dataset:{repo}",
                        "type": "dataset",
                        "metadata": {
                            "repository": repo,
                            "feature_file": entry.get("feature_file"),
                            "framework": framework,
                            "chunk": i,
                            "total_chunks": len(chunks),
                            "has_feature": bool(entry.get('feature_content')),
                            "has_steps": bool(entry.get('step_definitions_content')),
                            "has_system_code": bool(system_files),
                        }
                    })

                progress.update(task, advance=1)

        console.print(f"[green]✓[/green] Processamento concluído")
        console.print(
            f"  [dim]• Entries com features: {stats['entries_with_features']}[/dim]")
        console.print(
            f"  [dim]• Entries com steps: {stats['entries_with_steps']}[/dim]")
        console.print(
            f"  [dim]• Entries com system code: {stats['entries_with_system_code']}[/dim]")
        console.print(
            f"  [dim]• Total de chunks: {stats['total_chunks']:,}[/dim]")
        console.print(
            f"  [dim]• Repositórios únicos: {len(stats['repositories'])}[/dim]")
        console.print(
            f"  [dim]• Frameworks: {', '.join(stats['frameworks'])}[/dim]")

        # 3. Gerar embeddings (agora com progress interno)
        texts = [doc["content"] for doc in documents]
        embeddings = self.embeddings.embed_documents(
            texts, verbose=True, batch_size=50)

        # Dimensão do vetor
        if embeddings:
            dim = len(embeddings[0])
            console.print(f"  [dim]• Dimensão do vetor: {dim}[/dim]")

        # 4. Indexar no Redis
        console.print(f"\n[bold cyan]💾 Indexando no Redis...[/bold cyan]")

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task(
                f"[cyan]Salvando em '{index_name}'...", total=None)
            self.redis.add_documents(index_name, documents, embeddings)
            progress.update(task, completed=100)

        console.print(f"[green]✓[/green] Indexação concluída no Redis")

        # Verificar quantidade no Redis
        redis_count = self.redis.count(index_name)
        console.print(f"  [dim]• Documentos no Redis: {redis_count:,}[/dim]")

        # Stats de embeddings
        self.embeddings.print_stats()

        return {
            "status": "completed",
            "entries": len(entries),
            "doc_count": len(documents),
            "index": index_name,
            "stats": {
                "entries_with_features": stats["entries_with_features"],
                "entries_with_steps": stats["entries_with_steps"],
                "entries_with_system_code": stats["entries_with_system_code"],
                "repositories": len(stats["repositories"]),
                "frameworks": list(stats["frameworks"]),
                "redis_count": redis_count,
            }
        }
