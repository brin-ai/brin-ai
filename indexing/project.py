"""Indexador de projeto Python/Cucumber."""
from pathlib import Path
from typing import Dict, Any
from rich.console import Console

from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.redis_client import get_redis_client
from src.embeddings_client import get_embeddings_client

console = Console()


class ProjectIndexer:
    """Indexa arquivos do projeto."""
    
    def __init__(self, project_path: str):
        self.project_path = Path(project_path)
        self.redis = get_redis_client()
        self.embeddings = get_embeddings_client()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150
        )
        self.extensions = [".py", ".feature", ".md"]
        console.print(f"[dim]📂 Project path: {self.project_path}[/dim]")
    
    def index(self, index_name: str) -> Dict[str, Any]:
        """Indexa o projeto."""
        console.print(f"\n[bold cyan]📁 Coletando arquivos do projeto...[/bold cyan]")
        
        documents = []
        file_stats = {ext: 0 for ext in self.extensions}
        
        for ext in self.extensions:
            files = list(self.project_path.rglob(f"*{ext}"))
            file_stats[ext] = len(files)
            
            for file_path in files:
                if self._should_skip(file_path):
                    continue
                
                try:
                    content = file_path.read_text()
                    chunks = self.splitter.split_text(content)
                    
                    for i, chunk in enumerate(chunks):
                        documents.append({
                            "content": chunk,
                            "source": str(file_path.relative_to(self.project_path)),
                            "type": "project",
                            "metadata": {
                                "file_type": ext,
                                "chunk": i,
                                "total_chunks": len(chunks),
                            }
                        })
                except Exception as e:
                    console.print(f"[yellow]⚠[/yellow] [dim]Erro ao ler {file_path.name}: {e}[/dim]")
                    continue
        
        console.print(f"[green]✓[/green] {len(documents)} chunks coletados")
        for ext, count in file_stats.items():
            if count > 0:
                console.print(f"  [dim]• Arquivos {ext}: {count}[/dim]")
        
        # Embeddings
        console.print(f"\n[bold cyan]🧠 Gerando embeddings...[/bold cyan]")
        texts = [doc["content"] for doc in documents]
        embeddings = self.embeddings.embed_documents(texts, verbose=True)
        
        # Indexa
        console.print(f"\n[bold cyan]💾 Indexando no Redis...[/bold cyan]")
        self.redis.add_documents(index_name, documents, embeddings)
        
        redis_count = self.redis.count(index_name)
        console.print(f"[green]✓[/green] {redis_count} documentos indexados")
        
        return {
            "status": "completed",
            "doc_count": len(documents),
            "index": index_name,
            "file_stats": file_stats,
        }
    
    def _should_skip(self, path: Path) -> bool:
        """Verifica se deve pular arquivo."""
        exclude = ["__pycache__", ".git", "venv", "node_modules", ".pytest_cache"]
        return any(part in path.parts for part in exclude)