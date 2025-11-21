"""Cliente de embeddings com logs e métricas."""
import time
import numpy as np
from typing import List, Optional
from rich.console import Console
from rich.progress import (
    Progress, 
    SpinnerColumn, 
    TextColumn, 
    BarColumn, 
    TaskProgressColumn,
    TimeRemainingColumn,
    TimeElapsedColumn
)

from langchain_ollama import OllamaEmbeddings
from src.config import get_config

console = Console()


class EmbeddingsClient:
    """Cliente de embeddings com monitoramento."""
    
    def __init__(self):
        config = get_config()
        self.config = config.ollama
        self._embeddings: Optional[OllamaEmbeddings] = None
        self.stats = {
            "total_calls": 0,
            "total_documents": 0,
            "total_queries": 0,
            "total_time": 0.0,
        }
        
        console.print(f"[dim]🧠 Embedding model: {self.config.embedding_model}[/dim]")
        console.print(f"[dim]📍 Ollama URL: {self.config.base_url}[/dim]")
    
    def get_embeddings(self) -> OllamaEmbeddings:
        """Retorna embeddings (singleton)."""
        if self._embeddings is None:
            console.print(f"[dim]⚡ Inicializando OllamaEmbeddings...[/dim]")
            self._embeddings = OllamaEmbeddings(
                base_url=self.config.base_url,
                model=self.config.embedding_model,
            )
            console.print(f"[green]✓[/green] [dim]OllamaEmbeddings pronto[/dim]")
        return self._embeddings
    
    def embed_documents(
        self, 
        texts: List[str], 
        verbose: bool = True,
        batch_size: int = 100
    ) -> List[np.ndarray]:
        """
        Gera embeddings de múltiplos textos com progresso.
        
        Args:
            texts: Lista de textos
            verbose: Mostrar logs detalhados
            batch_size: Tamanho do batch para processar
        
        Returns:
            Lista de embeddings como numpy arrays
        """
        if not texts:
            return []
        
        total_docs = len(texts)
        start_time = time.time()
        
        if verbose:
            console.print(
                f"[bold cyan]🧠 Gerando embeddings para {total_docs:,} documento(s)...[/bold cyan]"
            )
        
        try:
            embeddings_model = self.get_embeddings()
            all_embeddings = []
            
            # Processar em batches com progress bar
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                TextColumn("•"),
                TimeElapsedColumn(),
                TextColumn("•"),
                TimeRemainingColumn(),
                console=console
            ) as progress:
                task = progress.add_task(
                    "[cyan]Gerando embeddings...", 
                    total=total_docs
                )
                
                for i in range(0, total_docs, batch_size):
                    batch = texts[i:i + batch_size]
                    batch_start = time.time()
                    
                    # Gera embeddings do batch
                    batch_embeddings = embeddings_model.embed_documents(batch)
                    all_embeddings.extend(batch_embeddings)
                    
                    batch_time = time.time() - batch_start
                    docs_per_sec = len(batch) / batch_time if batch_time > 0 else 0
                    
                    # Atualiza progress
                    progress.update(
                        task, 
                        advance=len(batch),
                        description=f"[cyan]Gerando embeddings... ({docs_per_sec:.1f} docs/s)"
                    )
            
            elapsed = time.time() - start_time
            
            # Stats
            self.stats["total_calls"] += 1
            self.stats["total_documents"] += total_docs
            self.stats["total_time"] += elapsed
            
            if verbose:
                avg_per_doc = elapsed / total_docs
                docs_per_sec = total_docs / elapsed
                console.print(
                    f"[green]✓[/green] [bold]{total_docs:,} embeddings gerados[/bold] em "
                    f"[cyan]{elapsed:.2f}s[/cyan] "
                    f"([dim]{docs_per_sec:.1f} docs/s, {avg_per_doc*1000:.1f}ms/doc[/dim])"
                )
            
            return [np.array(emb, dtype=np.float32) for emb in all_embeddings]
            
        except Exception as e:
            console.print(f"[red]❌ Erro ao gerar embeddings: {e}[/red]")
            raise
    
    def embed_query(self, text: str, verbose: bool = False) -> np.ndarray:
        """
        Gera embedding de uma query.
        
        Args:
            text: Texto da query
            verbose: Mostrar logs detalhados
        
        Returns:
            Embedding como numpy array
        """
        start_time = time.time()
        
        if verbose:
            console.print(f"[dim]🔍 Gerando embedding para query: '{text[:50]}...'[/dim]")
        
        try:
            embeddings_model = self.get_embeddings()
            embedding = embeddings_model.embed_query(text)
            
            elapsed = time.time() - start_time
            
            # Stats
            self.stats["total_calls"] += 1
            self.stats["total_queries"] += 1
            self.stats["total_time"] += elapsed
            
            if verbose:
                console.print(f"[green]✓[/green] [dim]Query embedding em {elapsed*1000:.0f}ms[/dim]")
            
            return np.array(embedding, dtype=np.float32)
            
        except Exception as e:
            console.print(f"[red]❌ Erro ao gerar embedding: {e}[/red]")
            raise
    
    def get_stats(self) -> dict:
        """Retorna estatísticas de uso."""
        avg_time = (
            self.stats["total_time"] / self.stats["total_calls"]
            if self.stats["total_calls"] > 0
            else 0
        )
        
        return {
            **self.stats,
            "avg_time_per_call": avg_time,
        }
    
    def print_stats(self):
        """Imprime estatísticas formatadas."""
        stats = self.get_stats()
        
        console.print("\n[bold cyan]📊 Estatísticas de Embeddings[/bold cyan]")
        console.print(f"  • Total de chamadas: [bold]{stats['total_calls']}[/bold]")
        console.print(f"  • Documentos processados: [bold]{stats['total_documents']:,}[/bold]")
        console.print(f"  • Queries processadas: [bold]{stats['total_queries']:,}[/bold]")
        console.print(f"  • Tempo total: [cyan]{stats['total_time']:.2f}s[/cyan]")
        console.print(f"  • Tempo médio/chamada: [dim]{stats['avg_time_per_call']:.3f}s[/dim]")
        
        if stats['total_documents'] > 0:
            avg_per_doc = stats['total_time'] / stats['total_documents']
            console.print(f"  • Tempo médio/documento: [dim]{avg_per_doc*1000:.1f}ms[/dim]")
        
        console.print()


# Singleton
_embeddings_client: Optional[EmbeddingsClient] = None


def get_embeddings_client() -> EmbeddingsClient:
    """Retorna cliente de embeddings (singleton)."""
    global _embeddings_client
    if _embeddings_client is None:
        _embeddings_client = EmbeddingsClient()
    return _embeddings_client