"""Gerenciador de indexação com controle de estado."""
import json
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
from rich.console import Console

from src.config import get_config
from src.redis_client import get_redis_client
from indexing.dataset import DatasetIndexer
from indexing.project import ProjectIndexer
from indexing.docs import CucumberDocsIndexer

console = Console()


class IndexingManager:
    """Gerencia indexação com estado persistente."""
    
    def __init__(self):
        config = get_config()
        self.state_file = Path(config.mcp.indexing.get("state_file", ".mcp_state.json"))
        self.redis = get_redis_client()
        self.state = self._load_state()
        console.print(f"[dim]📄 State file: {self.state_file}[/dim]")
        console.print(f"[dim]🔌 Redis DB: {self.redis.database}, Prefix: {self.redis.APP_KEY_PREFIX}[/dim]")
    
    def _load_state(self) -> Dict[str, Any]:
        """Carrega estado da indexação."""
        if not self.state_file.exists():
            console.print(f"[yellow]⚠[/yellow] [dim]State file não encontrado, criando novo[/dim]")
            return {"indexes": {}, "version": "2.0"}
        
        with open(self.state_file) as f:
            state = json.load(f)
        
        console.print(f"[dim]📊 State carregado: {len(state.get('indexes', {}))} índice(s)[/dim]")
        return state
    
    def _save_state(self):
        """Salva estado."""
        self.state["last_updated"] = datetime.now().isoformat()
        with open(self.state_file, "w") as f:
            json.dump(self.state, f, indent=2)
        console.print(f"[dim]💾 State salvo: {self.state_file}[/dim]")
    
    def _get_index_hash(self, index_name: str, source_path: Optional[str] = None) -> str:
        """Calcula hash do índice para detectar mudanças."""
        if not source_path:
            return ""
        
        path = Path(source_path)
        if not path.exists():
            console.print(f"[yellow]⚠[/yellow] [dim]Path não existe: {source_path}[/dim]")
            return ""
        
        # Hash baseado em arquivos e timestamps
        if path.is_file():
            with open(path, "rb") as f:
                file_hash = hashlib.md5(f.read()).hexdigest()
            console.print(f"[dim]🔑 Hash calculado para arquivo: {file_hash[:8]}...[/dim]")
            return file_hash
        
        # Diretório: hash de todos os arquivos
        all_files = list(path.rglob("*"))
        content = "".join(str(f.stat().st_mtime) for f in all_files if f.is_file())
        dir_hash = hashlib.md5(content.encode()).hexdigest()
        console.print(f"[dim]🔑 Hash calculado para diretório ({len(all_files)} arquivos): {dir_hash[:8]}...[/dim]")
        return dir_hash
    
    def needs_indexing(self, index_name: str, source_path: Optional[str] = None) -> bool:
        """Verifica se índice precisa ser (re)indexado."""
        console.print(f"\n[bold]🔍 Verificando necessidade de indexação: {index_name}[/bold]")
        
        # 1. Índice não existe no Redis
        redis_count = self.redis.count(index_name)
        console.print(f"  [dim]• Redis count: {redis_count}[/dim]")
        
        if redis_count == 0:
            console.print(f"  [yellow]→[/yellow] Precisa indexar: índice vazio no Redis")
            return True
        
        # 2. Não tem hash salvo (primeira vez)
        if index_name not in self.state["indexes"]:
            console.print(f"  [yellow]→[/yellow] Precisa indexar: sem estado salvo")
            return True
        
        # 3. Hash mudou
        if source_path:
            current_hash = self._get_index_hash(index_name, source_path)
            saved_hash = self.state["indexes"][index_name].get("hash", "")
            console.print(f"  [dim]• Hash atual: {current_hash[:8]}...[/dim]")
            console.print(f"  [dim]• Hash salvo: {saved_hash[:8]}...[/dim]")
            
            if current_hash != saved_hash:
                console.print(f"  [yellow]→[/yellow] Precisa indexar: hash diferente")
                return True
        
        console.print(f"  [green]→[/green] Não precisa indexar: já está atualizado")
        return False
    
    def index_dataset(self, dataset_path: str, force: bool = False) -> Dict[str, Any]:
        """Indexa o dataset de exemplos BDD."""
        config = get_config()
        index_name = config.redis.indexes["dataset"]
        
        console.print(f"\n[bold magenta]{'='*70}[/bold magenta]")
        console.print(f"[bold magenta]📚 INDEXAÇÃO DO DATASET[/bold magenta]")
        console.print(f"[bold magenta]{'='*70}[/bold magenta]")
        console.print(f"[dim]Índice: {index_name}[/dim]")
        console.print(f"[dim]Dataset: {dataset_path}[/dim]")
        console.print(f"[dim]Force: {force}[/dim]\n")
        
        if not force and not self.needs_indexing(index_name, dataset_path):
            last_indexed = self.state["indexes"][index_name].get("indexed_at", "unknown")
            doc_count = self.state["indexes"][index_name].get("doc_count", 0)
            
            console.print(f"\n[yellow]⭐ Indexação pulada[/yellow]")
            console.print(f"  [dim]• Última indexação: {last_indexed}[/dim]")
            console.print(f"  [dim]• Documentos: {doc_count}[/dim]")
            console.print(f"  [dim]• Use --force para reindexar[/dim]\n")
            
            return {
                "status": "skipped",
                "reason": "already_indexed",
                "index": index_name,
                "doc_count": doc_count,
                "last_indexed": last_indexed,
            }
        
        # Indexa
        indexer = DatasetIndexer(dataset_path)
        report = indexer.index(index_name)
        
        # Salva estado
        self.state["indexes"][index_name] = {
            "indexed_at": datetime.now().isoformat(),
            "hash": self._get_index_hash(index_name, dataset_path),
            "doc_count": report["doc_count"],
            "source": dataset_path,
            "stats": report.get("stats", {}),
            "type": "dataset",
        }
        self._save_state()
        
        console.print(f"\n[bold green]{'='*70}[/bold green]")
        console.print(f"[bold green]✅ INDEXAÇÃO CONCLUÍDA COM SUCESSO[/bold green]")
        console.print(f"[bold green]{'='*70}[/bold green]\n")
        
        return report
    
    def index_cucumber_docs(
        self, 
        force: bool = False, 
        use_cache: bool = True,
        max_pages: int = 200,
        crawl: bool = True
    ) -> Dict[str, Any]:
        """
        Indexa a documentação oficial do Cucumber.
        
        Args:
            force: Forçar reindexação
            use_cache: Usar cache local dos HTMLs
            max_pages: Máximo de páginas a indexar
            crawl: Se True, faz crawling automático. Se False, usa lista conhecida.
        
        Returns:
            Relatório da indexação
        """
        config = get_config()
        index_name = config.redis.indexes.get("docs", "cucumber_docs")
        
        console.print(f"\n[bold cyan]{'='*70}[/bold cyan]")
        console.print(f"[bold cyan]🥒 INDEXAÇÃO DA DOCUMENTAÇÃO CUCUMBER[/bold cyan]")
        console.print(f"[bold cyan]{'='*70}[/bold cyan]")
        console.print(f"[dim]Índice: {index_name}[/dim]")
        console.print(f"[dim]Crawling: {'Ativo' if crawl else 'Desativado'}[/dim]")
        console.print(f"[dim]Max páginas: {max_pages}[/dim]")
        console.print(f"[dim]Cache: {'Ativo' if use_cache else 'Desativado'}[/dim]")
        console.print(f"[dim]Force: {force}[/dim]\n")
        
        # Verifica se precisa indexar (usa timestamp ao invés de hash)
        if not force:
            if index_name in self.state["indexes"]:
                indexed_at = self.state["indexes"][index_name].get("indexed_at")
                if indexed_at:
                    indexed_date = datetime.fromisoformat(indexed_at)
                    days_since = (datetime.now() - indexed_date).days
                    
                    # Re-indexa a cada 7 dias automaticamente
                    if days_since < 7:
                        doc_count = self.state["indexes"][index_name].get("doc_count", 0)
                        pages = self.state["indexes"][index_name].get("pages", 0)
                        
                        console.print(f"\n[yellow]⭐ Indexação pulada[/yellow]")
                        console.print(f"  [dim]• Última indexação: {indexed_at} ({days_since} dias atrás)[/dim]")
                        console.print(f"  [dim]• Documentos: {doc_count}[/dim]")
                        console.print(f"  [dim]• Páginas: {pages}[/dim]")
                        console.print(f"  [dim]• Próxima atualização em {7 - days_since} dias[/dim]")
                        console.print(f"  [dim]• Use --force para reindexar agora[/dim]\n")
                        
                        return {
                            "status": "skipped",
                            "reason": "recently_indexed",
                            "index": index_name,
                            "indexed_at": indexed_at,
                            "doc_count": doc_count,
                            "pages": pages,
                            "days_since_indexing": days_since,
                        }
        
        # Indexa
        indexer = CucumberDocsIndexer()
        report = indexer.index(
            index_name=index_name,
            use_cache=use_cache,
            max_pages=max_pages,
            crawl=crawl
        )
        
        # Salva estado
        self.state["indexes"][index_name] = {
            "indexed_at": datetime.now().isoformat(),
            "doc_count": report["doc_count"],
            "pages": report["pages"],
            "pages_skipped": report.get("pages_skipped", 0),
            "urls_discovered": report.get("urls_discovered", 0),
            "source": "https://cucumber.io/docs",
            "type": "cucumber_docs",
        }
        self._save_state()
        
        console.print(f"\n[bold green]{'='*70}[/bold green]")
        console.print(f"[bold green]✅ DOCUMENTAÇÃO CUCUMBER INDEXADA[/bold green]")
        console.print(f"[bold green]{'='*70}[/bold green]\n")
        
        return report
    
    def index_project(self, project_path: str, project_id: str, force: bool = False) -> Dict[str, Any]:
        """Indexa um projeto específico."""
        config = get_config()
        index_name = config.redis.indexes["project"].format(id=project_id)
        
        console.print(f"\n[bold cyan]{'='*70}[/bold cyan]")
        console.print(f"[bold cyan]🚀 INDEXAÇÃO DO PROJETO[/bold cyan]")
        console.print(f"[bold cyan]{'='*70}[/bold cyan]")
        console.print(f"[dim]Índice: {index_name}[/dim]")
        console.print(f"[dim]Projeto: {project_path}[/dim]")
        console.print(f"[dim]ID: {project_id}[/dim]")
        console.print(f"[dim]Force: {force}[/dim]\n")
        
        if not force and not self.needs_indexing(index_name, project_path):
            last_indexed = self.state["indexes"][index_name].get("indexed_at", "unknown")
            doc_count = self.state["indexes"][index_name].get("doc_count", 0)
            
            console.print(f"\n[yellow]⭐ Indexação pulada[/yellow]")
            console.print(f"  [dim]• Última indexação: {last_indexed}[/dim]")
            console.print(f"  [dim]• Documentos: {doc_count}[/dim]\n")
            
            return {
                "status": "skipped",
                "reason": "already_indexed",
                "index": index_name,
                "doc_count": doc_count,
                "last_indexed": last_indexed,
            }
        
        # Indexa
        indexer = ProjectIndexer(project_path)
        report = indexer.index(index_name)
        
        # Salva estado
        self.state["indexes"][index_name] = {
            "indexed_at": datetime.now().isoformat(),
            "hash": self._get_index_hash(index_name, project_path),
            "doc_count": report["doc_count"],
            "source": project_path,
            "project_id": project_id,
            "type": "project",
        }
        self._save_state()
        
        console.print(f"\n[bold green]{'='*70}[/bold green]")
        console.print(f"[bold green]✅ PROJETO INDEXADO[/bold green]")
        console.print(f"[bold green]{'='*70}[/bold green]\n")
        
        return report
    
    def get_status(self) -> Dict[str, Any]:
        """Retorna status de todos os índices."""
        status = {
            "redis": {
                "database": self.redis.database,
                "prefix": self.redis.APP_KEY_PREFIX,
                "connected": self.redis.ping(),
                "stats": self.redis.get_app_stats(),
            },
            "indexes": {}
        }
        
        for name, info in self.state["indexes"].items():
            status["indexes"][name] = {
                **info,
                "doc_count_redis": self.redis.count(name),
            }
        
        return status
    
    def clear_all(self) -> Dict[str, Any]:
        """
        Remove todos os dados do app no Redis.
        
        ⚠️ Use com cuidado! Remove todos os índices e documentos.
        """
        console.print(f"\n[bold red]{'='*70}[/bold red]")
        console.print(f"[bold red]🗑️  LIMPANDO TODOS OS DADOS[/bold red]")
        console.print(f"[bold red]{'='*70}[/bold red]\n")
        
        deleted = self.redis.clear_all_app_data()
        
        # Limpa state
        self.state["indexes"] = {}
        self._save_state()
        
        console.print(f"\n[yellow]Removidos: {deleted} chaves do Redis[/yellow]")
        console.print(f"[yellow]State resetado[/yellow]\n")
        
        return {
            "status": "cleared",
            "deleted_keys": deleted,
        }


def get_indexing_manager() -> IndexingManager:
    """Retorna gerenciador (singleton)."""
    if not hasattr(get_indexing_manager, "_instance"):
        get_indexing_manager._instance = IndexingManager()
    return get_indexing_manager._instance


def reset_indexing_manager():
    """Reseta o singleton (útil para testes)."""
    if hasattr(get_indexing_manager, "_instance"):
        delattr(get_indexing_manager, "_instance")