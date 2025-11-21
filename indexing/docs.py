"""Indexador de documentação do Cucumber (cucumber.io/docs)."""
import requests
from pathlib import Path
from typing import Dict, Any, List, Set
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.redis_client import get_redis_client
from src.embeddings_client import get_embeddings_client


class CucumberDocsIndexer:
    """Indexa a documentação oficial do Cucumber com crawling automático."""
    
    BASE_URL = "https://cucumber.io/docs"
    
    # URLs conhecidas da documentação (fallback se crawling falhar)
    KNOWN_DOC_URLS = [
        # Introdução e Guias
        "https://cucumber.io/docs/",
        "https://cucumber.io/docs/guides/",
        "https://cucumber.io/docs/guides/overview/",
        "https://cucumber.io/docs/guides/10-minute-tutorial/",
        "https://cucumber.io/docs/guides/browser-automation/",
        "https://cucumber.io/docs/guides/continuous-integration/",
        "https://cucumber.io/docs/guides/anti-patterns/",
        "https://cucumber.io/docs/guides/testable-architecture/",
        "https://cucumber.io/docs/guides/deterministic-builds/",
        
        # BDD
        "https://cucumber.io/docs/bdd/",
        "https://cucumber.io/docs/bdd/overview/",
        "https://cucumber.io/docs/bdd/who-does-what/",
        "https://cucumber.io/docs/bdd/better-gherkin/",
        "https://cucumber.io/docs/bdd/example-mapping/",
        "https://cucumber.io/docs/bdd/discovery-workshop/",
        
        # Gherkin
        "https://cucumber.io/docs/gherkin/",
        "https://cucumber.io/docs/gherkin/reference/",
        "https://cucumber.io/docs/gherkin/step-organization/",
        "https://cucumber.io/docs/gherkin/languages/",
        
        # Cucumber Core
        "https://cucumber.io/docs/cucumber/",
        "https://cucumber.io/docs/cucumber/api/",
        "https://cucumber.io/docs/cucumber/step-definitions/",
        "https://cucumber.io/docs/cucumber/configuration/",
        "https://cucumber.io/docs/cucumber/reporting/",
        "https://cucumber.io/docs/cucumber/cucumber-expressions/",
        "https://cucumber.io/docs/cucumber/environment-variables/",
        "https://cucumber.io/docs/cucumber/checking-assertions/",
        "https://cucumber.io/docs/cucumber/mocking-and-stubbing/",
        "https://cucumber.io/docs/cucumber/state/",
        "https://cucumber.io/docs/cucumber/dry-run/",
        
        # Instalação por linguagem
        "https://cucumber.io/docs/installation/",
        "https://cucumber.io/docs/installation/java/",
        "https://cucumber.io/docs/installation/javascript/",
        "https://cucumber.io/docs/installation/ruby/",
        "https://cucumber.io/docs/installation/kotlin/",
        "https://cucumber.io/docs/installation/scala/",
        "https://cucumber.io/docs/installation/python/",
        
        # Ferramentas
        "https://cucumber.io/docs/tools/",
        "https://cucumber.io/docs/tools/java/",
        "https://cucumber.io/docs/tools/javascript/",
        "https://cucumber.io/docs/tools/ruby/",
        "https://cucumber.io/docs/tools/general/",
        
        # Comunidade e FAQ
        "https://cucumber.io/docs/community/",
        "https://cucumber.io/docs/community/get-in-touch/",
        "https://cucumber.io/docs/community/contributing/",
        "https://cucumber.io/docs/community/contributing-to-documentation/",
        "https://cucumber.io/docs/community/new-contributors/",
        "https://cucumber.io/docs/faq/",
    ]
    
    def __init__(self, cache_dir: str = ".cache/cucumber_docs"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.redis = get_redis_client()
        self.embeddings = get_embeddings_client()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n## ", "\n### ", "\n#### ", "\n\n", "\n", " ", ""]
        )
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (BDD-Agent Documentation Indexer)'
        })
        self.visited_urls: Set[str] = set()
        self.discovered_urls: Set[str] = set()
    
    def _is_valid_doc_url(self, url: str) -> bool:
        """Verifica se URL é válida para documentação."""
        if not url:
            return False
        parsed = urlparse(url)
        # Apenas URLs do cucumber.io/docs
        if parsed.netloc != "cucumber.io":
            return False
        if not parsed.path.startswith("/docs"):
            return False
        # Ignora âncoras e queries
        if parsed.fragment or parsed.query:
            return False
        # Ignora arquivos
        if any(parsed.path.endswith(ext) for ext in ['.png', '.jpg', '.gif', '.pdf', '.zip']):
            return False
        return True
    
    def _normalize_url(self, url: str) -> str:
        """Normaliza URL removendo trailing slash e fragmentos."""
        parsed = urlparse(url)
        path = parsed.path.rstrip('/') + '/'
        return f"{parsed.scheme}://{parsed.netloc}{path}"
    
    def _discover_links(self, html: str, base_url: str) -> Set[str]:
        """Descobre links de documentação na página."""
        soup = BeautifulSoup(html, "html.parser")
        links = set()
        
        for a in soup.find_all("a", href=True):
            href = a["href"]
            # Resolve URLs relativas
            full_url = urljoin(base_url, href)
            normalized = self._normalize_url(full_url)
            
            if self._is_valid_doc_url(normalized):
                links.add(normalized)
        
        return links
    
    def _crawl_docs(self, max_pages: int = 200, use_cache: bool = True) -> List[str]:
        """Faz crawling da documentação descobrindo links automaticamente."""
        print(f"\n🕷️  Iniciando crawling da documentação Cucumber...")
        
        # Começa com URLs conhecidas
        to_visit = set(self._normalize_url(url) for url in self.KNOWN_DOC_URLS)
        all_urls = []
        
        while to_visit and len(all_urls) < max_pages:
            url = to_visit.pop()
            
            if url in self.visited_urls:
                continue
            
            self.visited_urls.add(url)
            
            try:
                content = self._fetch_page(url, use_cache)
                if not content:
                    continue
                
                all_urls.append(url)
                
                # Descobre novos links
                new_links = self._discover_links(content, url)
                new_links -= self.visited_urls
                to_visit.update(new_links)
                
                print(f"  ✓ {url} (+{len(new_links)} links)")
                
                time.sleep(0.2)  # Rate limiting
                
            except Exception as e:
                print(f"  ✗ {url}: {str(e)[:50]}")
                continue
        
        print(f"\n📊 Crawling concluído: {len(all_urls)} páginas descobertas")
        return all_urls
    
    def index(
        self, 
        index_name: str, 
        use_cache: bool = True, 
        max_pages: int = 200,
        crawl: bool = True
    ) -> Dict[str, Any]:
        """
        Indexa a documentação do Cucumber.
        
        Args:
            index_name: Nome do índice Redis
            use_cache: Usar cache local (evita redownload)
            max_pages: Máximo de páginas a indexar
            crawl: Se True, faz crawling. Se False, usa lista conhecida.
        
        Returns:
            Relatório da indexação
        """
        print(f"\n📚 Indexando documentação do Cucumber...")
        print(f"🌐 Base URL: {self.BASE_URL}")
        print(f"🔧 Crawling: {'Ativo' if crawl else 'Desativado'}")
        
        # Obtém lista de URLs
        if crawl:
            doc_urls = self._crawl_docs(max_pages, use_cache)
        else:
            doc_urls = [self._normalize_url(url) for url in self.KNOWN_DOC_URLS]
        
        print(f"\n📄 Processando {len(doc_urls)} páginas...\n")
        
        documents = []
        pages_processed = 0
        pages_skipped = 0
        
        for idx, page_url in enumerate(doc_urls, 1):
            try:
                print(f"  [{idx:3d}/{len(doc_urls)}] {page_url}...", end="")
                
                content = self._fetch_page(page_url, use_cache)
                if not content:
                    pages_skipped += 1
                    print(" ⚠️  Erro no download")
                    continue
                
                # Extrai texto limpo
                text = self._extract_text(content)
                
                if len(text.strip()) < 100:
                    pages_skipped += 1
                    print(" ⏭️  Conteúdo insuficiente")
                    continue
                
                # Extrai título
                title = self._extract_title(content)
                
                # Chunking
                chunks = self.splitter.split_text(text)
                
                for i, chunk in enumerate(chunks):
                    documents.append({
                        "content": chunk,
                        "source": f"cucumber_docs:{page_url}",
                        "type": "docs",
                        "metadata": {
                            "url": page_url,
                            "title": title,
                            "chunk": i,
                            "total_chunks": len(chunks),
                            "doc_type": "cucumber_official",
                        }
                    })
                
                pages_processed += 1
                title_short = title[:35] + "..." if len(title) > 35 else title
                print(f" ✅ {title_short:<40} ({len(chunks):2d} chunks)")
                
            except Exception as e:
                pages_skipped += 1
                print(f" ❌ Erro: {str(e)[:40]}")
                continue
        
        print(f"\n📊 Resumo: {pages_processed} processadas, {pages_skipped} puladas")
        
        if pages_processed == 0:
            print("\n❌ Nenhuma página foi processada com sucesso!")
            return {
                "status": "error",
                "pages": 0,
                "doc_count": 0,
                "index": index_name,
            }
        
        # Gera embeddings em batches
        print(f"\n🔮 Gerando embeddings para {len(documents)} documentos...")
        
        batch_size = 50
        all_embeddings = []
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            texts = [doc["content"] for doc in batch]
            embeddings = self.embeddings.embed_documents(texts)
            all_embeddings.extend(embeddings)
            batch_num = i // batch_size + 1
            total_batches = (len(documents) - 1) // batch_size + 1
            print(f"  Batch {batch_num}/{total_batches}")
        
        # Adiciona ao Redis
        print(f"\n💾 Salvando no Redis (índice: {index_name})...")
        self.redis.add_documents(index_name, documents, all_embeddings)
        
        print(f"✅ Concluído!\n")
        
        return {
            "status": "completed",
            "pages": pages_processed,
            "pages_skipped": pages_skipped,
            "doc_count": len(documents),
            "index": index_name,
            "urls_discovered": len(self.visited_urls),
        }
    
    def _fetch_page(self, url: str, use_cache: bool) -> str:
        """Baixa ou carrega do cache uma página."""
        # Gera nome do cache baseado na URL
        cache_name = re.sub(r'[^\w\-]', '_', url)
        cache_file = self.cache_dir / f"{cache_name}.html"
        
        if use_cache and cache_file.exists():
            return cache_file.read_text(encoding="utf-8")
        
        response = self.session.get(url, timeout=15)
        response.raise_for_status()
        
        cache_file.write_text(response.text, encoding="utf-8")
        
        return response.text
    
    def _extract_title(self, html: str) -> str:
        """Extrai título da página."""
        soup = BeautifulSoup(html, "html.parser")
        
        # Tenta <h1>
        h1 = soup.find("h1")
        if h1:
            title = h1.get_text(strip=True)
            # Remove símbolos de link
            return re.sub(r'[#¶]', '', title).strip()
        
        # Fallback para <title>
        title_tag = soup.find("title")
        if title_tag:
            text = title_tag.get_text(strip=True)
            # Remove sufixos comuns
            text = re.sub(r'\s*\|\s*Cucumber.*$', '', text)
            text = re.sub(r'\s*-\s*Cucumber.*$', '', text)
            return text.strip()
        
        return "Untitled"
    
    def _extract_text(self, html: str) -> str:
        """Extrai texto limpo do HTML."""
        soup = BeautifulSoup(html, "html.parser")
        
        # Remove elementos desnecessários
        for tag in ["script", "style", "nav", "footer", "header", "aside", "form", "button", "svg"]:
            for el in soup(tag):
                el.decompose()
        
        # Remove classes específicas do site
        remove_classes = [
            "navbar", "sidebar", "menu", "toc", "breadcrumb",
            "pagination", "footer", "edit-page", "github-link",
            "headerlink", "anchor-link"
        ]
        for cls in remove_classes:
            for el in soup.find_all(class_=re.compile(cls, re.I)):
                el.decompose()
        
        # Pega o conteúdo principal
        main_content = (
            soup.find("main") or
            soup.find("article") or
            soup.find("div", {"class": re.compile(r"content|markdown|docs", re.I)}) or
            soup.find("div", {"role": "main"}) or
            soup.body
        )
        
        if not main_content:
            return ""
        
        # Preserva blocos de código
        for code in main_content.find_all(['pre', 'code']):
            code.string = f"\n```\n{code.get_text()}\n```\n"
        
        # Extrai texto
        text = main_content.get_text(separator="\n", strip=True)
        
        # Limpa
        lines = []
        prev_empty = False
        
        for line in text.split("\n"):
            line = line.strip()
            
            # Remove símbolos de navegação
            if line in ["¶", "»", "«", "▲", "▼", "#", "Edit", "Edit this page"]:
                continue
            
            # Remove linhas muito curtas que parecem navegação
            if len(line) < 3 and not line.isalnum():
                continue
            
            if not line:
                if not prev_empty:
                    lines.append("")
                    prev_empty = True
            else:
                lines.append(line)
                prev_empty = False
        
        return "\n".join(lines)


def get_cucumber_docs_indexer() -> CucumberDocsIndexer:
    """Retorna indexador de docs."""
    return CucumberDocsIndexer()