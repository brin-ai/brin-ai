"""
RAG System for BrinAI - Retrieval-Augmented Generation

Baseado em:
- Lewis et al. (2020) - "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
- LangChain best practices for chunking and retrieval
- Redis Stack para vector storage eficiente

Arquitetura:
1. Dataset Loader: Carrega RAGDataset.jsonl
2. Chunking Strategy: Divide código em chunks semânticos
3. Embeddings: sentence-transformers (all-MiniLM-L6-v2)
4. Vector Store: Redis Stack com RediSearch
5. Retriever: Semantic search com top-k retrieval
6. Context Builder: Constrói contexto enriquecido para LLM
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.utils.logger import log


# ═══════════════════════════════════════════════════════════════════════════
# Data Classes
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class CodeChunk:
    """
    Um chunk de código semântico para RAG.
    
    Attributes:
        content: Conteúdo do chunk
        language: Linguagem (ruby, nodejs, java)
        chunk_type: Tipo do chunk (feature, step_definition, system_code)
        repository: Nome do repositório de origem
        file_path: Path do arquivo de origem
        
        # Feature context (for step_definition chunks)
        feature_name: Nome do feature BDD
        scenario_name: Nome do scenario BDD
        feature_text: Texto completo do feature (para semantic search)
        domain: Domínio do step (ui/api/db/cli/general)
        
        metadata: Metadados adicionais
        embedding: Embedding vetorial (opcional)
    """
    content: str
    language: str
    chunk_type: str
    repository: str
    file_path: str
    
    # Feature-aware fields (Phase 1 improvement)
    feature_name: Optional[str] = None
    scenario_name: Optional[str] = None
    feature_text: Optional[str] = None
    domain: Optional[str] = None
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Converte para dict (para serialização)."""
        d = {
            "content": self.content,
            "language": self.language,
            "chunk_type": self.chunk_type,
            "repository": self.repository,
            "file_path": self.file_path,
            "feature_name": self.feature_name,
            "scenario_name": self.scenario_name,
            "feature_text": self.feature_text,
            "domain": self.domain,
            "metadata": self.metadata,
        }
        if self.embedding is not None:
            d["embedding"] = self.embedding.tolist()
        return d
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> CodeChunk:
        """Cria CodeChunk a partir de dict."""
        embedding = None
        if "embedding" in d and d["embedding"]:
            embedding = np.array(d["embedding"], dtype=np.float32)
        
        return cls(
            content=d["content"],
            language=d["language"],
            chunk_type=d["chunk_type"],
            repository=d["repository"],
            file_path=d["file_path"],
            feature_name=d.get("feature_name"),
            scenario_name=d.get("scenario_name"),
            feature_text=d.get("feature_text"),
            domain=d.get("domain"),
            metadata=d.get("metadata", {}),
            embedding=embedding,
        )
    
    def get_id(self) -> str:
        """Gera ID único para o chunk."""
        content_hash = hashlib.md5(self.content.encode()).hexdigest()[:8]
        return f"{self.repository}:{self.chunk_type}:{content_hash}"


@dataclass
class RetrievalResult:
    """
    Resultado de uma busca RAG.
    
    Attributes:
        chunks: Lista de chunks recuperados
        scores: Scores de similaridade
        query: Query original
        total_retrieved: Total de chunks recuperados
    """
    chunks: List[CodeChunk]
    scores: List[float]
    query: str
    total_retrieved: int
    
    def get_top_k(self, k: int = 5) -> List[Tuple[CodeChunk, float]]:
        """Retorna top-k resultados."""
        return list(zip(self.chunks[:k], self.scores[:k]))
    
    def to_context_string(self, max_chunks: int = 5, max_chars: int = 4000) -> str:
        """
        Converte resultados em string de contexto para LLM.
        
        Args:
            max_chunks: Máximo de chunks a incluir
            max_chars: Máximo de caracteres total
            
        Returns:
            String formatada para contexto do LLM
        """
        if not self.chunks:
            return ""
        
        context_parts = [
            "# Exemplos Similares Recuperados (RAG):\n",
            "# Use estes exemplos como referência para gerar código de qualidade.\n\n"
        ]
        
        total_chars = sum(len(p) for p in context_parts)
        
        for i, (chunk, score) in enumerate(self.get_top_k(max_chunks)):
            if total_chars >= max_chars:
                break
            
            chunk_header = f"\n## Exemplo {i+1} (similaridade: {score:.2f}) - {chunk.repository}\n"
            chunk_content = f"```{self._get_file_extension(chunk.language)}\n{chunk.content}\n```\n"
            
            chunk_str = chunk_header + chunk_content
            
            if total_chars + len(chunk_str) > max_chars:
                break
            
            context_parts.append(chunk_str)
            total_chars += len(chunk_str)
        
        return "".join(context_parts)
    
    @staticmethod
    def _get_file_extension(language: str) -> str:
        """Mapeia linguagem para extensão de arquivo."""
        mapping = {
            "ruby": "ruby",
            "nodejs": "typescript",
            "java": "java",
        }
        return mapping.get(language, language)


# ═══════════════════════════════════════════════════════════════════════════
# Dataset Loader
# ═══════════════════════════════════════════════════════════════════════════

class RAGDatasetLoader:
    """
    Carrega e valida RAGDataset.jsonl.
    
    Suporta multi-linguagem (Ruby, Node.js, Java).
    """
    
    def __init__(self, dataset_path: str = "data/RAGDataset.jsonl"):
        self.dataset_path = Path(dataset_path)
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"RAG dataset não encontrado: {dataset_path}")
    
    def load(self, languages: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Carrega dataset, opcionalmente filtrando por linguagens.
        
        Args:
            languages: Lista de linguagens a carregar (None = todas)
            
        Returns:
            Lista de entries do dataset
        """
        entries = []
        
        with open(self.dataset_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                try:
                    entry = json.loads(line)
                    
                    # Valida campos obrigatórios
                    required_fields = ["repository", "language", "feature_content", "step_definitions_content"]
                    if not all(field in entry for field in required_fields):
                        log.warning(f"Linha {line_num}: campos obrigatórios faltando, pulando...")
                        continue
                    
                    # Filtra por linguagem se especificado
                    if languages and entry["language"] not in languages:
                        continue
                    
                    entries.append(entry)
                    
                except json.JSONDecodeError as e:
                    log.warning(f"Linha {line_num}: erro ao parsear JSON: {e}")
                    continue
        
        log.info(f"📚 RAG Dataset carregado: {len(entries)} entries")
        if languages:
            log.info(f"   Linguagens: {', '.join(languages)}")
        
        return entries
    
    def get_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas do dataset."""
        entries = self.load()
        
        by_language = {}
        for entry in entries:
            lang = entry["language"]
            by_language[lang] = by_language.get(lang, 0) + 1
        
        return {
            "total_entries": len(entries),
            "by_language": by_language,
            "dataset_path": str(self.dataset_path),
        }


# ═══════════════════════════════════════════════════════════════════════════
# Chunking Strategy
# ═══════════════════════════════════════════════════════════════════════════

class SemanticCodeChunker:
    """
    Estratégia de chunking semântico para código.
    
    Baseado em:
    - RecursiveCharacterTextSplitter (LangChain)
    - Separadores específicos por linguagem
    - Preserva estrutura semântica (métodos, funções, classes)
    
    Referências:
    - Gao et al. (2023) - "Precise Zero-Shot Dense Retrieval without Relevance Labels"
    - Devlin et al. (2019) - BERT paper (chunk size considerations)
    """
    
    # Separadores hierárquicos por linguagem
    LANGUAGE_SEPARATORS = {
        "ruby": [
            "\nclass ",  # Classes
            "\ndef ",    # Métodos
            "\nGiven(",  # Steps Cucumber
            "\nWhen(",
            "\nThen(",
            "\nAnd(",
            "\n\n",      # Parágrafos
            "\n",        # Linhas
            " ",         # Palavras
        ],
        "nodejs": [
            "\nclass ",        # Classes
            "\nfunction ",     # Funções
            "\nconst ",        # Const declarations
            "\nexport ",       # Exports
            "\nimport ",       # Imports
            "\nGiven(",        # Steps Cucumber
            "\nWhen(",
            "\nThen(",
            "\n\n",           # Parágrafos
            "\n",             # Linhas
            " ",              # Palavras
        ],
        "java": [
            "\npublic class ",   # Classes públicas
            "\nclass ",          # Classes
            "\npublic ",         # Métodos públicos
            "\nprivate ",        # Métodos privados
            "\n@Given(",         # Steps Cucumber
            "\n@When(",
            "\n@Then(",
            "\n\n",             # Parágrafos
            "\n",               # Linhas
            " ",                # Palavras
        ],
    }
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        min_chunk_size: int = 50,
    ):
        """
        Args:
            chunk_size: Tamanho alvo do chunk (caracteres)
            chunk_overlap: Overlap entre chunks (caracteres)
            min_chunk_size: Tamanho mínimo para considerar chunk válido
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
    
    def chunk_entry(self, entry: Dict[str, Any]) -> List[CodeChunk]:
        """
        Divide uma entry do dataset em chunks semânticos.
        
        Args:
            entry: Entry do RAGDataset.jsonl
            
        Returns:
            Lista de CodeChunks
        """
        language = entry["language"]
        repository = entry["repository"]
        chunks = []
        
        # Chunk 1: Feature file
        feature_chunks = self._split_text(
            text=entry["feature_content"],
            language=language,
        )
        for content in feature_chunks:
            if len(content.strip()) < self.min_chunk_size:
                continue
            
            chunks.append(CodeChunk(
                content=content.strip(),
                language=language,
                chunk_type="feature",
                repository=repository,
                file_path=entry.get("feature_file", "unknown.feature"),
                metadata={"original_entry": repository},
            ))
        
        # Chunk 2: Step definitions
        # Pareia cada step definition com o feature/cenário que ele atende, para o
        # RAG entregar o par (Gherkin ↔ código) ao gerador — ver RAGContextBuilder.
        feature_text = (entry.get("feature_content") or "").strip() or None
        feature_name = self._extract_feature_name(feature_text) if feature_text else None
        step_def_chunks = self._split_text(
            text=entry["step_definitions_content"],
            language=language,
        )
        for content in step_def_chunks:
            if len(content.strip()) < self.min_chunk_size:
                continue

            chunks.append(CodeChunk(
                content=content.strip(),
                language=language,
                chunk_type="step_definition",
                repository=repository,
                file_path=entry.get("step_definitions_file", "unknown"),
                feature_name=feature_name,
                feature_text=feature_text,
                metadata={"original_entry": repository},
            ))
        
        # Chunk 3: System code files
        for sys_file in entry.get("system_code_files", []):
            sys_code_chunks = self._split_text(
                text=sys_file["content"],
                language=language,
            )
            for content in sys_code_chunks:
                if len(content.strip()) < self.min_chunk_size:
                    continue
                
                chunks.append(CodeChunk(
                    content=content.strip(),
                    language=language,
                    chunk_type="system_code",
                    repository=repository,
                    file_path=sys_file.get("path", sys_file.get("name", "unknown")),
                    metadata={
                        "original_entry": repository,
                        "system_file_name": sys_file.get("name", "unknown"),
                    },
                ))
        
        return chunks
    
    @staticmethod
    def _extract_feature_name(feature_text: str) -> Optional[str]:
        """Extrai o nome da Feature (linha `Feature:`) do Gherkin, se houver."""
        for line in (feature_text or "").splitlines():
            stripped = line.strip()
            if stripped.lower().startswith("feature:"):
                return stripped.split(":", 1)[1].strip() or None
        return None

    def _split_text(self, text: str, language: str) -> List[str]:
        """
        Divide texto usando separadores hierárquicos.

        Algoritmo recursivo baseado em LangChain RecursiveCharacterTextSplitter.
        """
        separators = self.LANGUAGE_SEPARATORS.get(language, ["\n\n", "\n", " "])
        return self._recursive_split(text, separators)
    
    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        """Implementação recursiva do split."""
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []
        
        if not separators:
            # Sem separadores: split por tamanho fixo
            return self._split_by_size(text)
        
        # Tenta com primeiro separador
        separator = separators[0]
        remaining_separators = separators[1:]
        
        if separator in text:
            splits = text.split(separator)
            chunks = []
            current_chunk = ""
            
            for i, split in enumerate(splits):
                # Reconstrói o separador (exceto no primeiro)
                if i > 0:
                    split = separator + split
                
                # Se chunk atual + novo split cabe
                if len(current_chunk) + len(split) <= self.chunk_size:
                    current_chunk += split
                else:
                    # Salva chunk atual
                    if current_chunk:
                        chunks.append(current_chunk)
                    
                    # Se split sozinho é maior que chunk_size, recursão
                    if len(split) > self.chunk_size:
                        chunks.extend(self._recursive_split(split, remaining_separators))
                        current_chunk = ""
                    else:
                        current_chunk = split
            
            # Adiciona último chunk
            if current_chunk:
                chunks.append(current_chunk)
            
            return chunks
        else:
            # Separador não encontrado: tenta próximo
            return self._recursive_split(text, remaining_separators)
    
    def _split_by_size(self, text: str) -> List[str]:
        """Split por tamanho fixo (fallback)."""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # Overlap
            if start > 0:
                start -= self.chunk_overlap
            
            chunks.append(text[start:end])
            start = end
        
        return chunks
