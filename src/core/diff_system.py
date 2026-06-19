"""
Sistema de Diffs para aplicação cirúrgica de correções.

Fornece classes para representar mudanças estruturadas no código e aplicá-las
de forma segura com validação de contexto.

Classes:
    CodeDiff: Representa uma mudança individual (replace, insert, delete)
    DiffApplicator: Aplica lista de diffs em código fonte
    DiffValidationError: Exceção para erros de validação
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple


class DiffOperation(Enum):
    """Tipo de operação de diff."""
    REPLACE = "replace"  # Substitui old_code por new_code
    INSERT = "insert"    # Insere new_code após context
    DELETE = "delete"    # Remove old_code
    APPEND = "append"    # Adiciona new_code ao final do arquivo


class DiffValidationError(Exception):
    """Exceção lançada quando um diff não pode ser aplicado."""
    pass


def _normalize_fuzzy_text(code: str) -> str:
    """Normaliza texto para matching tolerante a whitespace e escapes supérfluos."""
    normalized = re.sub(r"\s+", " ", (code or "").strip())
    normalized = normalized.replace(r"\"", '"')
    normalized = normalized.replace(r"\'", "'")
    normalized = normalized.replace(r"\/", "/")
    return normalized


class DiffValidator:
    """
    Validador avançado de diffs antes da aplicação.
    
    Verifica:
    - Estrutura do diff (campos obrigatórios)
    - Existência do código old_code no arquivo
    - Conflitos potenciais entre diffs
    - Segurança (evita mudanças perigosas)
    """
    
    def __init__(self, code: str, language: str = ""):
        """
        Args:
            code: Código fonte a ser modificado
            language: Linguagem do código (para validações específicas)
        """
        self.code = code
        self.language = language.lower()
        self.code_lines = code.splitlines()
    
    def validate_diff(self, diff: CodeDiff) -> tuple[bool, Optional[str]]:
        """
        Valida um único diff.
        
        Returns:
            (is_valid, error_message) - True se válido, False com mensagem se inválido
        """
        # 1. Validação de estrutura
        try:
            diff.validate()
        except DiffValidationError as e:
            return False, f"Estrutura inválida: {e}"
        
        # 2. Para REPLACE/DELETE: verifica se old_code existe
        if diff.operation in (DiffOperation.REPLACE, DiffOperation.DELETE):
            if not diff.old_code:
                return False, "old_code é obrigatório para REPLACE/DELETE"
            
            if diff.old_code.strip() not in self.code:
                # Tenta match fuzzy antes de falhar
                if not self._fuzzy_exists(diff.old_code):
                    return False, f"old_code não encontrado no arquivo: '{diff.old_code[:50]}...'"
        
        # 3. Para INSERT: valida contexto se fornecido
        if diff.operation == DiffOperation.INSERT:
            if diff.context_before and diff.context_before.strip() not in self.code:
                return False, f"context_before não encontrado: '{diff.context_before[:50]}...'"
        
        # 4. Validações específicas da linguagem
        if self.language in ("typescript", "javascript", "nodejs"):
            # Evita deletar imports críticos
            if diff.operation == DiffOperation.DELETE:
                if self._is_critical_import(diff.old_code):
                    return False, f"Tentativa de deletar import crítico: {diff.old_code[:50]}"
            
            # Valida sintaxe básica de novos imports
            if diff.new_code and "import" in diff.new_code:
                if not self._is_valid_import_syntax(diff.new_code):
                    return False, f"Sintaxe de import inválida: {diff.new_code[:50]}"
        
        # 5. Valida que new_code existe para REPLACE/INSERT/APPEND.
        # APPEND aceita whitespace-only para correções de layout, como final newline.
        if diff.operation in (DiffOperation.REPLACE, DiffOperation.INSERT, DiffOperation.APPEND):
            if diff.new_code is None or (diff.operation != DiffOperation.APPEND and not diff.new_code.strip()):
                return False, "new_code não pode estar vazio"
        
        return True, None
    
    def validate_diffs(self, diffs: List[CodeDiff]) -> tuple[bool, List[str]]:
        """
        Valida lista de diffs e detecta conflitos.
        
        Returns:
            (all_valid, error_messages) - True se todos válidos, lista de erros caso contrário
        """
        if not diffs:
            return False, ["Lista de diffs está vazia"]
        
        errors = []
        
        # Valida cada diff individualmente
        for i, diff in enumerate(diffs):
            is_valid, error = self.validate_diff(diff)
            if not is_valid:
                errors.append(f"Diff {i+1}: {error}")
        
        # Detecta conflitos entre diffs
        conflicts = self._detect_conflicts(diffs)
        errors.extend(conflicts)
        
        return len(errors) == 0, errors
    
    def _fuzzy_exists(self, code: str) -> bool:
        """Verifica se código existe com match fuzzy (ignora whitespace exato)."""
        code_norm = _normalize_fuzzy_text(code)
        
        # Tenta encontrar em janelas de linhas
        code_line_count = len(code.splitlines())
        for i in range(len(self.code_lines) - code_line_count + 1):
            window = "\n".join(self.code_lines[i:i+code_line_count])
            if _normalize_fuzzy_text(window) == code_norm:
                return True
        
        return False
    
    def _is_critical_import(self, code: str) -> bool:
        """Verifica se é um import crítico que não deve ser deletado."""
        # Lista de imports críticos por linguagem
        critical_patterns = {
            "typescript": ["@cucumber/cucumber", "cucumber"],
            "javascript": ["@cucumber/cucumber", "cucumber"],
        }
        
        patterns = critical_patterns.get(self.language, [])
        code_lower = code.lower()
        
        for pattern in patterns:
            if pattern in code_lower:
                # Permite deletar se for import de módulo inexistente
                if "bad" in code_lower or "mock" in code_lower or "invalid" in code_lower:
                    return False
                return True
        
        return False
    
    def _is_valid_import_syntax(self, code: str) -> bool:
        """Valida sintaxe básica de imports."""
        if self.language in ("typescript", "javascript"):
            # TypeScript/JavaScript
            # import { X } from 'module';
            # import X from 'module';
            # const { X } = require('module');
            patterns = [
                r"import\s+{[^}]+}\s+from\s+['\"][^'\"]+['\"];?",
                r"import\s+\w+\s+from\s+['\"][^'\"]+['\"];?",
                r"const\s+{[^}]+}\s*=\s*require\(['\"][^'\"]+['\"]\);?",
                r"const\s+\w+\s*=\s*require\(['\"][^'\"]+['\"]\);?",
            ]
            
            for pattern in patterns:
                if re.search(pattern, code, re.MULTILINE):
                    return True
            
            # Se tem 'import' ou 'require' mas não bateu os patterns, é inválido
            if "import" in code or "require" in code:
                return False
        
        return True  # Assume válido para outras linguagens
    
    def _detect_conflicts(self, diffs: List[CodeDiff]) -> List[str]:
        """Detecta conflitos entre diffs (ex: dois diffs modificando mesmo código)."""
        conflicts = []
        
        # Verifica se múltiplos diffs tentam modificar a mesma região
        for i, diff1 in enumerate(diffs):
            for j, diff2 in enumerate(diffs[i+1:], start=i+1):
                # REPLACE/DELETE sobre o mesmo código
                if (diff1.operation in (DiffOperation.REPLACE, DiffOperation.DELETE) and
                    diff2.operation in (DiffOperation.REPLACE, DiffOperation.DELETE)):
                    if diff1.old_code and diff2.old_code:
                        if diff1.old_code.strip() == diff2.old_code.strip():
                            conflicts.append(
                                f"Conflito: Diffs {i+1} e {j+1} tentam modificar o mesmo código"
                            )
        
        return conflicts


@dataclass
class CodeDiff:
    """
    Representa uma mudança estruturada no código.
    
    Attributes:
        operation: Tipo de operação (REPLACE, INSERT, DELETE, APPEND)
        old_code: Código a ser substituído/removido (None para INSERT/APPEND)
        new_code: Código novo a ser inserido (None para DELETE)
        reason: Justificativa da mudança (para logging/debug)
        context_before: Linhas de contexto antes (para validação)
        context_after: Linhas de contexto depois (para validação)
        line_number: Número da linha (hint, não obrigatório)
    """
    operation: DiffOperation
    old_code: Optional[str] = None
    new_code: Optional[str] = None
    reason: str = ""
    context_before: Optional[str] = None
    context_after: Optional[str] = None
    line_number: Optional[int] = None
    
    def validate(self) -> None:
        """Valida a estrutura do diff."""
        if self.operation == DiffOperation.REPLACE:
            if not self.old_code or not self.new_code:
                raise DiffValidationError("REPLACE requer old_code e new_code")
        elif self.operation == DiffOperation.INSERT:
            if not self.new_code:
                raise DiffValidationError("INSERT requer new_code")
        elif self.operation == DiffOperation.DELETE:
            if not self.old_code:
                raise DiffValidationError("DELETE requer old_code")
        elif self.operation == DiffOperation.APPEND:
            if self.new_code is None:
                raise DiffValidationError("APPEND requer new_code")
    
    def to_dict(self) -> dict:
        """Serializa para dict (útil para JSON/logging)."""
        return {
            "operation": self.operation.value,
            "old_code": self.old_code,
            "new_code": self.new_code,
            "reason": self.reason,
            "context_before": self.context_before,
            "context_after": self.context_after,
            "line_number": self.line_number,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> CodeDiff:
        """Desserializa de dict."""
        return cls(
            operation=DiffOperation(data["operation"]),
            old_code=data.get("old_code"),
            new_code=data.get("new_code"),
            reason=data.get("reason", ""),
            context_before=data.get("context_before"),
            context_after=data.get("context_after"),
            line_number=data.get("line_number"),
        )


@dataclass
class SearchReplaceEdit:
    """
    Edição determinística no formato SEARCH/REPLACE.

    O bloco SEARCH deve existir no código atual; REPLACE será aplicado uma vez.
    """
    search: str
    replace: str
    reason: str = ""
    context_before: Optional[str] = None
    context_after: Optional[str] = None

    def validate(self) -> None:
        if not self.search or not self.search.strip():
            raise DiffValidationError("SEARCH vazio em SearchReplaceEdit")
        if self.replace is None:
            raise DiffValidationError("REPLACE ausente em SearchReplaceEdit")

    def to_dict(self) -> dict:
        return {
            "search": self.search,
            "replace": self.replace,
            "reason": self.reason,
            "context_before": self.context_before,
            "context_after": self.context_after,
        }


class DiffApplicator:
    """
    Aplica lista de diffs em código fonte de forma segura.
    
    Estratégia:
    1. Valida cada diff individualmente com DiffValidator
    2. Para REPLACE/DELETE: busca old_code no código (com contexto se disponível)
    3. Para INSERT: encontra ponto de inserção baseado em contexto
    4. Para APPEND: adiciona ao final
    5. Aplica mudanças sequencialmente, atualizando o código após cada uma
    6. Retorna código modificado ou lança DiffValidationError
    """
    
    def __init__(self, original_code: str, strict: bool = False, language: str = ""):
        """
        Args:
            original_code: Código fonte original
            strict: Se True, falha se contexto não bater exatamente
                   Se False, tenta busca fuzzy e aplicação best-effort
            language: Linguagem do código (para validações específicas)
        """
        self.original_code = original_code
        self.current_code = original_code
        self.strict = strict
        self.language = language
        self.applied_diffs: List[CodeDiff] = []
        self.failed_diffs: List[Tuple[CodeDiff, str]] = []
        self.validator = DiffValidator(original_code, language)
    
    def apply_all(self, diffs: List[CodeDiff]) -> str:
        """
        Aplica todos os diffs sequencialmente.
        
        Args:
            diffs: Lista de CodeDiff a aplicar
            
        Returns:
            Código modificado após aplicar todos os diffs
            
        Raises:
            DiffValidationError: Se algum diff for inválido ou não puder ser aplicado
        """
        if not diffs:
            return self.original_code
        
        # Validação prévia de todos os diffs
        all_valid, errors = self.validator.validate_diffs(diffs)
        if not all_valid and self.strict:
            error_msg = "Validação de diffs falhou:\n" + "\n".join(f"  - {e}" for e in errors)
            raise DiffValidationError(error_msg)
        
        # Log de avisos se não-strict
        if not all_valid:
            from src.utils.logger import log
            log.warning(f"  ⚠️  {len(errors)} aviso(s) de validação (modo non-strict):")
            for error in errors[:3]:  # Mostra até 3
                log.warning(f"    - {error}")
        
        for i, diff in enumerate(diffs):
            try:
                # Valida diff individual (pode passar se mudanças foram feitas)
                is_valid, error = self.validator.validate_diff(diff)
                if not is_valid and self.strict:
                    raise DiffValidationError(error)
                
                self._apply_single(diff)
                self.applied_diffs.append(diff)
                
                # Atualiza validador com código atual
                self.validator = DiffValidator(self.current_code, self.language)
                
            except DiffValidationError as e:
                error_msg = f"Falha ao aplicar diff {i+1}/{len(diffs)}: {e}"
                self.failed_diffs.append((diff, str(e)))
                if self.strict:
                    raise DiffValidationError(error_msg) from e
                # Em modo não-strict, continua com próximo diff
                continue
        
        if self.failed_diffs and self.strict:
            raise DiffValidationError(
                f"{len(self.failed_diffs)} diff(s) falharam em modo strict"
            )
        
        return self.current_code
    
    def _apply_single(self, diff: CodeDiff) -> None:
        """Aplica um único diff no current_code."""
        if diff.operation == DiffOperation.REPLACE:
            self._apply_replace(diff)
        elif diff.operation == DiffOperation.INSERT:
            self._apply_insert(diff)
        elif diff.operation == DiffOperation.DELETE:
            self._apply_delete(diff)
        elif diff.operation == DiffOperation.APPEND:
            self._apply_append(diff)
    
    def _apply_replace(self, diff: CodeDiff) -> None:
        """Aplica operação REPLACE."""
        old_code = diff.old_code.strip()
        new_code = diff.new_code.strip()
        
        # Tenta encontrar old_code no código atual
        if old_code in self.current_code:
            # Match exato
            self.current_code = self.current_code.replace(old_code, new_code, 1)
            return
        
        # Tenta match com contexto
        if diff.context_before or diff.context_after:
            if self._apply_with_context(diff):
                return
        
        # Tenta match fuzzy (linhas podem ter whitespace diferente)
        if self._apply_fuzzy_replace(old_code, new_code):
            return
        
        raise DiffValidationError(
            f"Não foi possível encontrar old_code no arquivo. "
            f"Buscando: '{old_code[:100]}...'"
        )
    
    def _apply_insert(self, diff: CodeDiff) -> None:
        """Aplica operação INSERT."""
        new_code = diff.new_code.strip()
        
        # Se tem contexto, insere após o contexto
        if diff.context_before:
            context = diff.context_before.strip()
            if context in self.current_code:
                # Insere após o contexto
                parts = self.current_code.split(context, 1)
                self.current_code = parts[0] + context + "\n" + new_code + parts[1]
                return
            raise DiffValidationError(
                f"Contexto de inserção não encontrado: '{context[:100]}...'"
            )
        
        # Sem contexto: insere no início
        self.current_code = new_code + "\n" + self.current_code
    
    def _apply_delete(self, diff: CodeDiff) -> None:
        """Aplica operação DELETE."""
        old_code = diff.old_code.strip()
        
        if old_code in self.current_code:
            self.current_code = self.current_code.replace(old_code, "", 1)
            # Limpa linhas vazias extras
            self.current_code = re.sub(r"\n{3,}", "\n\n", self.current_code)
            return
        
        raise DiffValidationError(
            f"Código a deletar não encontrado: '{old_code[:100]}...'"
        )
    
    def _apply_append(self, diff: CodeDiff) -> None:
        """Aplica operação APPEND (adiciona ao final)."""
        new_code = diff.new_code or ""
        
        if new_code == "\n":
            if not self.current_code.endswith("\n"):
                self.current_code += "\n"
            return

        # Garante que há quebra de linha antes de adicionar conteúdo real.
        if not self.current_code.endswith("\n"):
            self.current_code += "\n"
        
        self.current_code += "\n" + new_code.strip() + "\n"
    
    def _apply_with_context(self, diff: CodeDiff) -> bool:
        """
        Tenta aplicar diff usando contexto before/after.
        
        Returns:
            True se conseguiu aplicar, False caso contrário
        """
        lines = self.current_code.splitlines()
        old_lines = diff.old_code.strip().splitlines()
        
        # Busca a sequência de linhas com contexto
        for i, line in enumerate(lines):
            # Verifica contexto antes
            if diff.context_before:
                ctx_before = diff.context_before.strip()
                if i == 0 or ctx_before not in "\n".join(lines[max(0, i-3):i]):
                    continue
            
            # Verifica se old_code está aqui
            match = True
            for j, old_line in enumerate(old_lines):
                if i + j >= len(lines) or old_line.strip() != lines[i + j].strip():
                    match = False
                    break
            
            if match:
                # Verifica contexto depois
                if diff.context_after:
                    ctx_after = diff.context_after.strip()
                    end_idx = i + len(old_lines)
                    if end_idx >= len(lines) or ctx_after not in "\n".join(lines[end_idx:end_idx+3]):
                        continue
                
                # Aplica a substituição
                new_lines = diff.new_code.strip().splitlines()
                lines[i:i+len(old_lines)] = new_lines
                self.current_code = "\n".join(lines)
                return True
        
        return False
    
    def _apply_fuzzy_replace(self, old_code: str, new_code: str) -> bool:
        """
        Tenta match fuzzy ignorando whitespace exato.
        
        Returns:
            True se conseguiu aplicar, False caso contrário
        """
        old_norm = _normalize_fuzzy_text(old_code)
        lines = self.current_code.splitlines()
        
        # Busca subsequência de linhas que, normalizadas, batem com old_code
        old_line_count = len(old_code.splitlines())
        
        for i in range(len(lines) - old_line_count + 1):
            window = "\n".join(lines[i:i+old_line_count])
            if _normalize_fuzzy_text(window) == old_norm:
                # Match fuzzy encontrado
                new_lines = new_code.splitlines()
                lines[i:i+old_line_count] = new_lines
                self.current_code = "\n".join(lines)
                return True
        
        return False
    
    def get_diff_summary(self) -> dict:
        """Retorna resumo da aplicação dos diffs."""
        return {
            "total_diffs": len(self.applied_diffs) + len(self.failed_diffs),
            "applied": len(self.applied_diffs),
            "failed": len(self.failed_diffs),
            "failed_reasons": [
                {"reason": reason, "diff": diff.to_dict()}
                for diff, reason in self.failed_diffs
            ],
            "code_changed": self.current_code != self.original_code,
            "original_lines": len(self.original_code.splitlines()),
            "final_lines": len(self.current_code.splitlines()),
        }


class SearchReplaceApplicator:
    """Aplica uma lista de SearchReplaceEdit de forma determinística."""

    def __init__(self, original_code: str, strict: bool = False):
        self.original_code = original_code
        self.current_code = original_code
        self.strict = strict
        self.applied_edits: List[SearchReplaceEdit] = []
        self.failed_edits: List[Tuple[SearchReplaceEdit, str]] = []

    def apply_all(self, edits: List[SearchReplaceEdit]) -> str:
        if not edits:
            return self.current_code

        for idx, edit in enumerate(edits, 1):
            try:
                edit.validate()
                self._apply_single(edit)
                self.applied_edits.append(edit)
            except DiffValidationError as e:
                self.failed_edits.append((edit, str(e)))
                if self.strict:
                    raise DiffValidationError(f"Falha ao aplicar edit {idx}/{len(edits)}: {e}") from e

        return self.current_code

    def _apply_single(self, edit: SearchReplaceEdit) -> None:
        search = edit.search.strip()
        replace = edit.replace
        if search in self.current_code:
            self.current_code = self.current_code.replace(search, replace, 1)
            return

        # fallback não-strict: normaliza whitespace para buscar janela equivalente
        normalized_search = _normalize_fuzzy_text(search)
        search_line_count = len(search.splitlines())
        lines = self.current_code.splitlines()
        for i in range(len(lines) - search_line_count + 1):
            window = "\n".join(lines[i:i + search_line_count])
            if _normalize_fuzzy_text(window) == normalized_search:
                replacement_lines = replace.splitlines()
                lines[i:i + search_line_count] = replacement_lines
                self.current_code = "\n".join(lines)
                return

        raise DiffValidationError(
            f"SEARCH não encontrado no código: '{search[:80]}...'"
        )

    def get_summary(self) -> dict:
        total = len(self.applied_edits) + len(self.failed_edits)
        return {
            "total_edits": total,
            "applied": len(self.applied_edits),
            "failed": len(self.failed_edits),
            "code_changed": self.current_code != self.original_code,
            "failed_reasons": [
                {"reason": reason, "edit": edit.to_dict()}
                for edit, reason in self.failed_edits
            ],
        }


def create_replace_diff(old_code: str, new_code: str, reason: str = "") -> CodeDiff:
    """Helper para criar diff REPLACE."""
    return CodeDiff(
        operation=DiffOperation.REPLACE,
        old_code=old_code,
        new_code=new_code,
        reason=reason,
    )


def create_insert_diff(new_code: str, after_context: str, reason: str = "") -> CodeDiff:
    """Helper para criar diff INSERT."""
    return CodeDiff(
        operation=DiffOperation.INSERT,
        new_code=new_code,
        context_before=after_context,
        reason=reason,
    )


def create_delete_diff(old_code: str, reason: str = "") -> CodeDiff:
    """Helper para criar diff DELETE."""
    return CodeDiff(
        operation=DiffOperation.DELETE,
        old_code=old_code,
        reason=reason,
    )


def create_append_diff(new_code: str, reason: str = "") -> CodeDiff:
    """Helper para criar diff APPEND."""
    return CodeDiff(
        operation=DiffOperation.APPEND,
        new_code=new_code,
        reason=reason,
    )


def compute_similarity(code1: str, code2: str) -> float:
    """
    Calcula similaridade entre dois códigos (0.0 a 1.0).
    
    Útil para decidir se vale a pena usar diffs ou regenerar completo.
    """
    lines1 = code1.splitlines()
    lines2 = code2.splitlines()
    
    matcher = difflib.SequenceMatcher(None, lines1, lines2)
    return matcher.ratio()
