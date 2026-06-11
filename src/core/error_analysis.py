"""
ErrorAnalysis — Análise estruturada de erros Docker.
ErrorHistory  — Histórico acumulativo de erros entre todas as tentativas.

O ErrorHistory mantém o log COMPLETO de cada tentativa, não apenas hints.
Isso permite ao CorrectionAgent ver a evolução dos erros e evitar ciclos.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional


# ═══════════════════════════════════════════════════════════════════
# ErrorAnalysis — analisa um log de erro e extrai informação estruturada
# ═══════════════════════════════════════════════════════════════════

class ErrorAnalysis:
    """Analisa o log de erro Docker e extrai informações estruturadas."""

    _PATTERNS: List[tuple] = [
        # ── Node / TypeScript ──────────────────────────────────────────────
        (re.compile(r"Cannot find module ['\"]([^'\"]+)['\"]", re.IGNORECASE),
         "missing_module",
         lambda m: {
             "module": m.group(1),
             "hint": f"NÃO importe '{m.group(1)}' — módulo não instalado.",
             "fix": f"Remova o import de '{m.group(1)}' e use apenas módulos disponíveis.",
         }),

        (re.compile(r"error TS(\d+): (.{0,200})", re.IGNORECASE),
         "typescript_error",
         lambda m: {
             "code": m.group(1),
             "message": m.group(2).strip(),
             "hint": f"Erro TypeScript TS{m.group(1)}: {m.group(2).strip()[:100]}",
             "fix": f"Corrija o erro de compilação TypeScript: {m.group(2).strip()}",
         }),

        (re.compile(r"SyntaxError: (.{0,200})", re.IGNORECASE),
         "syntax_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"SyntaxError: {m.group(1).strip()[:100]}",
             "fix": f"Corrija o erro de sintaxe: {m.group(1).strip()}",
         }),

        (re.compile(r"ReferenceError: (.{0,200})", re.IGNORECASE),
         "reference_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"ReferenceError: '{m.group(1).strip()[:100]}' — símbolo não importado.",
             "fix": (
                 f"Adicione o import correto para '{m.group(1).strip()[:80]}'. "
                 f"Se for BeforeAll/AfterAll/Given/When/Then: importe de '@cucumber/cucumber'."
             ),
         }),

        (re.compile(r"(\w+) is not defined", re.IGNORECASE),
         "not_defined",
         lambda m: {
             "symbol": m.group(1),
             "hint": f"'{m.group(1)}' usado sem import — não está definido.",
             "fix": f"Adicione o import de '{m.group(1)}' do módulo correto.",
         }),

        (re.compile(r"TypeError: (.{0,200})", re.IGNORECASE),
         "type_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"TypeError em runtime: {m.group(1).strip()[:100]}",
             "fix": f"Corrija: {m.group(1).strip()}",
         }),

        # ── Cucumber undefined steps ───────────────────────────────────────
        (re.compile(r"Undefined\. Implement with the following snippet", re.IGNORECASE),
         "undefined_steps",
         lambda m: {
             "hint": "Existem steps não implementados. Todos os steps devem ter implementação.",
             "fix": "Implemente todos os steps listados no cenário com lógica real.",
         }),

        (re.compile(r"You can implement step definitions for undefined steps", re.IGNORECASE),
         "undefined_steps_alt",
         lambda m: {
             "hint": "Steps indefinidos detectados pelo Cucumber.",
             "fix": "Implemente todos os steps com os padrões de texto exatos do .feature.",
         }),

        (re.compile(r"return\s+['\"]pending['\"]", re.IGNORECASE),
         "pending_step",
         lambda m: {
             "hint": "NUNCA use 'return \"pending\"' — implemente a lógica real do step.",
             "fix": "Remova 'return \"pending\"' e implemente a lógica completa usando os helpers disponíveis.",
         }),

        # ── Java ───────────────────────────────────────────────────────────
        (re.compile(r"package ([^\s;]+) does not exist", re.IGNORECASE),
         "java_missing_package",
         lambda m: {
             "package": m.group(1),
             "hint": f"NÃO use o pacote '{m.group(1)}' — não existe no classpath.",
             "fix": f"Remova o import do pacote '{m.group(1)}'.",
         }),

        (re.compile(r"cannot find symbol\s*\n?\s*symbol\s*:\s*(.{0,100})", re.IGNORECASE | re.DOTALL),
         "java_missing_symbol",
         lambda m: {
             "symbol": m.group(1).strip()[:80],
             "hint": f"Símbolo não encontrado: {m.group(1).strip()[:80]}",
             "fix": f"Corrija a referência ao símbolo: {m.group(1).strip()[:80]}",
         }),

        # ── Ruby ───────────────────────────────────────────────────────────
        (re.compile(r"cannot load such file -- ([^\s\n]+)", re.IGNORECASE),
         "ruby_missing_gem",
         lambda m: {
             "gem": m.group(1),
             "hint": f"NÃO faça require de '{m.group(1)}' — gem não instalada.",
             "fix": f"Remova o require de '{m.group(1)}' e use apenas gems do Gemfile.",
         }),

        (re.compile(r"NoMethodError: undefined method ['\"]([^'\"]+)['\"]", re.IGNORECASE),
         "ruby_method_error",
         lambda m: {
             "method": m.group(1),
             "hint": f"Método '{m.group(1)}' não existe.",
             "fix": f"Remova ou corrija o uso de '{m.group(1)}'.",
         }),

        # ── Genérico ───────────────────────────────────────────────────────
        (re.compile(r"AssertionError: (.{0,200})", re.IGNORECASE),
         "assertion_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"Asserção falhou: {m.group(1).strip()[:100]}",
             "fix": f"Verifique a lógica de asserção: {m.group(1).strip()}",
         }),

        # ── Docker / Build ─────────────────────────────────────────────────
        (re.compile(r"Error response from daemon: (.+)", re.IGNORECASE),
         "docker_daemon_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"Erro Docker: {m.group(1).strip()[:100]}",
             "fix": f"Corrija o problema de build Docker: {m.group(1).strip()}",
         }),

        (re.compile(r"npm ERR! (.{0,200})", re.IGNORECASE),
         "npm_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"Erro npm: {m.group(1).strip()[:100]}",
             "fix": f"Corrija o problema npm/package.json: {m.group(1).strip()}",
         }),

        (re.compile(r"E: Unable to locate package (.+)", re.IGNORECASE),
         "apt_package_error",
         lambda m: {
             "package": m.group(1).strip(),
             "hint": f"Pacote apt não encontrado: {m.group(1).strip()}",
             "fix": f"Remova ou corrija o pacote apt: {m.group(1).strip()}",
         }),

        # ── Node / Promise / Async ─────────────────────────────────────────
        (re.compile(r"UnhandledPromiseRejectionWarning: (.+)", re.IGNORECASE),
         "promise_rejection",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"Promise rejeitada: {m.group(1).strip()[:100]}",
             "fix": f"Adicione await ou .catch() para tratar: {m.group(1).strip()}",
         }),

        (re.compile(r"Error: listen EADDRINUSE[:\s]+(.+)", re.IGNORECASE),
         "port_in_use",
         lambda m: {
             "address": m.group(1).strip(),
             "hint": f"Porta em uso: {m.group(1).strip()}",
             "fix": f"Use porta diferente ou pare processo existente",
         }),

        (re.compile(r"Error: connect ECONNREFUSED (.+)", re.IGNORECASE),
         "connection_refused",
         lambda m: {
             "address": m.group(1).strip(),
             "hint": f"Conexão recusada: {m.group(1).strip()}",
             "fix": f"Verifique se serviço está rodando em {m.group(1).strip()}",
         }),

        # ── Java Runtime ───────────────────────────────────────────────────
        (re.compile(r"java\.lang\.(\w+Exception): (.+)", re.IGNORECASE),
         "java_runtime_error",
         lambda m: {
             "exception": m.group(1),
             "message": m.group(2).strip(),
             "hint": f"Java {m.group(1)}: {m.group(2).strip()[:100]}",
             "fix": f"Corrija {m.group(1)}: {m.group(2).strip()}",
         }),

        (re.compile(r"\bat\s+([^\(\n]+)\(([^:\n]+\.java):(\d+)\)", re.IGNORECASE),
         "java_stack_trace",
         lambda m: {
             "method": m.group(1).strip(),
             "file": m.group(2).strip(),
             "line": m.group(3),
             "hint": f"Erro em {m.group(2).strip()}:{m.group(3)} método {m.group(1).strip()}",
             "fix": f"Verifique linha {m.group(3)} de {m.group(2).strip()}",
         }),

        (re.compile(r"Caused by: (.+)", re.IGNORECASE),
         "java_caused_by",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"Causa raiz: {m.group(1).strip()[:100]}",
             "fix": f"Resolva a causa raiz: {m.group(1).strip()}",
         }),

        # ── Ruby / RSpec ───────────────────────────────────────────────────
        (re.compile(r"from (.+?):(\d+):in `(.+?)'", re.IGNORECASE),
         "ruby_stack_trace",
         lambda m: {
             "file": m.group(1).strip(),
             "line": m.group(2),
             "method": m.group(3).strip(),
             "hint": f"Erro em {m.group(1).strip()}:{m.group(2)} no método '{m.group(3).strip()}'",
             "fix": f"Verifique linha {m.group(2)} de {m.group(1).strip()}",
         }),

        (re.compile(r"Did you mean\?  (.+)", re.IGNORECASE),
         "ruby_suggestion",
         lambda m: {
             "suggestion": m.group(1).strip(),
             "hint": f"Ruby sugere: {m.group(1).strip()}",
             "fix": f"Tente usar: {m.group(1).strip()}",
         }),

        (re.compile(r"NameError: (.+)", re.IGNORECASE),
         "ruby_name_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"Nome não definido: {m.group(1).strip()[:100]}",
             "fix": f"Defina ou importe corretamente: {m.group(1).strip()}",
         }),

        # ── Python ─────────────────────────────────────────────────────────
        (re.compile(r"ImportError: (.+)", re.IGNORECASE),
         "python_import_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"Erro de import Python: {m.group(1).strip()[:100]}",
             "fix": f"Corrija o import: {m.group(1).strip()}",
         }),

        (re.compile(r"ModuleNotFoundError: No module named ['\"]([^'\"]+)['\"]", re.IGNORECASE),
         "python_missing_module",
         lambda m: {
             "module": m.group(1),
             "hint": f"NÃO importe '{m.group(1)}' — módulo Python não instalado.",
             "fix": f"Remova o import de '{m.group(1)}'.",
         }),

        (re.compile(r"IndentationError: (.+)", re.IGNORECASE),
         "python_indentation_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"Erro de indentação: {m.group(1).strip()[:100]}",
             "fix": f"Corrija a indentação Python: {m.group(1).strip()}",
         }),

        # ── Compilation Status ─────────────────────────────────────────────
        (re.compile(r"✓ Compilação:\s*✗", re.IGNORECASE),
         "compilation_failed",
         lambda m: {
             "hint": "Compilação falhou — código não compila.",
             "fix": "Corrija os erros de compilação antes de testar.",
         }),

        (re.compile(r"✓ Cenário passou\?:\s*✗", re.IGNORECASE),
         "test_failed",
         lambda m: {
             "hint": "Testes falharam — cenário não passou.",
             "fix": "Corrija a lógica dos steps para passar os testes.",
         }),

        # ── Network / Timeout ──────────────────────────────────────────────
        (re.compile(r"ETIMEDOUT", re.IGNORECASE),
         "timeout_error",
         lambda m: {
             "hint": "Timeout na operação de rede.",
             "fix": "Aumente timeout ou verifique conectividade.",
         }),

        (re.compile(r"\[TIMEOUT\s+\d+s\]|rc=-1|timed out", re.IGNORECASE),
         "infra_timeout",
         lambda m: {
             "hint": "Execução abortada por timeout de infraestrutura.",
             "fix": "Reexecute Docker sem alterar código e verifique serviços/recursos.",
         }),

        (re.compile(r"ENOTFOUND", re.IGNORECASE),
         "dns_error",
         lambda m: {
             "hint": "Domínio DNS não encontrado.",
             "fix": "Verifique URL ou disponibilidade do serviço.",
         }),

        # ── Fallback genérico (última prioridade) ──────────────────────────
        (re.compile(r"Error: (.{0,200})", re.IGNORECASE),
         "generic_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"Erro genérico: {m.group(1).strip()[:100]}",
             "fix": f"Corrija: {m.group(1).strip()}",
         }),
    ]

    _PRIORITY_ORDER = [
        # Steps não implementados (maior prioridade - evita desperdício)
        "pending_step", "undefined_steps", "undefined_steps_alt",
        
        # Erros de dependências/módulos
        "missing_module", "python_missing_module", "java_missing_package", "ruby_missing_gem",
        
        # Erros de compilação
        "compilation_failed", "typescript_error", "syntax_error", "python_indentation_error",
        
        # Erros de referência/definição
        "reference_error", "not_defined", "ruby_name_error",
        
        # Erros de runtime
        "type_error", "promise_rejection", "java_runtime_error", "ruby_method_error",
        
        # Erros de rede/conectividade
        "port_in_use", "connection_refused", "timeout_error", "infra_timeout", "dns_error",
        
        # Stack traces e sugestões
        "java_stack_trace", "ruby_stack_trace", "java_caused_by", "ruby_suggestion",
        
        # Falhas de teste
        "test_failed", "assertion_error",
        
        # Erros de build/infra
        "docker_daemon_error", "npm_error", "apt_package_error", "python_import_error",
        
        # Genéricos (menor prioridade)
        "java_missing_symbol", "generic_error",
    ]

    def __init__(self, error_log: str):
        self.raw = error_log
        self.categories: Dict[str, List[dict]] = {}
        self.hints: List[str] = []
        self.fixes: List[str] = []
        self._analyze()

    def _analyze(self):
        seen_hints: set = set()
        seen_fixes: set = set()

        for pattern, category, extractor in self._PATTERNS:
            for match in pattern.finditer(self.raw):
                try:
                    info = extractor(match)
                except Exception:
                    continue
                hint = info.get("hint", "")
                fix  = info.get("fix", "")
                if hint and hint not in seen_hints:
                    seen_hints.add(hint)
                    self.hints.append(hint)
                    self.categories.setdefault(category, []).append(info)
                if fix and fix not in seen_fixes:
                    seen_fixes.add(fix)
                    self.fixes.append(fix)

    @property
    def primary_category(self) -> Optional[str]:
        for cat in self._PRIORITY_ORDER:
            if cat in self.categories:
                return cat
        return next(iter(self.categories), None)

    @property
    def missing_modules(self) -> List[str]:
        return [
            info.get("module") or info.get("gem") or info.get("package", "")
            for info in (
                self.categories.get("missing_module", [])
                + self.categories.get("ruby_missing_gem", [])
                + self.categories.get("java_missing_package", [])
            )
            if info.get("module") or info.get("gem") or info.get("package")
        ]

    def format_for_prompt(self) -> str:
        """Formata análise estruturada para inserção no prompt de correção."""
        if not self.categories:
            return ""
        lines = ["## Análise estruturada do erro:"]

        if self.missing_modules:
            lines.append("\n### ❌ Módulos/pacotes que NÃO existem (REMOVA estes imports):")
            for mod in self.missing_modules:
                lines.append(f"  - `{mod}` — não instalado, não use")

        if "reference_error" in self.categories or "not_defined" in self.categories:
            lines.append("\n### 🔴 Símbolos não importados (ReferenceError / is not defined):")
            for info in self.categories.get("reference_error", [])[:3]:
                lines.append(f"  - {info.get('message','')[:120]}")
            for info in self.categories.get("not_defined", [])[:3]:
                lines.append(f"  - '{info.get('symbol','')}' não está definido — adicione o import correto")

        if "typescript_error" in self.categories:
            lines.append("\n### 🔴 Erros de compilação TypeScript:")
            for info in self.categories["typescript_error"][:3]:
                lines.append(f"  - TS{info.get('code','?')}: {info.get('message','')[:120]}")

        if "syntax_error" in self.categories:
            lines.append("\n### 🔴 Erros de sintaxe:")
            for info in self.categories["syntax_error"][:2]:
                lines.append(f"  - {info.get('message','')[:120]}")

        if "undefined_steps" in self.categories or "undefined_steps_alt" in self.categories:
            lines.append("\n### ⚠️  Steps não implementados detectados pelo Cucumber:")
            lines.append("  - Certifique-se que TODOS os steps têm implementação real")

        if "type_error" in self.categories:
            lines.append("\n### 🟡 Erros de tipo em runtime:")
            for info in self.categories["type_error"][:2]:
                lines.append(f"  - {info.get('message','')[:120]}")

        if "assertion_error" in self.categories:
            lines.append("\n### 🟠 Erros de asserção:")
            for info in self.categories["assertion_error"][:2]:
                lines.append(f"  - {info.get('message','')[:120]}")

        lines.append("\n### ✅ O que você DEVE fazer para corrigir:")
        for fix in self.fixes[:6]:
            lines.append(f"  - {fix}")

        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════
# ErrorHistory — histórico acumulativo de TODAS as tentativas
# ═══════════════════════════════════════════════════════════════════

@dataclass
class AttemptRecord:
    """Registro de uma tentativa de geração/correção."""
    attempt:       int
    phase:         str            # "generation" | "correction"
    code:          str            # código gerado/corrigido nesta tentativa
    error_log:     str            # log completo do Docker
    analysis:      ErrorAnalysis
    elapsed_s:     int = 0
    correction_strategy: Optional[str] = None
    failure_reason: Optional[str] = None
    primary_blocker: Optional[str] = None
    timestamp:     str = field(default_factory=lambda: datetime.now().isoformat())


class ErrorHistory:
    """
    Histórico completo e acumulativo de erros entre todas as tentativas.

    Ao contrário de apenas armazenar hints, mantém o log bruto completo
    e a análise estruturada de cada tentativa — permitindo ao CorrectionAgent
    ver a EVOLUÇÃO dos erros e evitar ciclos.
    """

    def __init__(self):
        self._records: List[AttemptRecord] = []
        # Hints únicos acumulados de todos os erros (para memória rápida)
        self._all_hints: List[str] = []
        self._all_missing_modules: List[str] = []
        
        # NOVO: Estruturas para deduplicação
        self._error_fingerprints: Dict[str, int] = {}  # fingerprint -> count
        self._category_counts: Dict[str, int] = {}      # categoria -> count
        self._deduplicated_hints: List[str] = []        # hints únicos

    def add(self, record: AttemptRecord) -> None:
        """Adiciona um registro de tentativa ao histórico com deduplicação."""
        self._records.append(record)
        # Acumula hints únicos
        for hint in record.analysis.hints:
            if hint not in self._all_hints:
                self._all_hints.append(hint)
        for mod in record.analysis.missing_modules:
            if mod not in self._all_missing_modules:
                self._all_missing_modules.append(mod)
        
        # NOVO: Deduplica erros
        self._deduplicate_record(record)
    
    def _deduplicate_record(self, record: AttemptRecord) -> None:
        """Deduplica erros usando fingerprints."""
        analysis = record.analysis
        
        # Conta categorias de erro
        if analysis.primary_category:
            self._category_counts[analysis.primary_category] = \
                self._category_counts.get(analysis.primary_category, 0) + 1
        
        # Cria fingerprints para erros específicos
        for category, items in analysis.categories.items():
            for item in items:
                fingerprint = self._create_fingerprint(category, item)
                if fingerprint:
                    self._error_fingerprints[fingerprint] = \
                        self._error_fingerprints.get(fingerprint, 0) + 1
        
        # Atualiza hints deduplica dos
        self._update_deduplicated_hints(analysis)
    
    def _create_fingerprint(self, category: str, item: dict) -> str:
        """Cria fingerprint único para um erro."""
        if category == "missing_module":
            module = item.get("module", "")
            return f"missing_module:{module}"
        elif category == "typescript_error":
            code = item.get("code", "")
            message = item.get("message", "")[:50]
            message_norm = re.sub(r"'[^']*'", "'X'", message)
            return f"typescript_error:TS{code}:{message_norm}"
        elif category in ("not_defined", "reference_error"):
            symbol = item.get("symbol", "") or item.get("message", "")[:30]
            return f"{category}:{symbol}"
        elif category in ("undefined_steps", "undefined_steps_alt"):
            return "undefined_steps"
        elif category == "syntax_error":
            message = item.get("message", "")[:50]
            return f"syntax_error:{message}"
        return ""
    
    def _update_deduplicated_hints(self, analysis: ErrorAnalysis) -> None:
        """Atualiza lista de hints deduplica dos."""
        for hint in analysis.hints:
            hint_norm = hint.lower().strip()
            is_duplicate = any(
                self._are_similar_hints(hint_norm, existing.lower().strip())
                for existing in self._deduplicated_hints
            )
            if not is_duplicate:
                self._deduplicated_hints.append(hint)
    
    def _are_similar_hints(self, hint1: str, hint2: str) -> bool:
        """Verifica se dois hints são similares."""
        clean1 = re.sub(r'[^\w\s]', '', hint1)
        clean2 = re.sub(r'[^\w\s]', '', hint2)
        words1 = set(clean1.split())
        words2 = set(clean2.split())
        if not words1 or not words2:
            return False
        intersection = words1 & words2
        smaller_set = min(len(words1), len(words2))
        overlap = len(intersection) / smaller_set if smaller_set > 0 else 0
        return overlap > 0.8
    
    def get_deduplication_stats(self) -> dict:
        """Retorna estatísticas de deduplicação."""
        total_errors = sum(self._error_fingerprints.values())
        unique_errors = len(self._error_fingerprints)
        return {
            "total_error_occurrences": total_errors,
            "unique_error_types": unique_errors,
            "deduplication_ratio": 1 - (unique_errors / total_errors) if total_errors > 0 else 0,
            "most_common_errors": sorted(
                self._error_fingerprints.items(), key=lambda x: x[1], reverse=True
            )[:5],
            "category_distribution": self._category_counts,
        }
    
    def format_deduplicated_summary(self, max_chars: int = 1500) -> str:
        """
        Formata resumo deduplicado dos erros para uso em prompts de regeneração.
        
        Mostra:
        - Erros únicos com contadores
        - Módulos inválidos que NUNCA devem ser usados
        - Lições aprendidas (hints deduplicados)
        - Mensagens de erro específicas mais comuns
        """
        if not self._records:
            return ""
        
        lines = [f"**Histórico de {len(self._records)} tentativa(s) anteriores:**"]
        
        # Erros por fingerprint (deduplicados)
        if self._error_fingerprints:
            lines.append("\n**🔴 Erros que ocorreram:**")
            for fingerprint, count in sorted(
                self._error_fingerprints.items(), key=lambda x: x[1], reverse=True
            )[:10]:
                count_str = f" (repetido {count}x)" if count > 1 else ""
                lines.append(f"  • {fingerprint}{count_str}")
        
        # Módulos inválidos (crítico para evitar repetição)
        if self._all_missing_modules:
            lines.append(f"\n**❌ Módulos/Pacotes INVÁLIDOS (NUNCA use estes):**")
            for mod in self._all_missing_modules[:8]:
                count = self._error_fingerprints.get(f"missing_module:{mod}", 1)
                lines.append(f"  • `{mod}` - tentado {count}x e sempre falha")
        
        # Hints deduplicados (lições aprendidas)
        if self._deduplicated_hints:
            lines.append(f"\n**💡 Correções que funcionaram / Lições aprendidas:**")
            for hint in self._deduplicated_hints[:8]:
                lines.append(f"  • {hint[:150]}")

        recent_attempt_outcomes = []
        for record in self._records[-4:]:
            strategy = record.correction_strategy or record.phase
            outcome = (
                record.failure_reason
                or record.primary_blocker
                or record.analysis.primary_category
                or "desconhecido"
            )
            recent_attempt_outcomes.append(
                f"  • tentativa {record.attempt} [{record.phase}] via `{strategy}` -> {outcome}"
            )
        if recent_attempt_outcomes:
            lines.append(f"\n**🧭 Estratégias recentes e desfechos:**")
            lines.extend(recent_attempt_outcomes)

        # Adiciona exemplos de mensagens de erro específicas (últimas)
        if self._records:
            last_errors = []
            for record in self._records[-3:]:  # Últimas 3 tentativas
                if record.analysis and record.analysis.primary_category:
                    # Pega um exemplo de mensagem do erro
                    category = record.analysis.primary_category
                    items = record.analysis.categories.get(category, [])
                    if items:
                        msg = items[0].get('message', items[0].get('hint', ''))[:200]
                        if msg and msg not in last_errors:
                            last_errors.append(msg)
            
            if last_errors:
                lines.append(f"\n**📋 Mensagens de erro recentes:**")
                for msg in last_errors:
                    lines.append(f"  • {msg}")
        
        result = "\n".join(lines)
        if len(result) > max_chars:
            result = result[:max_chars] + "\n[... mais erros omitidos ...]"
        
        return result

    @property
    def records(self) -> List[AttemptRecord]:
        return list(self._records)

    @property
    def attempt_count(self) -> int:
        return len(self._records)

    @property
    def all_hints(self) -> List[str]:
        return list(self._all_hints)

    @property
    def all_missing_modules(self) -> List[str]:
        return list(self._all_missing_modules)

    @property
    def last_record(self) -> Optional[AttemptRecord]:
        return self._records[-1] if self._records else None

    def format_for_prompt(self, max_log_chars: int = 2000) -> str:
        """
        Formata o histórico completo de erros para inclusão no prompt de correção.
        Cada tentativa aparece com seu erro e análise, em ordem cronológica.
        """
        if not self._records:
            return ""

        sections = [
            f"## 🔄 Histórico de tentativas anteriores ({len(self._records)} falha(s)):\n"
        ]

        # Módulos problemáticos acumulados
        if self._all_missing_modules:
            sections.append("### ❌ Módulos/pacotes inválidos detectados em tentativas anteriores (NUNCA use):")
            for mod in self._all_missing_modules:
                sections.append(f"  - `{mod}`")
            sections.append("")

        # Hints únicos acumulados
        if self._all_hints:
            sections.append("### 💡 Problemas identificados em tentativas anteriores:")
            for hint in self._all_hints[:10]:
                sections.append(f"  - {hint}")
            sections.append("")

        # Detalhe por tentativa (último log mais detalhado)
        for rec in self._records:
            sections.append(f"### Tentativa {rec.attempt} [{rec.phase}] — {rec.timestamp[:19]}")
            if rec.analysis.primary_category:
                sections.append(f"  Categoria principal: {rec.analysis.primary_category}")
            # Log truncado para não inflar o prompt demais
            log_excerpt = rec.error_log[-max_log_chars:] if len(rec.error_log) > max_log_chars else rec.error_log
            sections.append(f"  Log (últimos chars):\n```\n{log_excerpt}\n```")
            sections.append("")

        return "\n".join(sections)

    def format_hints_compact(self) -> str:
        """Versão compacta dos hints — para o StepsAgent na 1ª geração após erros anteriores."""
        if not self._all_hints:
            return ""
        lines = [f"  - {h}" for h in self._all_hints]
        return f"## ⚠️  Erros conhecidos deste repositório — evite repetir:\n" + "\n".join(lines) + "\n\n"
