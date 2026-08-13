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

    _CONTAINER_PREFIX_RE = re.compile(r"^[^\|]+\|\s*")

    _PATTERNS: List[tuple] = [
        # ── Ruby (formato Cucumber: exceção entre parênteses ao final, multilinha) ──
        (re.compile(r"undefined local variable or method [`'\"]?([A-Za-z_][\w?!]*)[`'\"]?[\s\S]{0,400}?\(NameError\)", re.IGNORECASE),
         "ruby_name_error",
         lambda m: {
             "method": m.group(1),
             "hint": f"NameError: '{m.group(1)}' is undefined — likely a missing World/support helper.",
             "fix": f"Define/require '{m.group(1)}' from the project's support files (env.rb/helpers); do not redefine existing World helpers.",
         }),

        (re.compile(r"undefined method [`'\"]?([A-Za-z_][\w?!]*)[`'\"]?[\s\S]{0,400}?\(NoMethodError\)", re.IGNORECASE),
         "ruby_method_error",
         lambda m: {
             "method": m.group(1),
             "hint": f"NoMethodError: '{m.group(1)}' is not available in this scope.",
             "fix": f"Call '{m.group(1)}' on the correct receiver or use the project's existing helper; do not invent the method.",
         }),

        # ── Node / TypeScript ──────────────────────────────────────────────
        (re.compile(r"Cannot find module ['\"]([^'\"]+)['\"]", re.IGNORECASE),
         "missing_module",
         lambda m: {
             "module": m.group(1),
             "hint": f"Do not import '{m.group(1)}' — module not installed.",
             "fix": f"Remove the import for '{m.group(1)}' and use only available modules.",
         }),

        (re.compile(r"error TS(\d+): (.{0,200})", re.IGNORECASE),
         "typescript_error",
         lambda m: {
             "code": m.group(1),
             "message": m.group(2).strip(),
             "hint": f"TypeScript error TS{m.group(1)}: {m.group(2).strip()[:100]}",
             "fix": f"Fix the TypeScript compilation error: {m.group(2).strip()}",
         }),

        (re.compile(r"SyntaxError: (.{0,200})", re.IGNORECASE),
         "syntax_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"SyntaxError: {m.group(1).strip()[:100]}",
             "fix": f"Fix the syntax error: {m.group(1).strip()}",
         }),

        (re.compile(
            r"(unexpected end-of-input|unterminated .{0,80}?end of file|end-of-file|expecting end)",
            re.IGNORECASE,
        ),
         "truncated_code",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": "The generated code appears truncated/incomplete.",
             "fix": "Regenerate a complete, syntactically valid file instead of appending more partial code.",
         }),

        (re.compile(r"ReferenceError: (.{0,200})", re.IGNORECASE),
         "reference_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"ReferenceError: '{m.group(1).strip()[:100]}' — symbol not imported.",
             "fix": (
                 f"Add the correct import for '{m.group(1).strip()[:80]}'. "
                 f"If it is BeforeAll/AfterAll/Given/When/Then, import it from '@cucumber/cucumber'."
             ),
         }),

        (re.compile(r"(\w+) is not defined", re.IGNORECASE),
         "not_defined",
         lambda m: {
             "symbol": m.group(1),
             "hint": f"'{m.group(1)}' is used without an import — it is not defined.",
             "fix": f"Add the import for '{m.group(1)}' from the correct module.",
         }),

        (re.compile(r"TypeError: (.{0,200})", re.IGNORECASE),
         "type_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"Runtime TypeError: {m.group(1).strip()[:100]}",
             "fix": f"Fix: {m.group(1).strip()}",
         }),

        (re.compile(r"AssertionError\s+\[ERR_ASSERTION\]:\s*(.{0,200})", re.IGNORECASE),
         "node_assertion_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"Node assertion failed: {m.group(1).strip()[:100]}",
             "fix": f"Fix the assertion/data handling that produced: {m.group(1).strip()}",
         }),

        (re.compile(
            r"(?:memory\.table|reading ['\"]table['\"]|Should have one row in data table|\bdata table\b)",
            re.IGNORECASE,
        ),
         "cucumber_data_table",
         lambda m: {
             "message": m.group(0).strip(),
             "hint": "Cucumber data table handling is wrong; use the table argument API directly.",
             "fix": "Use the DataTable argument passed to the step, e.g. raw()/hashes(), instead of memory.table or guessed row shapes.",
         }),

        # ── Cucumber undefined steps ───────────────────────────────────────
        (re.compile(r"Undefined\. Implement with the following snippet", re.IGNORECASE),
         "undefined_steps",
         lambda m: {
             "hint": "There are undefined steps. Every step must have a real implementation.",
             "fix": "Implement all steps listed in the scenario with real logic.",
         }),

        (re.compile(r"You can implement step definitions for undefined steps", re.IGNORECASE),
         "undefined_steps_alt",
         lambda m: {
             "hint": "Undefined steps detected by Cucumber.",
             "fix": "Implement every step using the exact text patterns from the .feature file.",
         }),

        (re.compile(
            r"(step definitions? amb[ií]guas?|ambiguous step definitions|concrete feature step .*multiple|m[úu]ltiplos matches)",
            re.IGNORECASE | re.DOTALL,
        ),
         "step_definition_ambiguous",
         lambda m: {
             "message": m.group(0).strip()[:240],
             "hint": "Cucumber step definitions overlap; one concrete feature step matches multiple step definitions.",
             "fix": "Narrow the broad/parameterized regex so each concrete feature step matches exactly one definition.",
         }),

        (re.compile(
            r"(?:Ambiguous match of .{0,500}?\(Cucumber::Ambiguous\)|Cucumber::Ambiguous)",
            re.IGNORECASE | re.DOTALL,
        ),
         "step_definition_ambiguous",
         lambda m: {
             "message": m.group(0).strip()[:240],
             "hint": "Cucumber step definitions overlap; one concrete feature step matches multiple step definitions.",
             "fix": "Remove duplicate step definitions or narrow the broad/parameterized regex so each concrete feature step matches exactly one definition.",
         }),

        (re.compile(r"return\s+['\"]pending['\"]", re.IGNORECASE),
         "pending_step",
         lambda m: {
             "hint": "Never use 'return \"pending\"' — implement the real step logic.",
             "fix": "Remove 'return \"pending\"' and implement the full logic using the available helpers.",
         }),

        # ── Java ───────────────────────────────────────────────────────────
        (re.compile(r"package ([^\s;]+) does not exist", re.IGNORECASE),
         "java_missing_package",
         lambda m: {
             "package": m.group(1),
             "hint": f"Do not use package '{m.group(1)}' — it is not on the classpath.",
             "fix": f"Remove the import for package '{m.group(1)}'.",
         }),

        (re.compile(r"cannot find symbol\s*\n?\s*symbol\s*:\s*(.{0,100})", re.IGNORECASE | re.DOTALL),
         "java_missing_symbol",
         lambda m: {
             "symbol": m.group(1).strip()[:80],
             "hint": f"Symbol not found: {m.group(1).strip()[:80]}",
             "fix": f"Fix the symbol reference: {m.group(1).strip()[:80]}",
         }),

        (re.compile(r"(\w+)\s*\(\)\s+in\s+.+\s+cannot override\s+\1\s*\(\)\s+in\s+java\.lang\.Object", re.IGNORECASE),
         "java_reserved_method",
         lambda m: {
             "method": m.group(1),
             "hint": f"Java helper method '{m.group(1)}()' collides with final java.lang.Object method.",
             "fix": f"Rename helper method '{m.group(1)}()' to a project-specific name such as '{m.group(1)}ForStep()'.",
         }),

        (re.compile(r"incompatible types:\s*(.+?)\s+cannot be converted to\s+(.+)", re.IGNORECASE),
         "java_type_mismatch",
         lambda m: {
             "from_type": m.group(1).strip(),
             "to_type": m.group(2).strip(),
             "hint": f"Java type mismatch: {m.group(1).strip()} cannot be converted to {m.group(2).strip()}",
             "fix": "Use the actual domain type expected by the project API; do not guess wrapper/user types.",
         }),

        (re.compile(r"void cannot be dereferenced", re.IGNORECASE),
         "java_void_dereference",
         lambda m: {
             "hint": "A Java method returning void is being chained/dereferenced.",
             "fix": "Split the call into statements or use the correct method that returns a value.",
         }),

        (re.compile(r"constructor\s+([A-Za-z_]\w*)\s+in class\s+.+?\s+cannot be applied to given types", re.IGNORECASE | re.DOTALL),
         "java_constructor_mismatch",
         lambda m: {
             "constructor": m.group(1),
             "hint": f"Constructor arguments for {m.group(1)} do not match the project's dependency version.",
             "fix": f"Inspect the available constructor/API for {m.group(1)} and use the supported signature.",
         }),

        # ── Ruby ───────────────────────────────────────────────────────────
        (re.compile(r"cannot load such file -- ([^\s\n]+)", re.IGNORECASE),
         "ruby_missing_gem",
         lambda m: {
             "gem": m.group(1),
             "hint": f"Do not require '{m.group(1)}' — gem not installed.",
             "fix": f"Remove the require for '{m.group(1)}' and use only gems declared in the Gemfile.",
         }),

        (re.compile(r"NoMethodError: undefined method ['\"]([^'\"]+)['\"]", re.IGNORECASE),
         "ruby_method_error",
         lambda m: {
             "method": m.group(1),
             "hint": f"Method '{m.group(1)}' does not exist.",
             "fix": f"Remove or fix the use of '{m.group(1)}'.",
         }),

        (re.compile(r"undefined local variable or method [`'\"]([^`'\"]+)[`'\"].*?\(NameError\)", re.IGNORECASE | re.DOTALL),
         "ruby_name_error",
         lambda m: {
             "name": m.group(1),
             "message": f"undefined local variable or method {m.group(1)}",
             "hint": f"Ruby name '{m.group(1)}' is undefined in the failing scope.",
             "fix": f"Define '{m.group(1)}' in the correct scope or use the project helper that already exists.",
         }),

        (re.compile(r"uninitialized constant\s+([A-Za-z_:][A-Za-z0-9_:]*)\s*(?:\(NameError\))?", re.IGNORECASE),
         "ruby_uninitialized_constant",
         lambda m: {
             "constant": m.group(1),
             "message": f"uninitialized constant {m.group(1)}",
             "hint": f"Ruby constant '{m.group(1)}' is not loaded/defined in the Cucumber runtime.",
             "fix": f"Remove or replace '{m.group(1)}' with a loaded project model/helper; do not assume namespaces from context snippets are autoloaded.",
         }),

        (re.compile(r"RSpec::Expectations::ExpectationNotMetError(?::\s*(.{0,200}))?", re.IGNORECASE),
         "rspec_expectation",
         lambda m: {
             "message": (m.group(1) or "").strip(),
             "hint": "RSpec expectation failed; the step ran but asserted the wrong state/output.",
             "fix": "Fix the command/output/state assertion using the project's test helpers and actual result shape.",
         }),

        (re.compile(
            r"(stale element reference|element is not attached to the page document|StaleElementReferenceError)",
            re.IGNORECASE,
        ),
         "selenium_stale_element",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": "Selenium stale element: the DOM changed and a cached element/native node was reused.",
             "fix": "Re-find the Capybara/Selenium element immediately before using it; do not reuse elements captured before a DOM update.",
         }),

        (re.compile(
            r"(Failed to read the 'localStorage' property from 'Window': Storage is disabled inside 'data:' URLs|Storage is disabled inside 'data:' URLs)",
            re.IGNORECASE,
        ),
         "selenium_storage_unavailable",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": "Browser storage was accessed before the app page was loaded.",
             "fix": "Do not call localStorage/sessionStorage in Before/After hooks before visit; clear storage only after visiting the app URL, or reset the Capybara session.",
         }),

        (re.compile(
            r"(?:invalid argument[\s\S]{0,500}?\(Selenium::WebDriver::Error::InvalidArgumentError\)|Selenium::WebDriver::Error::InvalidArgumentError)",
            re.IGNORECASE,
        ),
         "selenium_invalid_argument",
         lambda m: {
             "message": m.group(0).strip()[:240],
             "hint": "Selenium rejected an invalid argument, commonly an invalid navigation URL/path.",
             "fix": "Fix the first failed navigation/browser step: do not pass display names such as `TodoMVC` directly to Selenium; map them to a real app URL/path or use the project's visit helper.",
         }),

        (re.compile(
            r"(?:Ambiguous match, found \d+ elements matching .{0,400}?\(Capybara::Ambiguous\)|Capybara::Ambiguous)",
            re.IGNORECASE | re.DOTALL,
        ),
         "capybara_ambiguous",
         lambda m: {
             "message": m.group(0).strip()[:240],
             "hint": "Capybara matched multiple visible elements for one locator.",
             "fix": "Narrow the Capybara scope/selector for the first failed step; avoid `within('body')`, prefer the actual main content container, and use `match: :prefer_exact` or a precise CSS selector for duplicated fields.",
         }),

        (re.compile(
            r"(Unable to find\s+(?:css|xpath|field|link|button)\s+['\"]?([^'\"\n]+)['\"]?.{0,400}?\(Capybara::ElementNotFound\)|Capybara::ElementNotFound)",
            re.IGNORECASE | re.DOTALL,
        ),
         "capybara_element_not_found",
         lambda m: {
             "selector": (m.group(2) if m.lastindex and m.lastindex >= 2 else "").strip(),
             "message": m.group(0).strip()[:240],
             "hint": "Capybara could not find the requested element/selector.",
             "fix": "Use a selector that exists in the snapshot's actual DOM/layout; do not invent containers such as `#main-content`.",
         }),

        (re.compile(r"^\s*[^:\n]+\.rb:\d+:\d+:\s*[CWEF]:\s+([A-Za-z]+/[A-Za-z0-9_]+):\s*(.{0,200})", re.IGNORECASE | re.MULTILINE),
         "rubocop_lint",
         lambda m: {
             "cop": m.group(1),
             "message": m.group(2).strip(),
             "hint": f"RuboCop violation {m.group(1)}: {m.group(2).strip()[:100]}",
             "fix": f"Fix RuboCop style issue {m.group(1)} before running Docker.",
         }),

        (re.compile(
            r"(?:\brubocop\b|\.rb:\d+:\d+:).{0,240}\b(Layout|Style|Lint|Metrics|Naming|Security)/([A-Za-z0-9_]+)",
            re.IGNORECASE | re.DOTALL,
        ),
         "rubocop_lint",
         lambda m: {
             "cop": f"{m.group(1)}/{m.group(2)}",
             "hint": f"RuboCop reported {m.group(1)}/{m.group(2)}.",
             "fix": f"Apply the RuboCop formatting/style fix for {m.group(1)}/{m.group(2)}.",
         }),

        # ── Genérico ───────────────────────────────────────────────────────
        (re.compile(r"AssertionError: (.{0,200})", re.IGNORECASE),
         "assertion_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"Assertion failed: {m.group(1).strip()[:100]}",
             "fix": f"Check the assertion logic: {m.group(1).strip()}",
         }),

        # ── Docker / Build ─────────────────────────────────────────────────
        (re.compile(r"Error response from daemon: (.+)", re.IGNORECASE),
         "docker_daemon_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"Docker error: {m.group(1).strip()[:100]}",
             "fix": f"Fix the Docker build issue: {m.group(1).strip()}",
         }),

        (re.compile(r"npm ERR! (.{0,200})", re.IGNORECASE),
         "npm_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"npm error: {m.group(1).strip()[:100]}",
             "fix": f"Fix the npm/package.json issue: {m.group(1).strip()}",
         }),

        (re.compile(r"E: Unable to locate package (.+)", re.IGNORECASE),
         "apt_package_error",
         lambda m: {
             "package": m.group(1).strip(),
             "hint": f"APT package not found: {m.group(1).strip()}",
             "fix": f"Remove or fix the APT package: {m.group(1).strip()}",
         }),

        # ── Node / Promise / Async ─────────────────────────────────────────
        (re.compile(r"UnhandledPromiseRejectionWarning: (.+)", re.IGNORECASE),
         "promise_rejection",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"Promise rejected: {m.group(1).strip()[:100]}",
             "fix": f"Add await or .catch() to handle: {m.group(1).strip()}",
         }),

        (re.compile(r"Error: listen EADDRINUSE[:\s]+(.+)", re.IGNORECASE),
         "port_in_use",
         lambda m: {
             "address": m.group(1).strip(),
             "hint": f"Port in use: {m.group(1).strip()}",
             "fix": "Use a different port or stop the existing process.",
         }),

        (re.compile(r"Error: connect ECONNREFUSED (.+)", re.IGNORECASE),
         "connection_refused",
         lambda m: {
             "address": m.group(1).strip(),
             "hint": f"Connection refused: {m.group(1).strip()}",
             "fix": f"Check whether the service is running at {m.group(1).strip()}",
         }),

        # ── Java Runtime ───────────────────────────────────────────────────
        (re.compile(r"java\.lang\.(\w+Exception): (.+)", re.IGNORECASE),
         "java_runtime_error",
         lambda m: {
             "exception": m.group(1),
             "message": m.group(2).strip(),
             "hint": f"Java {m.group(1)}: {m.group(2).strip()[:100]}",
             "fix": f"Fix {m.group(1)}: {m.group(2).strip()}",
         }),

        (re.compile(r"\bat\s+([^\(\n]+)\(([^:\n]+\.java):(\d+)\)", re.IGNORECASE),
         "java_stack_trace",
         lambda m: {
             "method": m.group(1).strip(),
             "file": m.group(2).strip(),
             "line": m.group(3),
             "hint": f"Error at {m.group(2).strip()}:{m.group(3)} in method {m.group(1).strip()}",
             "fix": f"Check line {m.group(3)} of {m.group(2).strip()}",
         }),

        (re.compile(r"Caused by: (.+)", re.IGNORECASE),
         "java_caused_by",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"Root cause: {m.group(1).strip()[:100]}",
             "fix": f"Resolve the root cause: {m.group(1).strip()}",
         }),

        # ── Ruby / RSpec ───────────────────────────────────────────────────
        (re.compile(r"from (.+?):(\d+):in `(.+?)'", re.IGNORECASE),
         "ruby_stack_trace",
         lambda m: {
             "file": m.group(1).strip(),
             "line": m.group(2),
             "method": m.group(3).strip(),
             "hint": f"Error at {m.group(1).strip()}:{m.group(2)} in method '{m.group(3).strip()}'",
             "fix": f"Check line {m.group(2)} of {m.group(1).strip()}",
         }),

        (re.compile(r"Did you mean\?  (.+)", re.IGNORECASE),
         "ruby_suggestion",
         lambda m: {
             "suggestion": m.group(1).strip(),
             "hint": f"Ruby suggests: {m.group(1).strip()}",
             "fix": f"Try using: {m.group(1).strip()}",
         }),

        (re.compile(r"NameError: (.+)", re.IGNORECASE),
         "ruby_name_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"Undefined name: {m.group(1).strip()[:100]}",
             "fix": f"Define or import correctly: {m.group(1).strip()}",
         }),

        # ── Compilation Status ─────────────────────────────────────────────
        (re.compile(r"✓ Compilação:\s*✗", re.IGNORECASE),
         "compilation_failed",
         lambda m: {
             "hint": "Compilation failed — the code does not compile.",
             "fix": "Fix compilation errors before running tests.",
         }),

        (re.compile(r"✓ Cenário passou\?:\s*✗", re.IGNORECASE),
         "test_failed",
         lambda m: {
             "hint": "Tests failed — the scenario did not pass.",
             "fix": "Fix the step logic so the tests pass.",
         }),

        # ── Network / Timeout ──────────────────────────────────────────────
        (re.compile(r"ETIMEDOUT", re.IGNORECASE),
         "timeout_error",
         lambda m: {
             "hint": "Network operation timed out.",
             "fix": "Increase the timeout or check connectivity.",
         }),

        (re.compile(r"\[TIMEOUT\s+\d+s\]|rc=-1|timed out", re.IGNORECASE),
         "infra_timeout",
         lambda m: {
             "hint": "Execution aborted because of an infrastructure timeout.",
             "fix": "Rerun Docker without changing the code and verify services/resources.",
         }),

        (re.compile(r"ENOTFOUND", re.IGNORECASE),
         "dns_error",
         lambda m: {
             "hint": "DNS domain not found.",
             "fix": "Check the URL or service availability.",
         }),

        # ── Fallback genérico (última prioridade) ──────────────────────────
        (re.compile(r"Error: (.{0,200})", re.IGNORECASE),
         "generic_error",
         lambda m: {
             "message": m.group(1).strip(),
             "hint": f"Generic error: {m.group(1).strip()[:100]}",
             "fix": f"Fix: {m.group(1).strip()}",
         }),
    ]

    _PRIORITY_ORDER = [
        # Steps não implementados (maior prioridade - evita desperdício)
        "pending_step", "undefined_steps", "undefined_steps_alt",
        "step_definition_ambiguous",
        
        # Erros de dependências/módulos
        "missing_module", "java_missing_package", "ruby_missing_gem",
        
        # Erros de compilação
        "compilation_failed", "truncated_code", "typescript_error", "syntax_error",
        "rubocop_lint",
        
        # Erros de referência/definição
        "reference_error", "not_defined", "ruby_name_error", "ruby_uninitialized_constant", "java_missing_symbol",
        "java_reserved_method",
        
        # Erros de runtime
        "cucumber_data_table",
        "qavajs_data_table",  # legacy alias from older runs
        "type_error", "promise_rejection", "java_runtime_error", "ruby_method_error",
        "selenium_invalid_argument",
        "capybara_ambiguous", "capybara_element_not_found",
        "java_type_mismatch", "java_void_dereference", "java_constructor_mismatch",
        
        # Erros de rede/conectividade
        "port_in_use", "connection_refused", "timeout_error", "infra_timeout", "dns_error",
        
        # Falhas de teste
        "test_failed", "assertion_error", "node_assertion_error", "rspec_expectation",

        # Stack traces e sugestões (localização/evidência, não causa primária)
        "java_stack_trace", "ruby_stack_trace", "java_caused_by", "ruby_suggestion",
        
        # Erros de build/infra
        "docker_daemon_error", "npm_error", "apt_package_error",
        
        # Genéricos (menor prioridade)
        "generic_error",
    ]

    def __init__(self, error_log: str):
        self.raw = error_log
        self.categories: Dict[str, List[dict]] = {}
        self.hints: List[str] = []
        self.fixes: List[str] = []
        self.undefined_step_snippets: List[str] = []
        self._analyze()
        self.undefined_step_snippets = self._extract_undefined_step_snippets()

    def _analyze(self):
        seen_hints: set = set()
        seen_fixes: set = set()

        for pattern, category, extractor in self._PATTERNS:
            for match in pattern.finditer(self.raw):
                try:
                    info = extractor(match)
                except Exception:
                    continue
                if category == "generic_error" and re.search(
                    r'database\s+["\']?[^"\'\n]+["\']?\s+already exists',
                    info.get("message", ""),
                    re.IGNORECASE,
                ):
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
        lines = ["## Structured error analysis:"]

        if self.missing_modules:
            lines.append("\n### Missing modules/packages (remove these imports):")
            for mod in self.missing_modules:
                lines.append(f"  - `{mod}` — not installed, do not use it")

        if "reference_error" in self.categories or "not_defined" in self.categories:
            lines.append("\n### Unimported symbols (ReferenceError / is not defined):")
            for info in self.categories.get("reference_error", [])[:3]:
                lines.append(f"  - {info.get('message','')[:120]}")
            for info in self.categories.get("not_defined", [])[:3]:
                lines.append(f"  - '{info.get('symbol','')}' is not defined — add the correct import")

        if "typescript_error" in self.categories:
            lines.append("\n### TypeScript compilation errors:")
            for info in self.categories["typescript_error"][:3]:
                lines.append(f"  - TS{info.get('code','?')}: {info.get('message','')[:120]}")

        if "rubocop_lint" in self.categories:
            lines.append("\n### Ruby lint/style errors (RuboCop):")
            for info in self.categories["rubocop_lint"][:4]:
                cop = info.get("cop", "RuboCop")
                message = info.get("message", "")
                lines.append(f"  - {cop}: {message[:120]}")

        if "syntax_error" in self.categories:
            lines.append("\n### Syntax errors:")
            for info in self.categories["syntax_error"][:2]:
                lines.append(f"  - {info.get('message','')[:120]}")

        if "truncated_code" in self.categories:
            lines.append("\n### Truncated/incomplete code:")
            lines.append("  - The file ended before Ruby/JS/Java syntax was closed.")
            lines.append("  - Regenerate a complete file; do not append another partial tail.")

        if "java_missing_symbol" in self.categories:
            lines.append("\n### Java missing symbols:")
            for info in self.categories["java_missing_symbol"][:4]:
                lines.append(f"  - {info.get('symbol','')[:120]}")

        if "ruby_uninitialized_constant" in self.categories:
            lines.append("\n### Ruby uninitialized constants:")
            for info in self.categories["ruby_uninitialized_constant"][:2]:
                constant = info.get("constant", "")
                lines.append(f"  - `{constant}` is not loaded/defined in the Cucumber runtime.")
            lines.append("  - Prefer loaded ActiveRecord models/helpers; do not assume namespaces from context snippets are autoloaded.")

        java_api_categories = [
            "java_reserved_method",
            "java_type_mismatch",
            "java_void_dereference",
            "java_constructor_mismatch",
        ]
        if any(category in self.categories for category in java_api_categories):
            lines.append("\n### Java API/typing errors:")
            for category in java_api_categories:
                for info in self.categories.get(category, [])[:2]:
                    lines.append(f"  - {info.get('hint', info.get('message', category))[:140]}")

        if "undefined_steps" in self.categories or "undefined_steps_alt" in self.categories:
            lines.append("\n### Undefined steps reported by Cucumber:")
            lines.append("  - Make sure ALL requested steps have a real implementation")
            if self.undefined_step_snippets:
                lines.append("  - Use the suggested signatures below as an initial hint:")
                for snippet in self.undefined_step_snippets[:3]:
                    lines.append("```")
                    lines.append(snippet)
                    lines.append("```")

        if "type_error" in self.categories:
            lines.append("\n### Runtime type errors:")
            for info in self.categories["type_error"][:2]:
                lines.append(f"  - {info.get('message','')[:120]}")

        if "assertion_error" in self.categories:
            lines.append("\n### Assertion errors:")
            for info in self.categories["assertion_error"][:2]:
                lines.append(f"  - {info.get('message','')[:120]}")

        if "node_assertion_error" in self.categories:
            lines.append("\n### Node assertion errors:")
            for info in self.categories["node_assertion_error"][:2]:
                lines.append(f"  - {info.get('message','')[:120]}")

        if "rspec_expectation" in self.categories:
            lines.append("\n### RSpec expectation failures:")
            for info in self.categories["rspec_expectation"][:2]:
                message = info.get("message", "")
                lines.append(f"  - {message[:120] if message else 'Expectation did not match observed output/state'}")

        data_table_items = (
            self.categories.get("cucumber_data_table", [])
            + self.categories.get("qavajs_data_table", [])
        )
        if data_table_items:
            lines.append("\n### Cucumber data table errors:")
            lines.append("  - Use the DataTable object passed into the step; do not read memory.table")
            lines.append("  - Prefer dataTable.raw() for matrix rows or dataTable.hashes() for header-based rows")

        if "capybara_ambiguous" in self.categories:
            lines.append("\n### Capybara selector ambiguity:")
            lines.append("  - The locator matched more than one visible field/element.")
            lines.append("  - Narrow the scope to the real content area instead of `body`.")
            lines.append("  - For duplicated fields, prefer exact locators such as `match: :prefer_exact` or a CSS id selector.")

        if "capybara_element_not_found" in self.categories:
            lines.append("\n### Capybara element not found:")
            for info in self.categories["capybara_element_not_found"][:2]:
                selector = info.get("selector", "")
                if selector:
                    lines.append(f"  - Missing selector/locator: `{selector}`")
            lines.append("  - Inspect/reuse the actual layout selector; do not invent `#main-content` or other containers.")

        if "selenium_invalid_argument" in self.categories:
            lines.append("\n### Selenium invalid argument:")
            lines.append("  - Selenium rejected an argument, commonly because a browser navigation target is not a valid URL/path.")
            lines.append("  - Fix the first failed navigation/browser step; downstream skipped steps are not the root cause.")

        if "step_definition_ambiguous" in self.categories:
            lines.append("\n### Cucumber step-definition ambiguity:")
            lines.append("  - One feature step matched multiple step definitions.")
            lines.append("  - Keep specific steps exact and narrow broad regexes with negative lookahead or exact alternatives.")
            lines.append("  - For page placeholders, prefer a pattern like `Then(/^I should be on the (?!password reset page)(.+)$/)`.")

        lines.append("\n### What you should do next:")
        for fix in self.fixes[:6]:
            lines.append(f"  - {fix}")

        return "\n".join(lines)

    def _extract_undefined_step_snippets(self) -> List[str]:
        snippets: List[str] = []
        lines = self.raw.splitlines()
        i = 0

        while i < len(lines):
            if "Undefined. Implement with the following snippet" not in lines[i]:
                i += 1
                continue

            i += 1
            snippet_lines: List[str] = []
            while i < len(lines):
                raw_line = lines[i]
                clean_line = self._CONTAINER_PREFIX_RE.sub("", raw_line).rstrip()
                stripped = clean_line.strip()

                if stripped.startswith("? ") or stripped.startswith("- ") or stripped.startswith("Failures:"):
                    break
                if re.match(r"^\d+\)\s+Scenario:", stripped):
                    break
                if not stripped:
                    if snippet_lines:
                        break
                    i += 1
                    continue

                if not snippet_lines and not re.match(r"^(Given|When|Then|And|But|@Given|@When|@Then)\b", stripped):
                    i += 1
                    continue

                snippet_lines.append(stripped)
                i += 1

            if snippet_lines:
                snippet = "\n".join(snippet_lines)
                if snippet not in snippets:
                    snippets.append(snippet)

        return snippets[:5]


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
        elif category in ("java_missing_symbol", "java_reserved_method"):
            symbol = item.get("symbol", "") or item.get("method", "") or item.get("hint", "")[:60]
            return f"{category}:{symbol}"
        elif category == "rubocop_lint":
            cop = item.get("cop", "")
            message = item.get("message", "")[:50]
            return f"rubocop_lint:{cop}:{message}"
        elif category in ("node_assertion_error", "assertion_error", "rspec_expectation"):
            message = item.get("message", "")[:80]
            message_norm = re.sub(r"\d+", "N", message)
            return f"{category}:{message_norm}"
        elif category in ("cucumber_data_table", "qavajs_data_table"):
            return "cucumber_data_table"
        elif category == "selenium_invalid_argument":
            return "selenium_invalid_argument"
        elif category in ("undefined_steps", "undefined_steps_alt"):
            return "undefined_steps"
        elif category in ("syntax_error", "truncated_code"):
            message = item.get("message", "")[:50]
            return f"{category}:{message}"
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
        
        lines = [f"Previous attempt history: {len(self._records)} attempt(s)"]
        
        # Erros por fingerprint (deduplicados)
        if self._error_fingerprints:
            lines.append("\nErrors observed:")
            for fingerprint, count in sorted(
                self._error_fingerprints.items(), key=lambda x: x[1], reverse=True
            )[:10]:
                count_str = f" (repeated {count}x)" if count > 1 else ""
                lines.append(f"  • {fingerprint}{count_str}")
        
        # Módulos inválidos (crítico para evitar repetição)
        if self._all_missing_modules:
            lines.append("\nInvalid modules/packages (never use these):")
            for mod in self._all_missing_modules[:8]:
                count = self._error_fingerprints.get(f"missing_module:{mod}", 1)
                lines.append(f"  • `{mod}` - tried {count}x and always failed")
        
        # Hints deduplicados (lições aprendidas)
        if self._deduplicated_hints:
            lines.append("\nLearned hints and prior fixes:")
            for hint in self._deduplicated_hints[:8]:
                lines.append(f"  • {hint[:150]}")

        recent_attempt_outcomes = []
        for record in self._records[-4:]:
            strategy = record.correction_strategy or record.phase
            outcome = (
                record.failure_reason
                or record.primary_blocker
                or record.analysis.primary_category
                or "unknown"
            )
            recent_attempt_outcomes.append(
                f"  • attempt {record.attempt} [{record.phase}] via `{strategy}` -> {outcome}"
            )
        if recent_attempt_outcomes:
            lines.append("\nRecent strategies and outcomes:")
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
                lines.append("\nRecent error messages:")
                for msg in last_errors:
                    lines.append(f"  • {msg}")
        
        result = "\n".join(lines)
        if len(result) > max_chars:
            result = result[:max_chars] + "\n[... additional errors omitted ...]"
        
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
            f"## Previous attempts ({len(self._records)} failure(s)):\n"
        ]

        # Módulos problemáticos acumulados
        if self._all_missing_modules:
            sections.append("### Invalid modules/packages detected in earlier attempts (never use):")
            for mod in self._all_missing_modules:
                sections.append(f"  - `{mod}`")
            sections.append("")

        # Hints únicos acumulados
        if self._all_hints:
            sections.append("### Recurring issues identified in earlier attempts:")
            for hint in self._all_hints[:10]:
                sections.append(f"  - {hint}")
            sections.append("")

        # Detalhe por tentativa (último log mais detalhado)
        for rec in self._records:
            sections.append(f"### Attempt {rec.attempt} [{rec.phase}] — {rec.timestamp[:19]}")
            if rec.analysis.primary_category:
                sections.append(f"  Primary category: {rec.analysis.primary_category}")
            # Log truncado para não inflar o prompt demais
            log_excerpt = rec.error_log[-max_log_chars:] if len(rec.error_log) > max_log_chars else rec.error_log
            sections.append(f"  Log excerpt:\n```\n{log_excerpt}\n```")
            sections.append("")

        return "\n".join(sections)

    def format_hints_compact(self) -> str:
        """Versão compacta dos hints — para o UnifiedStepsAgent após erros anteriores."""
        if not self._all_hints:
            return ""
        lines = [f"  - {h}" for h in self._all_hints]
        return "## Known repository pitfalls — avoid repeating them:\n" + "\n".join(lines) + "\n\n"
