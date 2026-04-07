"""
RubyStepsAgent — Geração especializada de step definitions para Ruby/Cucumber.

Características:
- Suporte para RSpec, Minitest e Cucumber puro
- Validação pré-geração de sintaxe Ruby
- Extração automática de gems do Gemfile.lock
- Prompts otimizados para Ruby idiomático
- Detecção de gems HTTP (HTTParty, RestClient, Faraday)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agents.base_agent import BaseAgent
from src.agents.planning_agent import ExecutionPlan
from src.core.dependency_extractor import DependencyExtractor
from src.core.language_validators import validate_code, ValidationSeverity
from src.utils.code_extractor import extract_code
from src.utils.logger import log


class RubyStepsAgent(BaseAgent):
    """Agente especializado em gerar step definitions Ruby."""
    
    SYSTEM_PROMPT = r"""You are an expert Ruby developer specialized in Cucumber BDD testing.

Your task is to generate step definition methods for Cucumber scenarios in Ruby.

## CRITICAL RULES - Ruby Syntax:

1. **Step definitions**: Use Ruby blocks with parameters:
   ```ruby
   Given('pattern with {{string}}') do |param|
     # implementation
   end
   ```

2. **NO TypeScript/JavaScript/Java syntax**:
   ❌ FORBIDDEN: `import {{{{ Given }}}} from '@cucumber/cucumber'`
   ❌ FORBIDDEN: `const variable =`
   ❌ FORBIDDEN: `let variable =`
   ❌ FORBIDDEN: `public void methodName()`
   ❌ FORBIDDEN: Arrow functions `() => {{}}`
   ❌ FORBIDDEN: Semicolons at end of lines
   
3. **Ruby patterns**:
   ✅ Instance variables: `@base_url`, `@response`
   ✅ String interpolation: `"#{{{{@base_url}}}}/api/users"`
   ✅ Blocks: `do |param| ... end`
   ✅ Symbols: `:get`, `:post`
   ✅ Ruby methods: `.each`, `.map`, `.select`

4. **HTTP requests**: Use the gem available in dependencies:
   - If HTTParty: `@response = HTTParty.get("#{{{{@base_url}}}}/endpoint")`
   - If RestClient: `@response = RestClient.get("#{{{{@base_url}}}}/endpoint")`
   - If Faraday: `@response = Faraday.get("#{{{{@base_url}}}}/endpoint")`

5. **Assertions**: Use RSpec expectations or standard assertions:
   - RSpec: `expect(@response.code).to eq(200)`
   - Minitest: `assert_equal 200, @response.code`
   - Test::Unit: `assert_equal(200, @response.code)`

6. **NEVER use placeholder code**:
   ❌ FORBIDDEN: `# TODO: implement`
   ❌ FORBIDDEN: `pending "implementation"`
   ❌ FORBIDDEN: `raise "Not implemented"`
   ✅ REQUIRED: Full, executable implementation

7. **File structure**:
   ```ruby
   # Requires at top
   require 'httparty'
   require 'json'
   
   # Step definitions
   Given('...') do
     # implementation
   end
   
   When('...') do
     # implementation
   end
   ```

8. **Common patterns**:
   - Parse JSON: `JSON.parse(@response.body)`
   - Access hash: `data['key']` or `data[:key]`
   - String methods: `.strip`, `.downcase`, `.include?`

## Response Format:
- Output ONLY Ruby code
- NO markdown code blocks (no ```)
- NO explanations
- Start with requires, then step definitions
- Complete, runnable file

{dependencies}

{examples}
"""
    
    def __init__(self, llm: Any, timeout_seconds: Optional[int] = None):
        """
        Inicializa agente Ruby.
        
        Args:
            llm: Instância do LLM
            timeout_seconds: Timeout para chamadas LLM
        """
        super().__init__(llm, tools=[], system_prompt="", timeout_seconds=timeout_seconds)
        self.dep_extractor = DependencyExtractor()
    
    def generate(self, plan: ExecutionPlan) -> str:
        """
        Gera step definitions Ruby completas.
        
        Args:
            plan: ExecutionPlan com contexto do projeto
            
        Returns:
            Código Ruby completo e validado
        """
        log.info(f"  💎 RubyAgent: gerando {len(plan.steps_to_implement)} steps...")
        
        # 1. Extrair gems
        deps = self.dep_extractor.extract(Path(plan.snapshot_path), "ruby")
        deps_text = self.dep_extractor.format_for_prompt(deps)
        
        # 2. Detectar gems relevantes
        http_gem = self._detect_http_gem(deps)
        assertion_style = self._detect_assertion_style(deps)
        log.info(f"  📦 HTTP gem: {http_gem}, Assertions: {assertion_style}")
        
        # 3. Construir exemplos
        examples = self._build_examples(http_gem, assertion_style)
        
        # 4. System prompt
        system_prompt = self.SYSTEM_PROMPT.format(
            dependencies=deps_text,
            examples=examples
        )
        
        # 5. Prefill com requires e primeira step
        prefill = self._build_prefill(plan, http_gem, assertion_style)
        log.info(f"  📝 Prefill: {len(prefill.splitlines())} linhas")
        
        # 6. User message
        user_message = self._build_user_message(plan)
        
        # 7. Gerar via LLM
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message),
            AIMessage(content=prefill),
        ]
        
        response = self.llm.invoke(messages)
        continuation = response.content.strip()
        
        # 8. Limpar markdown se necessário
        continuation = re.sub(r"```ruby\n?", "", continuation)
        continuation = re.sub(r"```\n?", "", continuation)
        
        # 9. Montar código completo
        generated = prefill + continuation
        
        log.info(f"  📄 Código gerado: {len(generated.splitlines())} linhas")
        
        # 10. VALIDAÇÃO
        validation_result = validate_code(generated, "ruby")
        if not validation_result["valid"]:
            log.error(f"  ❌ Validação falhou: {validation_result['summary']}")
            for issue in [i for i in validation_result["issues"] if i.severity == ValidationSeverity.ERROR]:
                log.error(f"     • L{issue.line}: {issue.message}")
            log.warning("  ⚠️  Retornando código com problemas")
        else:
            log.info(f"  ✅ Código Ruby validado com sucesso")
        
        return generated
    
    def _detect_http_gem(self, deps: List) -> str:
        """Detecta gem HTTP disponível."""
        dep_names = " ".join(d.name.lower() for d in deps)
        
        if "httparty" in dep_names:
            return "httparty"
        elif "rest-client" in dep_names or "rest_client" in dep_names:
            return "rest-client"
        elif "faraday" in dep_names:
            return "faraday"
        else:
            return "net/http"  # Standard library
    
    def _detect_assertion_style(self, deps: List) -> str:
        """Detecta estilo de assertions."""
        dep_names = " ".join(d.name.lower() for d in deps)
        
        if "rspec" in dep_names:
            return "rspec"
        elif "minitest" in dep_names:
            return "minitest"
        else:
            return "test-unit"
    
    def _build_prefill(self, plan: ExecutionPlan, http_gem: str, assertion_style: str) -> str:
        """Constrói prefill com requires e primeira step."""
        lines = []
        
        # Requires
        if http_gem == "httparty":
            lines.append("require 'httparty'")
        elif http_gem == "rest-client":
            lines.append("require 'rest-client'")
        elif http_gem == "faraday":
            lines.append("require 'faraday'")
        else:
            lines.append("require 'net/http'")
            lines.append("require 'uri'")
        
        lines.append("require 'json'")
        lines.append("")
        
        # Primeira step (não fechada)
        if plan.steps_to_implement:
            first_step_text = plan.steps_to_implement[0]  # Ex: "Given I am on the homepage"
            # Parseia keyword e pattern do texto
            keyword, pattern = self._parse_step_text(first_step_text)
            
            # Extrair parâmetros
            params = self._extract_parameters(pattern)
            params_str = ", ".join(f"|{p}|" for p in params)
            if params_str:
                params_str = f" {params_str}"
            
            lines.append(f"{keyword}('{pattern}') do{params_str}")
        
        return "\n".join(lines)
    
    def _parse_step_text(self, step_text: str) -> tuple[str, str]:
        """
        Parseia um step text como 'Given I am on the homepage' e retorna (keyword, pattern).
        
        Args:
            step_text: Ex: "Given I am on the homepage"
            
        Returns:
            Tuple (keyword, pattern): Ex: ("Given", "I am on the homepage")
        """
        match = re.match(r"^(Given|When|Then|And|But)\s+(.+)$", step_text.strip(), re.IGNORECASE)
        if match:
            keyword = match.group(1).capitalize()
            pattern = match.group(2).strip()
            return keyword, pattern
        # Fallback: sem keyword, retorna como Given
        return "Given", step_text.strip()
    
    def _extract_parameters(self, pattern: str) -> List[str]:
        """Extrai parâmetros do pattern."""
        params = []
        for match in re.finditer(r"\{(\w+)\}", pattern):
            param_name = match.group(1).lower()
            # Snake case
            param_name = re.sub(r"([A-Z])", r"_\1", param_name).lower().strip("_")
            params.append(param_name)
        return params
    
    def _build_user_message(self, plan: ExecutionPlan) -> str:
        """Constrói user message."""
        return f"""Complete the Ruby step definitions file.

FEATURE FILE:
{plan.feature_content}

I've started the file with requires and the first step definition.
Continue from there and implement ALL steps ({len(plan.steps_to_implement)} total).

CRITICAL:
- Implement FULL logic - no placeholders or pending
- Use Ruby idioms (blocks, symbols, string interpolation)
- Store data in instance variables (@response, @data, etc)
- Use proper assertions for the testing framework

Continue the code:"""
    
    def _build_examples(self, http_gem: str, assertion_style: str) -> str:
        """Constrói exemplos de código."""
        examples = ["CODE EXAMPLES:"]
        examples.append("")
        
        # HTTP examples
        if http_gem == "httparty":
            examples.append("# Making HTTP requests:")
            examples.append('@response = HTTParty.get("#{@base_url}/api/users")')
            examples.append("@data = JSON.parse(@response.body)")
            examples.append("")
        elif http_gem == "rest-client":
            examples.append("# Making HTTP requests:")
            examples.append('@response = RestClient.get("#{@base_url}/api/users")')
            examples.append("@data = JSON.parse(@response.body)")
            examples.append("")
        
        # Assertion examples
        if assertion_style == "rspec":
            examples.append("# Assertions:")
            examples.append("expect(@response.code).to eq(200)")
            examples.append("expect(@data['name']).to eq('John')")
        elif assertion_style == "minitest":
            examples.append("# Assertions:")
            examples.append("assert_equal 200, @response.code")
            examples.append("assert_equal 'John', @data['name']")
        
        return "\n".join(examples)
