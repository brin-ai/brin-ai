"""
NodeStepsAgent — Geração especializada de step definitions para TypeScript/JavaScript.

Características:
- Suporte para TypeScript e JavaScript
- Detecção automática de módulos ES6 vs CommonJS
- Validação pré-geração
- Extração de dependências do package.json
- Prompts otimizados para Node.js idiomático
- Suporte para axios, supertest, fetch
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


class NodeStepsAgent(BaseAgent):
    """Agente especializado em gerar step definitions TypeScript/JavaScript."""
    
    SYSTEM_PROMPT_TS = r"""You are an expert TypeScript developer specialized in Cucumber BDD testing.

Your task is to generate step definition functions for Cucumber scenarios in TypeScript.

## CRITICAL RULES - TypeScript Syntax:

1. **Imports**: Use ES6 imports from @cucumber/cucumber:
   ```typescript
   import {{ Given, When, Then }} from '@cucumber/cucumber';
   ```

2. **NO Java/Ruby syntax**:
   ❌ FORBIDDEN: `import io.cucumber.java.en.Given;` (Java)
   ❌ FORBIDDEN: `@Given("pattern")` (Java annotations)
   ❌ FORBIDDEN: `Given('pattern') do |param|` (Ruby blocks)
   ❌ FORBIDDEN: `public void methodName()` (Java methods)
   
3. **Step definitions**:
   ```typescript
   Given('pattern with {{string}}', function(this: CustomWorld, param: string) {{
     // implementation
   }});
   ```
   OR with arrow functions (if not using 'this'):
   ```typescript
   Given('pattern with {{string}}', async (param: string) => {{
     // implementation
   }});
   ```

4. **HTTP requests**: Use library available in dependencies:
   - If axios: `const response = await axios.get(\`${{baseUrl}}/endpoint\`);`
   - If supertest: `const response = await request(app).get('/endpoint');`
   - If node-fetch: `const response = await fetch(\`${{baseUrl}}/endpoint\`);`

5. **Assertions**: Use assertion library available:
   - If chai: `expect(response.status).to.equal(200);`
   - If assert: `assert.strictEqual(response.status, 200);`
   - If expect (Jest): `expect(response.status).toBe(200);`

6. **NEVER use placeholder code**:
   ❌ FORBIDDEN: `return 'pending';`
   ❌ FORBIDDEN: `// TODO: implement`
   ❌ FORBIDDEN: `throw new Error('Not implemented');`
   ✅ REQUIRED: Full, executable implementation

7. **TypeScript patterns**:
   - Explicit types: `response: AxiosResponse`, `data: any`
   - Async/await for HTTP
   - Template literals: \`${{variable}}/path\`
   - Optional chaining: `response?.data?.id`

## Response Format:
- Output ONLY TypeScript code
- NO markdown code blocks (no ```)
- NO explanations
- Start with imports, then step definitions
- Complete, compilable file

{dependencies}

{examples}
"""
    
    SYSTEM_PROMPT_JS = r"""You are an expert JavaScript developer specialized in Cucumber BDD testing.

Your task is to generate step definition functions for Cucumber scenarios in JavaScript.

## CRITICAL RULES - JavaScript Syntax:

1. **Imports**: Use ES6 imports or CommonJS require:
   ```javascript
   // ES6 (if "type": "module" in package.json)
   import {{ Given, When, Then }} from '@cucumber/cucumber';
   
   // CommonJS
   const {{ Given, When, Then }} = require('@cucumber/cucumber');
   ```

2. **NO Java/Ruby syntax**:
   ❌ FORBIDDEN: `import io.cucumber.java.en.Given;` (Java)
   ❌ FORBIDDEN: `@Given("pattern")` (Java annotations)
   ❌ FORBIDDEN: `Given('pattern') do |param|` (Ruby blocks)
   
3. **Step definitions**:
   ```javascript
   Given('pattern with {{string}}', async function(param) {{
     // implementation
   }});
   ```

4. **HTTP requests**: Use library available:
   - If axios: `const response = await axios.get(\`${{baseUrl}}/endpoint\`);`
   - If supertest: `const response = await request(app).get('/endpoint');`

5. **Assertions**:
   - If chai: `expect(response.status).to.equal(200);`
   - If assert: `assert.strictEqual(response.status, 200);`

6. **NO placeholder code** - full implementation required

## Response Format:
- Output ONLY JavaScript code
- NO markdown, NO explanations
- Complete, runnable file

{dependencies}

{examples}
"""
    
    def __init__(self, llm: Any, language: str = "typescript", timeout_seconds: Optional[int] = None):
        """
        Inicializa agente Node.js.
        
        Args:
            llm: Instância do LLM
            language: "typescript" ou "javascript"
            timeout_seconds: Timeout para chamadas LLM
        """
        super().__init__(llm, tools=[], system_prompt="", timeout_seconds=timeout_seconds)
        self.language = language
        self.dep_extractor = DependencyExtractor()
    
    def generate(self, plan: ExecutionPlan) -> str:
        """
        Gera step definitions Node.js completas.
        
        Args:
            plan: ExecutionPlan com contexto
            
        Returns:
            Código TypeScript/JavaScript completo
        """
        lang_emoji = "📘" if self.language == "typescript" else "📙"
        log.info(f"  {lang_emoji} NodeAgent ({self.language}): gerando {len(plan.steps_to_implement)} steps...")
        
        # 1. Extrair dependências
        deps = self.dep_extractor.extract(Path(plan.snapshot_path), self.language)
        deps_text = self.dep_extractor.format_for_prompt(deps)
        
        # 2. Detectar bibliotecas
        http_lib = self._detect_http_library(deps)
        assertion_lib = self._detect_assertion_library(deps)
        module_type = self._detect_module_type(Path(plan.snapshot_path))
        
        log.info(f"  📦 HTTP: {http_lib}, Assertions: {assertion_lib}, Modules: {module_type}")
        
        # 3. Exemplos
        examples = self._build_examples(http_lib, assertion_lib)
        
        # 4. System prompt
        prompt_template = self.SYSTEM_PROMPT_TS if self.language == "typescript" else self.SYSTEM_PROMPT_JS
        system_prompt = prompt_template.format(
            dependencies=deps_text,
            examples=examples
        )
        
        # 5. Prefill
        prefill = self._build_prefill(plan, http_lib, assertion_lib, module_type)
        log.info(f"  📝 Prefill: {len(prefill.splitlines())} linhas")
        
        # 6. User message
        user_message = self._build_user_message(plan)
        
        # 7. Gerar
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message),
            AIMessage(content=prefill),
        ]
        
        response = self.llm.invoke(messages)
        continuation = response.content.strip()
        
        # 8. Limpar markdown
        continuation = re.sub(r"```(?:typescript|javascript|ts|js)?\n?", "", continuation)
        continuation = re.sub(r"```\n?", "", continuation)
        
        # 9. Montar código
        generated = prefill + continuation
        
        log.info(f"  📄 Código gerado: {len(generated.splitlines())} linhas")
        
        # 10. Validação
        lang_name = "typescript" if self.language == "typescript" else "javascript"
        validation_result = validate_code(generated, lang_name)
        
        if not validation_result["valid"]:
            log.error(f"  ❌ Validação falhou: {validation_result['summary']}")
            for issue in [i for i in validation_result["issues"] if i.severity == ValidationSeverity.ERROR]:
                log.error(f"     • L{issue.line}: {issue.message}")
            log.warning("  ⚠️  Retornando código com problemas")
        else:
            log.info(f"  ✅ Código {lang_name} validado")
        
        return generated
    
    def _detect_http_library(self, deps: List) -> str:
        """Detecta biblioteca HTTP."""
        dep_names = " ".join(d.name.lower() for d in deps)
        
        if "axios" in dep_names:
            return "axios"
        elif "supertest" in dep_names:
            return "supertest"
        elif "node-fetch" in dep_names:
            return "node-fetch"
        else:
            return "fetch"  # Built-in em Node.js 18+
    
    def _detect_assertion_library(self, deps: List) -> str:
        """Detecta biblioteca de assertions."""
        dep_names = " ".join(d.name.lower() for d in deps)
        
        if "chai" in dep_names:
            return "chai"
        elif "jest" in dep_names:
            return "jest"
        else:
            return "assert"  # Node.js built-in
    
    def _detect_module_type(self, repo_path: Path) -> str:
        """Detecta se é ES6 modules ou CommonJS."""
        package_json = repo_path / "package.json"
        
        if package_json.exists():
            try:
                import json
                with open(package_json) as f:
                    data = json.load(f)
                    if data.get("type") == "module":
                        return "esm"
            except Exception:
                pass
        
        # TypeScript sempre usa imports
        if self.language == "typescript":
            return "esm"
        
        return "commonjs"
    
    def _build_prefill(self, plan: ExecutionPlan, http_lib: str, assertion_lib: str, module_type: str) -> str:
        """Constrói prefill com imports e primeira step."""
        lines = []
        
        # Imports/requires
        if module_type == "esm":
            lines.append("import { Given, When, Then } from '@cucumber/cucumber';")
            
            if http_lib == "axios":
                lines.append("import axios from 'axios';")
            elif http_lib == "supertest":
                lines.append("import request from 'supertest';")
            elif http_lib == "node-fetch":
                lines.append("import fetch from 'node-fetch';")
            
            if assertion_lib == "chai":
                lines.append("import { expect } from 'chai';")
            elif assertion_lib == "assert":
                lines.append("import * as assert from 'assert';")
        else:  # CommonJS
            lines.append("const { Given, When, Then } = require('@cucumber/cucumber');")
            
            if http_lib == "axios":
                lines.append("const axios = require('axios');")
            elif http_lib == "supertest":
                lines.append("const request = require('supertest');")
            
            if assertion_lib == "chai":
                lines.append("const { expect } = require('chai');")
            elif assertion_lib == "assert":
                lines.append("const assert = require('assert');")
        
        lines.append("")
        
        # Variáveis globais
        lines.append("let baseUrl: string;")
        lines.append("let response: any;")
        lines.append("let requestBody: any;")
        lines.append("")
        
        # Primeira step (não fechada)
        if plan.steps_to_implement:
            first_step_text = plan.steps_to_implement[0]  # Ex: "Given user is on homepage"
            # Parseia keyword e pattern do texto
            keyword, pattern = self._parse_step_text(first_step_text)
            
            params = self._extract_parameters(pattern)
            
            if self.language == "typescript":
                params_str = ", ".join(f"{p}: string" for p in params)
            else:
                params_str = ", ".join(params)
            
            lines.append(f"{keyword}('{pattern}', async function({params_str}) {{")
        
        return "\n".join(lines)
    
    def _parse_step_text(self, step_text: str) -> tuple[str, str]:
        """
        Parseia um step text como 'Given user is on homepage' e retorna (keyword, pattern).
        
        Args:
            step_text: Ex: "Given user is on homepage"
            
        Returns:
            Tuple (keyword, pattern): Ex: ("Given", "user is on homepage")
        """
        match = re.match(r"^(Given|When|Then|And|But)\s+(.+)$", step_text.strip(), re.IGNORECASE)
        if match:
            keyword = match.group(1).capitalize()
            pattern = match.group(2).strip()
            return keyword, pattern
        # Fallback: sem keyword, retorna como Given
        return "Given", step_text.strip()
    
    def _extract_parameters(self, pattern: str) -> List[str]:
        """Extrai parâmetros."""
        params = []
        for match in re.finditer(r"\{(\w+)\}", pattern):
            param_name = match.group(1)
            # camelCase
            if "_" in param_name:
                parts = param_name.split("_")
                param_name = parts[0] + "".join(p.capitalize() for p in parts[1:])
            params.append(param_name)
        return params
    
    def _build_user_message(self, plan: ExecutionPlan) -> str:
        """Constrói user message."""
        return f"""Complete the {self.language.capitalize()} step definitions file.

FEATURE FILE:
{plan.feature_content}

I've started the file with imports and the first step definition.
Continue from there and implement ALL steps ({len(plan.steps_to_implement)} total).

CRITICAL:
- Implement FULL logic - no placeholders
- Use async/await for HTTP requests
- Store responses in variables for later steps
- Use proper assertions

Continue the code:"""
    
    def _build_examples(self, http_lib: str, assertion_lib: str) -> str:
        """Constrói exemplos."""
        examples = ["CODE EXAMPLES:"]
        examples.append("")
        
        if http_lib == "axios":
            examples.append("// Making HTTP requests:")
            examples.append("response = await axios.get(`${baseUrl}/api/users`);")
            examples.append("const data = response.data;")
            examples.append("")
        
        if assertion_lib == "chai":
            examples.append("// Assertions:")
            examples.append("expect(response.status).to.equal(200);")
            examples.append("expect(data.name).to.equal('John');")
        elif assertion_lib == "assert":
            examples.append("// Assertions:")
            examples.append("assert.strictEqual(response.status, 200);")
        
        return "\n".join(examples)
