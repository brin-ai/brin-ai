"""
UnifiedStepsAgent — Agente unificado de geração de step definitions BDD.

Este agente substitui NodeStepsAgent, RubyStepsAgent e JavaStepsAgent,
adaptando-se dinamicamente à linguagem do projeto.

Características:
- Suporte para TypeScript, JavaScript, Ruby e Java
- Prompts adaptados por linguagem com regras específicas
- Detecção automática de frameworks e bibliotecas
- Validação pré e pós geração
- Prefilling inteligente para guiar o LLM
- Sistema de exemplos contextuais

Benefícios da unificação:
- Consistência: mesma lógica de geração para todas as linguagens
- Manutenibilidade: um único ponto de mudança
- Avaliação: resultados comparáveis entre linguagens
- Evolução: melhorias aplicadas a todas as linguagens simultaneamente
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agents.base_agent import BaseAgent
from src.agents.planning_agent import ExecutionPlan
from src.core.dependency_extractor import DependencyExtractor
from src.core.language_validators import validate_code, ValidationSeverity
from src.utils.code_extractor import extract_code
from src.utils.logger import log


class UnifiedStepsAgent(BaseAgent):
    """
    Agente unificado que gera step definitions para TypeScript, JavaScript, Ruby e Java.
    
    O agente se adapta automaticamente à linguagem do projeto através do ExecutionPlan,
    aplicando regras e padrões específicos de cada ecossistema.
    """
    
    # System prompt base - será complementado com regras específicas da linguagem
    SYSTEM_PROMPT_TEMPLATE = """You are a world-class {language_display} developer building production-ready Cucumber BDD test automation.

CONTEXT:
- Language: {language_display}
- Task: Generate complete, executable step definitions
- Quality: Production-grade code, zero syntax errors, full implementations

{language_specific_rules}

IMPLEMENTATION REQUIREMENTS:

1. Step Structure:
   • Given steps: Initialize state, setup test data, configure environment
   • When steps: Execute actions (API calls, UI interactions, business logic triggers)
   • Then steps: Validate outcomes with proper assertions

2. HTTP Operations:
{http_patterns}

3. Assertions:
{assertion_patterns}

4. Code Standards:
   • Every step MUST have complete, working implementation
   • Use idiomatic {language_display} patterns
   • Proper error handling
   • Clean, readable code structure
   • Valid syntax - no unclosed strings, brackets, or blocks

OUTPUT REQUIREMENTS:
• Pure {language_display} source code only
• Start with necessary imports/requires
• Include all step definitions
• Syntactically correct and {compilable}
• No markdown blocks, no explanations, no comments outside code

{dependencies_context}

{examples_context}
"""

    # Regras específicas por linguagem
    LANGUAGE_RULES = {
        "typescript": r"""TYPESCRIPT SYNTAX GUIDE:

Import Structure:
```typescript
import { Given, When, Then } from '@cucumber/cucumber';
import axios from 'axios';
import { expect } from 'chai';
```

Step Definition Pattern:
```typescript
Given('user {string} exists', async function(username: string) {
  const response = await axios.post(`${baseUrl}/users`, { username });
  this.userId = response.data.id;
});

When('I request user {string}', async function(username: string) {
  this.response = await axios.get(`${baseUrl}/users/${username}`);
});

Then('user data should contain {string}', function(field: string) {
  expect(this.response.data).to.have.property(field);
});
```

Key Patterns:
• Async/await for asynchronous operations
• Type annotations: `(param: string)`, `response: AxiosResponse`
• Template literals: \`${variable}/path\`
• Arrow functions or regular functions with 'this' binding
• Proper interface definitions when needed""",

        "javascript": r"""JAVASCRIPT SYNTAX GUIDE:

Import Structure (ES6):
```javascript
import { Given, When, Then } from '@cucumber/cucumber';
import axios from 'axios';
import { expect } from 'chai';
```

OR CommonJS:
```javascript
const { Given, When, Then } = require('@cucumber/cucumber');
const axios = require('axios');
const { expect } = require('chai');
```

Step Definition Pattern:
```javascript
Given('user {string} exists', async function(username) {
  const response = await axios.post(`${baseUrl}/users`, { username });
  this.userId = response.data.id;
});

When('I request user {string}', async function(username) {
  this.response = await axios.get(`${baseUrl}/users/${username}`);
});

Then('user data should contain {string}', function(field) {
  expect(this.response.data).to.have.property(field);
});
```

Key Patterns:
• Async/await for promises
• Template literals: \`${variable}/path\`
• Const for immutable, let for mutable variables
• Destructuring: `const { data } = response`
• Arrow functions for callbacks""",

        "ruby": r"""RUBY SYNTAX GUIDE:

Require Structure:
```ruby
require 'httparty'
require 'json'
require 'rspec/expectations'
```

Step Definition Pattern:
```ruby
Given('user {string} exists') do |username|
  @response = HTTParty.post("#{@base_url}/users", 
    body: { username: username }.to_json,
    headers: { 'Content-Type' => 'application/json' })
  @user_id = JSON.parse(@response.body)['id']
end

When('I request user {string}') do |username|
  @response = HTTParty.get("#{@base_url}/users/#{username}")
end

Then('user data should contain {string}') do |field|
  data = JSON.parse(@response.body)
  expect(data).to have_key(field)
end
```

Key Patterns:
• Blocks with do...end: `do |param| ... end`
• Instance variables: `@base_url`, `@response`, `@user_id`
• String interpolation: `"#{@variable}/path"`
• Symbols for keys: `:get`, `:post`, `:json`
• Hash rocket: `{ 'key' => 'value' }`
• RSpec matchers: `expect().to eq()`, `have_key()`""",

        "java": r"""JAVA SYNTAX GUIDE:

Import Structure:
```java
import io.cucumber.java.en.Given;
import io.cucumber.java.en.When;
import io.cucumber.java.en.Then;
import static io.restassured.RestAssured.*;
import static org.junit.jupiter.api.Assertions.*;
```

Step Definition Pattern:
```java
public class StepDefinitions {
    private String baseUrl = "http://localhost:3000";
    private Response response;
    private String userId;
    
    @Given("user {string} exists")
    public void userExists(String username) {
        response = given()
            .contentType("application/json")
            .body("{\"username\":\"" + username + "\"}")
            .post(baseUrl + "/users");
        userId = response.jsonPath().getString("id");
    }
    
    @When("I request user {string}")
    public void requestUser(String username) {
        response = get(baseUrl + "/users/" + username);
    }
    
    @Then("user data should contain {string}")
    public void userDataContains(String field) {
        assertNotNull(response.jsonPath().get(field));
    }
}
```

Key Patterns:
• Annotations: `@Given`, `@When`, `@Then`
• Public methods with descriptive names
• Strong typing: `String`, `Response`, `int`
• Instance variables for test state
• Method chaining for fluent APIs
• Proper exception handling"""
    }

    # Padrões HTTP por linguagem
    HTTP_PATTERNS = {
        "typescript": r"""   - axios: `const response = await axios.get(\`${{baseUrl}}/endpoint\`);`
   - fetch: `const response = await fetch(\`${{baseUrl}}/endpoint\`);`
   - supertest: `const response = await request(app).get('/endpoint');`""",
        
        "javascript": r"""   - axios: `const response = await axios.get(\`${{baseUrl}}/endpoint\`);`
   - fetch: `const response = await fetch(\`${{baseUrl}}/endpoint\`);`
   - supertest: `const response = await request(app).get('/endpoint');`""",
        
        "ruby": r"""   - HTTParty: `@response = HTTParty.get("#{{{{@base_url}}}}/endpoint")`
   - RestClient: `@response = RestClient.get("#{{{{@base_url}}}}/endpoint")`
   - Faraday: `@response = Faraday.get("#{{{{@base_url}}}}/endpoint")`
   - Net::HTTP: `@response = Net::HTTP.get_response(URI.parse("#{{{{@base_url}}}}/endpoint"))`""",
        
        "java": r"""   - REST Assured: `given().get(baseUrl + "/endpoint").then().statusCode(200);`
   - OkHttp: `Response response = client.newCall(request).execute();`
   - Apache HttpClient: `HttpResponse response = httpClient.execute(new HttpGet(url));`"""
    }

    # Padrões de assertions por linguagem
    ASSERTION_PATTERNS = {
        "typescript": """   - chai: `expect(response.status).to.equal(200);`
   - jest: `expect(response.status).toBe(200);`
   - assert: `assert.strictEqual(response.status, 200);`""",
        
        "javascript": """   - chai: `expect(response.status).to.equal(200);`
   - jest: `expect(response.status).toBe(200);`
   - assert: `assert.strictEqual(response.status, 200);`""",
        
        "ruby": """   - RSpec: `expect(@response.code).to eq(200)`
   - Minitest: `assert_equal 200, @response.code`
   - Test::Unit: `assert_equal(200, @response.code)`""",
        
        "java": """   - JUnit 5: `assertEquals(200, response.getStatusCode());`
   - JUnit 4: `assertEquals(200, response.getStatusCode());`
   - TestNG: `Assert.assertEquals(response.getStatusCode(), 200);`
   - AssertJ: `assertThat(response.getStatusCode()).isEqualTo(200);`"""
    }

    def __init__(self, llm: Any, timeout_seconds: Optional[int] = None):
        """
        Inicializa o agente unificado.
        
        Args:
            llm: Instância do LLM (ChatOllama, etc)
            timeout_seconds: Timeout para chamadas ao LLM
        """
        super().__init__(
            llm,
            tools=[],
            system_prompt="You are an expert in generating BDD step definitions.",
            timeout_seconds=timeout_seconds
        )
        self.dep_extractor = DependencyExtractor()
    
    def generate(self, plan: ExecutionPlan, rag_context: Optional[str] = None) -> str:
        """
        Gera step definitions adaptadas à linguagem do projeto.
        
        Args:
            plan: ExecutionPlan contendo contexto completo do projeto
            rag_context: Contexto opcional do RAG com exemplos similares
            
        Returns:
            Código completo com step definitions
        """
        language = plan.language.lower()
        
        log.info(f"  🎯 UnifiedStepsAgent gerando para {language.upper()}...")
        log.info(f"  📋 {len(plan.steps_to_implement)} step(s) a implementar")
        
        # 1. Detectar dependências e frameworks
        repo_path = Path(plan.snapshot_path)
        deps = self._extract_dependencies(repo_path, language)
        
        # 2. Identificar bibliotecas HTTP e assertions
        # Priorizar valores do ProjectKnowledge quando disponíveis
        if plan.project_knowledge:
            http_lib = plan.project_knowledge.http_client or self._detect_http_library(deps, language)
            assertion_lib = plan.project_knowledge.assertion_library or self._detect_assertion_library(deps, language)
        else:
            http_lib = self._detect_http_library(deps, language)
            assertion_lib = self._detect_assertion_library(deps, language)
        
        log.info(f"  📦 HTTP: {http_lib}, Assertions: {assertion_lib}")
        
        # 3. Construir system prompt adaptado
        system_prompt = self._build_system_prompt(language, deps, http_lib, assertion_lib)
        
        # 4. Construir user prompt com contexto do projeto
        user_prompt = self._build_user_prompt(plan, http_lib, assertion_lib, rag_context)
        
        # 5. Construir prefill inicial (primeiros imports/requires)
        prefill = self._build_prefill(plan, language, http_lib, assertion_lib)
        
        log.info(f"  📝 Prefill: {len(prefill.splitlines())} linhas")
        
        # 6. Gerar código com LLM
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
            AIMessage(content=prefill),
        ]
        
        response = self.llm.invoke(messages)
        continuation = response.content.strip()
        
        # 7. Limpar markdown e artefatos
        continuation = self._clean_response(continuation, language)
        
        # 8. Montar código completo
        generated = prefill + continuation
        
        log.info(f"  📄 Código gerado: {len(generated.splitlines())} linhas")
        
        # 9. Validação
        self._validate_generated_code(generated, language, plan)
        
        return generated
    
    def _build_system_prompt(
        self, 
        language: str, 
        deps: List, 
        http_lib: str, 
        assertion_lib: str
    ) -> str:
        """Constrói system prompt adaptado à linguagem."""
        
        language_display = {
            "typescript": "TypeScript",
            "javascript": "JavaScript",
            "ruby": "Ruby",
            "java": "Java"
        }.get(language, language.title())
        
        step_structure = {
            "typescript": "functions",
            "javascript": "functions",
            "ruby": "methods",
            "java": "methods"
        }.get(language, "functions")
        
        compilable = {
            "typescript": "compilable TypeScript",
            "javascript": "executable JavaScript",
            "ruby": "executable Ruby",
            "java": "compilable Java"
        }.get(language, "valid")
        
        # Regras específicas da linguagem
        lang_rules = self.LANGUAGE_RULES.get(language, "")
        
        # Padrões HTTP e assertions
        http_patterns = self.HTTP_PATTERNS.get(language, "")
        assertion_patterns = self.ASSERTION_PATTERNS.get(language, "")
        
        # Contexto de dependências
        if deps:
            dep_names = ", ".join(d.name for d in deps[:10])
            dependencies_context = f"\n## Available dependencies:\n{dep_names}"
        else:
            dependencies_context = ""
        
        return self.SYSTEM_PROMPT_TEMPLATE.format(
            language_display=language_display,
            step_structure=step_structure,
            language_specific_rules=lang_rules,
            http_patterns=http_patterns,
            assertion_patterns=assertion_patterns,
            compilable=compilable,
            dependencies_context=dependencies_context,
            examples_context=""  # Podemos adicionar exemplos contextuais aqui
        )
    
    def _build_user_prompt(
        self,
        plan: ExecutionPlan,
        http_lib: str,
        assertion_lib: str,
        rag_context: Optional[str] = None
    ) -> str:
        """Constrói user prompt com contexto do projeto."""
        
        language = plan.language
        
        # Lista de steps
        steps_list = "\n".join(f"{i+1}. {s}" for i, s in enumerate(plan.steps_to_implement))
        
        # Contexto do feature
        feature_snippet = plan.feature_content[:1500]
        if len(plan.feature_content) > 1500:
            feature_snippet += "\n[... feature file truncated ...]"
        
        # Construir prompt base
        prompt_parts = [
            f"Generate step definitions for this Cucumber scenario in {language}.",
            "",
            "## Project Context:",
            f"- Repository: {plan.repository}",
            f'- Scenario: "{plan.scenario_name}"',
            f"- Language: {language}",
            f"- HTTP Library: {http_lib}",
            f"- Assertion Library: {assertion_lib}",
            "",
            plan.lang_context,
            "",
            plan.deps_context,
        ]
        
        # Adicionar contexto RAG se disponível
        if rag_context:
            prompt_parts.extend([
                "",
                "## Similar Examples from Past Projects:",
                "Here are real step definitions from similar scenarios that can guide you:",
                "",
                rag_context,
                "",
                "Use these examples as reference for style, patterns, and best practices.",
            ])
        
        # Adicionar resto do prompt
        prompt_parts.extend([
            "",
            "## Feature File:",
            "```gherkin",
            feature_snippet,
            "```",
            "",
            "## Steps to Implement (exact patterns from .feature):",
            steps_list,
            "",
            "## Requirements:",
            f"1. Generate ALL {len(plan.steps_to_implement)} step definitions listed above",
            "2. Each step MUST have a complete, real implementation (no placeholders)",
            "3. Given steps: setup state, create test data",
            "4. When steps: trigger actions (API calls, clicks, etc)",
            "5. Then steps: assert outcomes, verify expectations",
            "6. Use ONLY the libraries available in dependencies",
            f"7. Follow {language} best practices and idioms",
            "8. Match step patterns EXACTLY as they appear in the feature file",
            "",
            f"Generate the complete {language} file now:",
        ])
        
        return "\n".join(prompt_parts)
    
    def _build_prefill(
        self,
        plan: ExecutionPlan,
        language: str,
        http_lib: str,
        assertion_lib: str
    ) -> str:
        """Constrói prefill inicial com imports/requires."""
        
        if language == "typescript":
            return self._build_typescript_prefill(http_lib, assertion_lib)
        elif language == "javascript":
            return self._build_javascript_prefill(plan, http_lib, assertion_lib)
        elif language == "ruby":
            return self._build_ruby_prefill(http_lib, assertion_lib)
        elif language == "java":
            return self._build_java_prefill(plan, http_lib, assertion_lib)
        else:
            return ""
    
    def _build_typescript_prefill(self, http_lib: str, assertion_lib: str) -> str:
        """Constrói prefill para TypeScript."""
        lines = ["import { Given, When, Then } from '@cucumber/cucumber';"]
        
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
        
        lines.append("")
        lines.append("const baseUrl = process.env.BASE_URL || 'http://localhost:3000';")
        lines.append("")
        
        return "\n".join(lines)
    
    def _build_javascript_prefill(self, plan: ExecutionPlan, http_lib: str, assertion_lib: str) -> str:
        """Constrói prefill para JavaScript (detecta ES6 vs CommonJS)."""
        repo_path = Path(plan.snapshot_path)
        module_type = self._detect_module_type(repo_path)
        
        lines = []
        
        if module_type == "esm":
            lines.append("import { Given, When, Then } from '@cucumber/cucumber';")
            
            if http_lib == "axios":
                lines.append("import axios from 'axios';")
            elif http_lib == "supertest":
                lines.append("import request from 'supertest';")
            
            if assertion_lib == "chai":
                lines.append("import { expect } from 'chai';")
        else:  # CommonJS
            lines.append("const { Given, When, Then } = require('@cucumber/cucumber');")
            
            if http_lib == "axios":
                lines.append("const axios = require('axios');")
            elif http_lib == "supertest":
                lines.append("const request = require('supertest');")
            
            if assertion_lib == "chai":
                lines.append("const { expect } = require('chai');")
        
        lines.append("")
        lines.append("const baseUrl = process.env.BASE_URL || 'http://localhost:3000';")
        lines.append("")
        
        return "\n".join(lines)
    
    def _build_ruby_prefill(self, http_lib: str, assertion_lib: str) -> str:
        """Constrói prefill para Ruby."""
        lines = []
        
        if http_lib == "httparty":
            lines.append("require 'httparty'")
        elif http_lib == "rest-client":
            lines.append("require 'rest-client'")
        elif http_lib == "faraday":
            lines.append("require 'faraday'")
        else:
            lines.append("require 'net/http'")
            lines.append("require 'uri'")
        
        lines.append("require 'json'")
        
        if assertion_lib == "rspec":
            lines.append("require 'rspec/expectations'")
        
        lines.append("")
        
        return "\n".join(lines)
    
    def _build_java_prefill(self, plan: ExecutionPlan, http_lib: str, assertion_lib: str) -> str:
        """Constrói prefill para Java."""
        lines = []
        
        # Package declaration se houver
        # (pode extrair do plan.target_file)
        
        # Imports Cucumber
        lines.append("import io.cucumber.java.en.Given;")
        lines.append("import io.cucumber.java.en.When;")
        lines.append("import io.cucumber.java.en.Then;")
        lines.append("")
        
        # HTTP library imports
        if http_lib == "rest-assured":
            lines.append("import static io.restassured.RestAssured.*;")
        elif http_lib == "okhttp":
            lines.append("import okhttp3.*;")
        
        # Assertion imports
        if "junit" in assertion_lib:
            lines.append("import static org.junit.jupiter.api.Assertions.*;")
        
        lines.append("")
        lines.append("public class StepDefinitions {")
        lines.append("    private String baseUrl = \"http://localhost:3000\";")
        lines.append("")
        
        return "\n".join(lines)
    
    def _extract_dependencies(self, repo_path: Path, language: str) -> List:
        """Extrai dependências do projeto."""
        return self.dep_extractor.extract(repo_path, language)
    
    def _detect_http_library(self, deps: List, language: str) -> str:
        """Detecta biblioteca HTTP baseado nas dependências."""
        dep_names = " ".join(d.name.lower() for d in deps)
        
        if language in ("typescript", "javascript"):
            if "axios" in dep_names:
                return "axios"
            elif "supertest" in dep_names:
                return "supertest"
            elif "node-fetch" in dep_names:
                return "node-fetch"
            else:
                return "fetch"
        
        elif language == "ruby":
            if "httparty" in dep_names:
                return "httparty"
            elif "rest-client" in dep_names or "rest_client" in dep_names:
                return "rest-client"
            elif "faraday" in dep_names:
                return "faraday"
            else:
                return "net-http"
        
        elif language == "java":
            if "rest-assured" in dep_names or "restassured" in dep_names:
                return "rest-assured"
            elif "okhttp" in dep_names:
                return "okhttp"
            else:
                return "httpclient"
        
        return "unknown"
    
    def _detect_assertion_library(self, deps: List, language: str) -> str:
        """Detecta biblioteca de assertions."""
        dep_names = " ".join(d.name.lower() for d in deps)
        
        if language in ("typescript", "javascript"):
            if "chai" in dep_names:
                return "chai"
            elif "jest" in dep_names:
                return "jest"
            else:
                return "assert"
        
        elif language == "ruby":
            if "rspec" in dep_names:
                return "rspec"
            elif "minitest" in dep_names:
                return "minitest"
            else:
                return "test-unit"
        
        elif language == "java":
            if "junit-jupiter" in dep_names or "junit5" in dep_names:
                return "junit5"
            elif "junit" in dep_names:
                return "junit4"
            elif "testng" in dep_names:
                return "testng"
            else:
                return "junit5"
        
        return "unknown"
    
    def _detect_module_type(self, repo_path: Path) -> str:
        """Detecta se projeto Node.js usa ES6 modules ou CommonJS."""
        package_json = repo_path / "package.json"
        
        if package_json.exists():
            try:
                with open(package_json) as f:
                    data = json.load(f)
                    if data.get("type") == "module":
                        return "esm"
            except Exception:
                pass
        
        return "commonjs"
    
    def _clean_response(self, response: str, language: str) -> str:
        """Remove markdown blocks e artefatos da resposta."""
        # Remove markdown code blocks
        response = re.sub(r"```(?:typescript|javascript|ruby|java|ts|js|rb)?\n?", "", response)
        response = re.sub(r"```\n?", "", response)
        
        # Remove explicações em português/inglês no início
        lines = response.split("\n")
        cleaned_lines = []
        code_started = False
        
        for line in lines:
            # Detecta início de código
            if not code_started:
                # Linhas de código típicas
                if language in ("typescript", "javascript"):
                    if any(kw in line for kw in ["import", "const", "let", "Given", "When", "Then"]):
                        code_started = True
                elif language == "ruby":
                    if any(kw in line for kw in ["require", "Given", "When", "Then", "@"]):
                        code_started = True
                elif language == "java":
                    if any(kw in line for kw in ["import", "public", "@Given", "@When", "@Then"]):
                        code_started = True
            
            if code_started:
                cleaned_lines.append(line)
        
        return "\n".join(cleaned_lines) if cleaned_lines else response
    
    def _validate_generated_code(self, code: str, language: str, plan: ExecutionPlan) -> None:
        """Valida código gerado e loga resultados."""
        
        # Validação de sintaxe
        validation_result = validate_code(code, language)
        
        if not validation_result["valid"]:
            log.error(f"  ❌ Validação falhou: {validation_result['summary']}")
            for issue in [i for i in validation_result["issues"] if i.severity == ValidationSeverity.ERROR]:
                log.error(f"     • L{issue.line}: {issue.message}")
            log.warning("  ⚠️  Retornando código com problemas")
        else:
            log.info(f"  ✅ Código {language} validado")
        
        # Validação de cross-contamination (código de outra linguagem)
        self._check_language_contamination(code, language)
    
    def _check_language_contamination(self, code: str, expected_language: str) -> None:
        """Verifica se código contém sintaxe de linguagem errada."""
        
        contamination_found = False
        
        if expected_language == "ruby":
            # Ruby não deve ter sintaxe JS/TS/Java
            if re.search(r'\bimport\s+{', code) or re.search(r'\bfrom\s+[\'"]@cucumber', code):
                log.error("  ❌ CONTAMINAÇÃO: Código Ruby contém imports TypeScript/JavaScript!")
                contamination_found = True
            if re.search(r'\bconst\s+\w+\s*=', code) or re.search(r'\blet\s+\w+\s*=', code):
                log.error("  ❌ CONTAMINAÇÃO: Código Ruby contém 'const'/'let' do JavaScript!")
                contamination_found = True
            if re.search(r'@Given\(', code) or re.search(r'public\s+void', code):
                log.error("  ❌ CONTAMINAÇÃO: Código Ruby contém sintaxe Java!")
                contamination_found = True
        
        elif expected_language in ("typescript", "javascript"):
            # JS/TS não deve ter sintaxe Ruby/Java
            if re.search(r'\bdo\s+\|', code) or re.search(r'\bend\s*$', code, re.MULTILINE):
                log.error("  ❌ CONTAMINAÇÃO: Código JS/TS contém blocos Ruby!")
                contamination_found = True
            if re.search(r'@Given\(', code) and not re.search(r'import.*@cucumber', code):
                log.error("  ❌ CONTAMINAÇÃO: Código JS/TS contém anotações Java!")
                contamination_found = True
        
        elif expected_language == "java":
            # Java não deve ter sintaxe TS/JS/Ruby
            if re.search(r'import\s+{.*}\s+from', code):
                log.error("  ❌ CONTAMINAÇÃO: Código Java contém imports ES6!")
                contamination_found = True
            if re.search(r'\bdo\s+\|', code):
                log.error("  ❌ CONTAMINAÇÃO: Código Java contém blocos Ruby!")
                contamination_found = True
        
        if contamination_found:
            log.warning("  ⚠️  Código gerado pode ter sintaxe de linguagem incorreta!")
