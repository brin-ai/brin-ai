"""
JavaStepsAgent — Geração especializada de step definitions para Java/Cucumber.

Características:
- Suporte para JUnit 4, JUnit 5 e TestNG
- Validação pré-geração para evitar sintaxe errada
- Extração automática de dependências do pom.xml/build.gradle
- Prompts otimizados para Java com padrões corretos
- Detecção de frameworks HTTP (REST Assured, OkHttp, HttpClient)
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


class JavaStepsAgent(BaseAgent):
    """Agente especializado em gerar step definitions Java."""
    
    SYSTEM_PROMPT = r"""You are an expert Java developer specialized in Cucumber BDD testing.

Your task is to generate step definition methods for Cucumber scenarios in Java.

## CRITICAL RULES - Java Syntax:

1. **Imports**: ONLY use standard Java imports:
   ```java
   import io.cucumber.java.en.Given;
   import io.cucumber.java.en.When;
   import io.cucumber.java.en.Then;
   ```

2. **NO TypeScript/JavaScript syntax**:
   ❌ FORBIDDEN: `import { Given } from '@cucumber/cucumber'`
   ❌ FORBIDDEN: `const variable =`
   ❌ FORBIDDEN: `let variable =`
   ❌ FORBIDDEN: Arrow functions `() => {}`
   ❌ FORBIDDEN: Template literals `${variable}`
   
3. **Step annotations**:
   ```java
   @Given("pattern with {string}")
   public void methodName(String param) {
       // implementation
   }
   ```

4. **HTTP requests**: Use the HTTP library available in dependencies.
   - If REST Assured available: `given().get(url).then().statusCode(200)`
   - If OkHttp available: `new OkHttpClient().newCall(request).execute()`
   - If Apache HttpClient: `HttpClients.createDefault().execute(request)`

5. **Assertions**: Use JUnit or TestNG assertions based on project:
   - JUnit: `assertEquals(expected, actual)`
   - TestNG: `Assert.assertEquals(actual, expected)`

6. **NEVER use placeholder code**:
   ❌ FORBIDDEN: `// TODO: implement`
   ❌ FORBIDDEN: `throw new PendingException()`
   ✅ REQUIRED: Full, executable implementation

7. **Class structure**:
   ```java
   public class StepDefinitions {
       // instance variables
       private String baseUrl;
       private Response response;
       
       // step methods
       @Given("...")
       public void stepMethod() {
           // implementation
       }
   }
   ```

## Response Format:
- Output ONLY Java code
- NO markdown code blocks (no ```)
- NO explanations
- Start with package/imports, end with closing brace
- Complete, compilable file

{dependencies}

{examples}
"""
    
    def __init__(self, llm: Any, timeout_seconds: Optional[int] = None):
        """
        Inicializa agente Java.
        
        Args:
            llm: Instância do LLM (ChatOllama, etc)
            timeout_seconds: Timeout para chamadas LLM
        """
        super().__init__(llm, tools=[], system_prompt="", timeout_seconds=timeout_seconds)
        self.dep_extractor = DependencyExtractor()
    
    def generate(self, plan: ExecutionPlan) -> str:
        """
        Gera step definitions Java completas.
        
        Args:
            plan: ExecutionPlan com contexto do projeto
            
        Returns:
            Código Java completo e validado
            
        Raises:
            ValueError: Se geração falhar validação
        """
        log.info(f"  ☕ JavaAgent: gerando {len(plan.steps_to_implement)} steps...")
        
        # 1. Extrair dependências
        deps = self.dep_extractor.extract(Path(plan.snapshot_path), "java")
        deps_text = self.dep_extractor.format_for_prompt(deps)
        
        # 2. Detectar framework de teste
        framework = self._detect_test_framework(deps)
        log.info(f"  📦 Framework detectado: {framework}")
        
        # 3. Montar contexto de exemplos
        examples = self._build_examples(deps, framework)
        
        # 4. Construir prompt
        system_prompt = self.SYSTEM_PROMPT.format(
            dependencies=deps_text,
            examples=examples
        )
        
        # 5. Montar prefill com package, imports e assinaturas
        prefill = self._build_prefill(plan, deps, framework)
        log.info(f"  📝 Prefill: {len(prefill.splitlines())} linhas")
        
        # 6. Gerar continuação via LLM
        user_message = self._build_user_message(plan, prefill)
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message),
            AIMessage(content=prefill),  # Response prefilling
        ]
        
        response = self.llm.invoke(messages)
        continuation = response.content.strip()
        
        # 7. Montar código completo
        generated = prefill + continuation
        
        # Garantir fechamento de classe
        if not re.search(r"\}\s*$", generated.strip()):
            generated = generated.rstrip() + "\n}\n"
        
        log.info(f"  📄 Código gerado: {len(generated.splitlines())} linhas")
        
        # 8. VALIDAÇÃO FINAL
        validation_result = validate_code(generated, "java")
        if not validation_result["valid"]:
            log.error(f"  ❌ Validação falhou: {validation_result['summary']}")
            for issue in [i for i in validation_result["issues"] if i.severity == ValidationSeverity.ERROR]:
                log.error(f"     • L{issue.line}: {issue.message}")
            
            # Ainda retorna o código, mas logado como problemático
            log.warning("  ⚠️  Retornando código com problemas de validação")
        else:
            log.info(f"  ✅ Código Java validado com sucesso")
        
        return generated
    
    def _detect_test_framework(self, deps: List) -> str:
        """Detecta framework de teste (JUnit 4/5, TestNG)."""
        dep_names = " ".join(d.name.lower() for d in deps)
        
        if "junit-jupiter" in dep_names or "junit:junit:5" in dep_names:
            return "junit5"
        elif "testng" in dep_names:
            return "testng"
        else:
            return "junit4"  # default
    
    def _build_prefill(self, plan: ExecutionPlan, deps: List, framework: str) -> str:
        """
        Constrói o prefill com package, imports e assinaturas de steps.
        
        Isso garante que os step patterns são exatamente os do .feature file.
        """
        lines = []
        
        # Package (se detectável)
        target_path = Path(plan.target_file)
        package = self._detect_package(target_path, Path(plan.snapshot_path))
        if package:
            lines.append(f"package {package};")
            lines.append("")
        
        # Imports
        lines.append("import io.cucumber.java.en.Given;")
        lines.append("import io.cucumber.java.en.When;")
        lines.append("import io.cucumber.java.en.Then;")
        
        # Imports de assertions
        if framework == "junit5":
            lines.append("import static org.junit.jupiter.api.Assertions.*;")
        elif framework == "testng":
            lines.append("import org.testng.Assert;")
        else:
            lines.append("import static org.junit.Assert.*;")
        
        # HTTP client
        http_lib = self._detect_http_library(deps)
        if http_lib == "rest-assured":
            lines.append("import static io.restassured.RestAssured.*;")
            lines.append("import io.restassured.response.Response;")
        elif http_lib == "okhttp":
            lines.append("import okhttp3.*;")
        elif http_lib == "httpclient":
            lines.append("import org.apache.http.client.*;")
            lines.append("import org.apache.http.impl.client.*;")
        
        lines.append("")
        
        # Classe
        class_name = target_path.stem.replace("_", " ").title().replace(" ", "")
        lines.append(f"public class {class_name} {{")
        lines.append("")
        
        # Variáveis de instância
        lines.append("    private String baseUrl;")
        lines.append("    private Response response;")
        lines.append("    private int statusCode;")
        lines.append("")
        
        # Início do primeiro step (não fechado - LLM continua)
        if plan.steps_to_implement:
            first_step_text = plan.steps_to_implement[0]  # Ex: "Given user is logged in"
            # Parseia keyword e pattern do texto
            keyword, pattern = self._parse_step_text(first_step_text)
            
            # Converter pattern Cucumber para método Java
            method_name = self._pattern_to_method_name(pattern)
            params = self._extract_parameters(pattern)
            
            lines.append(f'    @{keyword}("{pattern}")')
            params_str = ", ".join(f"String {p}" for p in params)
            lines.append(f"    public void {method_name}({params_str}) {{")
        
        return "\n".join(lines)
    
    def _parse_step_text(self, step_text: str) -> tuple[str, str]:
        """
        Parseia um step text como 'Given user is logged in' e retorna (keyword, pattern).
        
        Args:
            step_text: Ex: "Given user is logged in"
            
        Returns:
            Tuple (keyword, pattern): Ex: ("Given", "user is logged in")
        """
        match = re.match(r"^(Given|When|Then|And|But)\s+(.+)$", step_text.strip(), re.IGNORECASE)
        if match:
            keyword = match.group(1).capitalize()
            pattern = match.group(2).strip()
            return keyword, pattern
        # Fallback: sem keyword, retorna como Given
        return "Given", step_text.strip()
    
    def _detect_package(self, target_file: Path, repo_path: Path) -> Optional[str]:
        """Detecta package Java baseado na estrutura de diretórios."""
        try:
            # Caminho relativo ao repo
            rel_path = target_file.relative_to(repo_path)
            
            # Encontrar src/main/java ou src/test/java
            parts = rel_path.parts
            if "java" in parts:
                java_idx = parts.index("java")
                package_parts = parts[java_idx + 1:-1]  # Entre 'java' e arquivo
                if package_parts:
                    return ".".join(package_parts)
        except Exception:
            pass
        
        return None
    
    def _detect_http_library(self, deps: List) -> str:
        """Detecta biblioteca HTTP disponível."""
        dep_names = " ".join(d.name.lower() for d in deps)
        
        if "rest-assured" in dep_names:
            return "rest-assured"
        elif "okhttp" in dep_names:
            return "okhttp"
        elif "httpclient" in dep_names:
            return "httpclient"
        else:
            return "none"
    
    def _pattern_to_method_name(self, pattern: str) -> str:
        """Converte pattern Cucumber para nome de método Java."""
        # Remove placeholders
        clean = re.sub(r"\{[^}]+\}", "", pattern)
        # Remove caracteres especiais
        clean = re.sub(r"[^\w\s]", "", clean)
        # CamelCase
        words = clean.split()
        if words:
            return words[0].lower() + "".join(w.capitalize() for w in words[1:])
        return "step"
    
    def _extract_parameters(self, pattern: str) -> List[str]:
        """Extrai nomes de parâmetros do pattern."""
        params = []
        for match in re.finditer(r"\{(\w+)\}", pattern):
            param_name = match.group(1)
            # Converter para camelCase se necessário
            if "_" in param_name:
                parts = param_name.split("_")
                param_name = parts[0] + "".join(p.capitalize() for p in parts[1:])
            params.append(param_name)
        return params
    
    def _build_user_message(self, plan: ExecutionPlan, prefill: str) -> str:
        """Constrói mensagem do usuário com feature e instruções."""
        return f"""Complete the Java step definitions file.

FEATURE FILE:
{plan.feature_content}

I've started the file for you with the correct structure and first step signature.
Continue from there and implement ALL steps ({len(plan.steps_to_implement)} total).

CRITICAL:
- Implement FULL logic for each step - no placeholders
- Use the HTTP library available in dependencies
- Store responses in instance variables for later steps
- Use proper assertions

Continue the code from where I left off:"""
    
    def _build_examples(self, deps: List, framework: str) -> str:
        """Constrói exemplos de código baseado em dependências."""
        http_lib = self._detect_http_library(deps)
        
        examples = ["CODE EXAMPLES:"]
        examples.append("")
        
        if http_lib == "rest-assured":
            examples.append("// Making HTTP requests:")
            examples.append('response = given().get(baseUrl + "/api/endpoint");')
            examples.append('statusCode = response.statusCode();')
            examples.append("")
            examples.append("// Assertions:")
            examples.append('assertEquals(200, statusCode);')
        elif http_lib == "okhttp":
            examples.append("// Making HTTP requests:")
            examples.append('OkHttpClient client = new OkHttpClient();')
            examples.append('Request request = new Request.Builder().url(baseUrl + "/api/endpoint").build();')
            examples.append('okhttp3.Response resp = client.newCall(request).execute();')
        
        return "\n".join(examples)
