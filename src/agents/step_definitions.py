# =============================================================================
# agents/step_definitions.py - Agente de Step Definitions REFATORADO
# =============================================================================

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from typing import List
from rich.console import Console

from src.templates import get_template
from src.agents.base_agent import BaseAgent

console = Console()


class StepDefinitionAgent(BaseAgent):
    """Agente especializado em gerar Step Definitions para Cucumber"""
    
    def __init__(self, llm):
        # Define system prompt do agente
        system_prompt = """You are an expert Cucumber Step Definitions Generator.  

Your responsibilities:
1. Analyze Gherkin feature files and extract steps
2. Generate syntactically correct step definitions for various languages (JavaScript, TypeScript, Ruby, Java)
3. Apply correct parameter patterns ({string}, {int}, {float}, regex)
4. Use existing code as context when available
5. Follow language-specific conventions and best practices

CRITICAL RULES:
- Generate COMPLETE and SYNTACTICALLY CORRECT code
- Use proper imports/requires for each language
- Match the exact syntax of the target language
- DO NOT mix syntax from different languages
- Include TODO comments in implementation bodies
- Return ONLY code, NO explanations or markdown blocks
- DO NOT return JSON tool calls in your final response
- After using tools, generate the FINAL CODE DIRECTLY"""

        # Cria ferramentas
        tools = self._create_tools()
        
        # Inicializa BaseAgent
        super().__init__(llm, tools, system_prompt)
        
        console.print("✅ StepDefinitionAgent inicializado com create_agent")
        
    def _create_tools(self) -> List:
        """Cria ferramentas disponíveis para o agente"""
        
        @tool
        def extract_steps_from_feature(feature_content:  str) -> str:
            """
            Extrai todos os steps (Given/When/Then/And/But) de um arquivo . feature
            
            Args:  
                feature_content: Conteúdo do arquivo .feature em Gherkin
                
            Returns:
                Lista de steps únicos encontrados
            """
            steps = []
            for line in feature_content.split('\n'):
                line = line. strip()
                if line.startswith(('Given ', 'When ', 'Then ', 'And ', 'But ')):
                    steps.append(line)
            
            unique_steps = list(dict.fromkeys(steps))
            return "\n".join(unique_steps)
        
        @tool
        def analyze_step_pattern(step:  str, language: str) -> str:
            """
            Analisa um step e mostra como ficaria o padrão na linguagem alvo
            
            Args:  
                step: Step Gherkin (ex: "Given I have 5 items")
                language: Linguagem alvo (javascript, typescript, ruby, java)
                
            Returns:
                Análise do padrão com regex e parâmetros
            """
            try:
                template = get_template(language)
                pattern = template.extract_parameter_pattern(step)
                
                result = f"""
Step Original: {pattern. original_step}
Tipo:  {pattern.step_type}
Padrão ({language}): {pattern.pattern_regex}
Parâmetros:  {len(pattern.parameters)}
"""
                for i, param in enumerate(pattern.parameters):
                    result += f"  - {param['name']}: {param['type']} = '{param['value']}'\n"
                
                return result
            except Exception as e:
                return f"❌ Erro ao analisar:  {e}"
        
        @tool
        def get_language_syntax_guide(language: str) -> str:
            """
            Retorna guia de sintaxe completo para a linguagem específica
            
            Args:  
                language: Linguagem (javascript, typescript, ruby, java)
                
            Returns:
                Guia de sintaxe e exemplos completos
            """
            guides = {
                "javascript": """
=== JavaScript (CommonJS) Syntax Guide ===

IMPORTS:
const { Given, When, Then } = require('@cucumber/cucumber');

PARAMETER PATTERNS:
- {string} → string values
- {int} → integer numbers
- {float} → decimal numbers

FUNCTION SYNTAX:
Given('pattern with {string}', async function(paramName) {
  // TODO: implement
});

EXAMPLE:
const { Given, When, Then } = require('@cucumber/cucumber');

Given('I am on the {string} page', async function(pageName) {
  // TODO: implement
  await this.page.goto(`/${pageName}`);
});

When('I enter {int} as quantity', async function(quantity) {
  // TODO: implement
});

Then('I should see {string} message', async function(message) {
  // TODO: implement
});
""",
                "typescript":  """
=== TypeScript Syntax Guide ===

IMPORTS:  
import { Given, When, Then } from '@cucumber/cucumber';

PARAMETER PATTERNS:
- {string} → string type
- {int} → number type
- {float} → number type

FUNCTION SYNTAX (Arrow Functions):
Given('pattern with {string}', async (paramName: string) => {
  // TODO: implement
});

TYPE ANNOTATIONS:
- ALWAYS add parameter types
- string → string
- int/float → number
- Optional:  add return type Promise<void>

EXAMPLE: 
import { Given, When, Then } from '@cucumber/cucumber';

Given('I am on the {string} page', async (pageName: string) => {
  // TODO: implement
  await page.goto(`/${pageName}`);
});

When('I enter {int} as quantity', async (quantity: number) => {
  // TODO: implement
});
""",
                "ruby": """
=== Ruby Syntax Guide ===

IMPORTS:
# NO imports needed for Ruby Cucumber

PARAMETER PATTERNS (Regex):
- "(.*? )" → string capture
- (\\d+) → integer capture
- (\\d+\\.\\d+) → float capture

BLOCK SYNTAX:
Given(/^pattern with "(.*?)"$/) do |param_name|
  # TODO: implement
  pending
end

EXAMPLE:
Given(/^I am on the home page$/) do
  visit '/home'
end

When(/^I click on "(.*?)"$/) do |button_name|
  click_button button_name
end

Then(/^I should see "(.*?)"$/) do |expected_text|
  expect(page).to have_content(expected_text)
end
""",
                "java": """
=== Java Syntax Guide ===

IMPORTS:
import io.cucumber.java.en.*;

PARAMETER PATTERNS (Regex in annotations):
- \\\"(.*?)\\\" → String capture
- (\\\\d+) → int capture
- (\\\\d+\\\\.\\\\d+) → double capture

METHOD SYNTAX:
@Given("^pattern with \\\"(.*?)\\\"$")
public void methodName(String paramName) {
    // TODO: implement
    throw new io.cucumber.java.PendingException();
}

EXAMPLE:
import io.cucumber.java.en.*;

public class StepDefinitions {
    
    @Given("^I am on the \\\"(.*?)\\\" page$")
    public void iAmOnPage(String pageName) {
        // TODO: implement
        throw new io.cucumber.java.PendingException();
    }
    
    @When("^I enter (\\\\d+) as quantity$")
    public void iEnterQuantity(int quantity) {
        // TODO: implement
        throw new io.cucumber.java.PendingException();
    }
}
"""
            }
            
            return guides.get(language. lower(), "❌ Linguagem não suportada.  Use:  javascript, typescript, ruby, java")
        
        @tool
        def validate_step_definition_syntax(code: str, language: str) -> str:
            """
            Valida se o código gerado está sintaticamente correto
            
            Args:
                code: Código step definition gerado
                language: Linguagem do código
                
            Returns:
                Resultado da validação
            """
            validations = {
                "javascript":  [
                    ("require('@cucumber/cucumber')", "✅ Import correto"),
                    ("async function", "✅ Async function"),
                    ("// TODO", "✅ TODO comments")
                ],
                "typescript":  [
                    ("import { Given, When, Then }", "✅ Import correto"),
                    ("async (", "✅ Arrow function"),
                    (":  string", "✅ Type annotations"),
                    ("// TODO", "✅ TODO comments")
                ],
                "ruby": [
                    ("Given(/^", "✅ Regex pattern"),
                    ("do", "✅ Block syntax"),
                    ("end", "✅ Block closing")
                ],
                "java":  [
                    ("import io. cucumber.java.en", "✅ Import correto"),
                    ("@Given", "✅ Annotations"),
                    ("public void", "✅ Method declaration"),
                    ("PendingException", "✅ Pending exception")
                ]
            }
            
            checks = validations.get(language. lower(), [])
            results = []
            
            for pattern, message in checks:
                if pattern in code:
                    results.append(f"  {message}")
                else:
                    results.append(f"  ❌ Faltando: {pattern}")
            
            return f"Validação para {language}:\n" + "\n".join(results)
        
        return [
            extract_steps_from_feature,
            analyze_step_pattern,
            get_language_syntax_guide,
            validate_step_definition_syntax
        ]
    
    def generate_step_definitions(
        self,
        feature_content: str,
        language: str,
        existing_steps: str = "",
        system_code: str = "",
        feature_name: str = None
    ) -> str:
        """
        Gera step definitions usando o agente (create_agent)
        
        Args:
            feature_content:  Conteúdo do arquivo .feature
            language: Linguagem alvo
            existing_steps: Step definitions existentes (contexto)
            system_code:  Código do sistema (contexto adicional)
            feature_name:  Nome da feature
            
        Returns:  
            Código dos step definitions gerados
        """
        console.print(f"\n🤖 Gerando step definitions para {language}...")
        
        # Valida linguagem
        try:
            template = get_template(language)
            console.print(f"   Template:  {template.language_name} (. {template.file_extension})")
        except ValueError as e:
            console.print(f"❌ {e}")
            return ""
        
        # Constrói prompt estruturado
        user_message = self._build_generation_request(
            feature_content=feature_content,
            language=language,
            existing_steps=existing_steps,
            system_code=system_code,
            feature_name=feature_name
        )
        
        try:
            console.print("   📡 Invocando agente com create_agent...")
            
            # Invoca agente usando BaseAgent. invoke
            output = self.invoke({
                "messages": [HumanMessage(content=user_message)]
            })
            
            # =====================================================================
            # CORREÇÃO:  Output agora já vem como string (graças ao BaseAgent)
            # =====================================================================
            console.print(f"   📦 Tipo do resultado: {type(output)}")
            
            # Converter para string se necessário
            if not isinstance(output, str):
                output = str(output)
            
            # Limpa markdown e JSON artifacts
            output = self._clean_code_output(output)
            
            # Validação de tamanho
            if not output or len(output. strip()) < 50:
                console.print(f"⚠️ Output muito curto ({len(output)} chars), usando fallback...")
                return self._generate_fallback(feature_content, language, feature_name, template)
            
            # Verificar se o output ainda contém JSON de tool calls
            if output. strip().startswith('```json') or '"name": ' in output[: 100]:
                console.print(f"⚠️ Output contém tool call JSON ao invés de código, usando fallback...")
                return self._generate_fallback(feature_content, language, feature_name, template)
            
            console.print(f"   ✅ Agente gerou {len(output)} caracteres")
            return output
            
        except Exception as e:  
            console.print(f"❌ Erro no agente: {e}")
            console.print(f"   Usando geração fallback...")
            return self._generate_fallback(feature_content, language, feature_name, template)
    
    def _build_generation_request(
        self,
        feature_content:  str,
        language: str,
        existing_steps: str,
        system_code: str,
        feature_name: str
    ) -> str:
        """Constrói request estruturado para o agente"""
        
        request = f"""TASK: Generate complete step definitions for Cucumber
LANGUAGE: {language}
FEATURE NAME: {feature_name or 'Feature'}

FEATURE FILE CONTENT:
```gherkin
{feature_content}
```
"""
        
        if existing_steps:
            request += f"""
EXISTING STEP DEFINITIONS (for reference and style):
```{language}
{existing_steps[: 1500]}
```
"""
        
        if system_code:
            request += f"""
SYSTEM CODE CONTEXT:
{system_code[:800]}
"""
        
        request += f"""
INSTRUCTIONS:
1. Use 'get_language_syntax_guide' tool to understand {language} syntax
2. Use 'extract_steps_from_feature' tool to get all steps
3. For each unique step, generate the correct step definition
4. Follow the EXACT syntax from the language guide
5. Return ONLY the final {language} code
6. DO NOT return JSON or tool calls in your response
7. DO NOT wrap code in markdown blocks
8. Generate the complete code file now. 
"""
        
        return request

    def _clean_code_output(self, output: str) -> str:
        """Remove markdown code blocks e artefatos JSON"""
        lines = output.split('\n')
        
        # Remove blocos JSON de tool calls
        cleaned_lines = []
        skip_json = False
        
        for line in lines:
            # Detectar início de bloco JSON
            if line.strip().startswith('```json'):
                skip_json = True
                continue
            
            # Detectar fim de bloco JSON
            if skip_json and line.strip() == '```':
                skip_json = False
                continue
            
            # Pular linhas dentro de JSON
            if skip_json: 
                continue
            
            cleaned_lines.append(line)
        
        output = '\n'.join(cleaned_lines)
        
        # Remove markdown code blocks normais
        lines = output.split('\n')
        
        # Remove primeira linha se for ```language
        if lines and lines[0].strip().startswith('```'):
            lines = lines[1:]
        
        # Remove última linha se for ```
        if lines and lines[-1].strip() == '```':
            lines = lines[:-1]
        
        return '\n'.join(lines).strip()

    def _generate_fallback(self, feature_content: str, language: str, feature_name: str, template) -> str:
        """Geração direta usando templates (fallback quando agente falha)"""
        console.print(f"🔧 Gerando step definitions com template direto (fallback)...")
        
        steps = []
        for line in feature_content.split('\n'):
            line = line. strip()
            if line.startswith(('Given ', 'When ', 'Then ', 'And ', 'But ')):
                steps. append(line)
        
        unique_steps = list(dict. fromkeys(steps))
        console.print(f"   Encontrados {len(unique_steps)} steps únicos")
        
        step_defs = []
        for step in unique_steps:
            try:  
                pattern = template.extract_parameter_pattern(step)
                step_def = template.generate_step_definition(pattern)
                step_defs.append(step_def)
            except Exception as e:
                console. print(f"⚠️ Erro ao processar step '{step[: 50]}... ': {e}")
        
        full_code = template.wrap_step_definitions(step_defs)
        console.print(f"✅ Gerados {len(step_defs)} step definitions ({len(full_code)} chars)")
        
        return full_code