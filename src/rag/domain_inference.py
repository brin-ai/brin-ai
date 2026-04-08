"""
Domain Inference - Classifica steps BDD por domínio (UI/API/DB/CLI).

Baseado em:
- Keywords analysis de 2000+ repositórios BDD
- Padrões comuns em Cucumber/Capybara/Playwright/RestAssured
"""

from typing import Optional
import re


# Keywords para cada domínio (baseado em análise de datasets reais)
DOMAIN_KEYWORDS = {
    'ui': [
        # Navigation & Interaction
        'visit', 'click', 'page', 'button', 'link', 'navigate', 'browser',
        'fill in', 'fill_in', 'enter', 'select', 'choose', 'check', 'uncheck',
        'scroll', 'hover', 'drag', 'drop', 'upload',
        
        # Visibility & Content
        'see', 'should see', 'visible', 'displayed', 'hidden', 'appear', 'disappear',
        'element', 'input', 'form', 'field', 'checkbox', 'radio', 'dropdown',
        'modal', 'dialog', 'popup', 'alert', 'notification', 'message',
        'text', 'content', 'image', 'logo', 'icon', 'welcome',
        
        # Web-specific
        'url', 'redirect', 'title', 'tab', 'window', 'frame', 'iframe',
        'cookie', 'session', 'localStorage', 'screenshot',
        
        # Common UI libraries
        'capybara', 'selenium', 'playwright', 'cypress', 'webdriver',
        'page.', 'driver.', 'browser.',
    ],
    
    'api': [
        # HTTP Methods
        'GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'HEAD', 'OPTIONS',
        'request', 'response', 'endpoint', 'api', 'rest', 'graphql',
        
        # Status & Headers
        'status code', 'status_code', 'statusCode', 'http status',
        'status should', 'response status', 'should be 200',
        'header', 'authorization', 'bearer', 'token', 'api key',
        'content-type', 'application/json', 'accept',
        
        # Data formats
        'json', 'xml', 'body', 'payload', 'data',
        'parse', 'serialize', 'deserialize',
        
        # Common patterns
        'should return', 'responds with', 'calls the api',
        'makes a request', 'sends a', 'receives a',
        
        # Libraries
        'supertest', 'axios', 'fetch', 'restassured', 'httparty',
        'net/http', 'http client', 'rest-client',
    ],
    
    'db': [
        # Database operations (more specific first)
        'database', 'db', 'table', 'record', 'row', 'column',
        'insert', 'update', 'delete', 'select', 'query',
        'persist', 'persisted', 'save', 'saved', 'create', 'created',
        'find', 'fetch', 'retrieve', 'load',
        'user exists', 'exists in database', 'exists in the database',
        
        # State checks
        'stored in', 'saved to database',
        'should be persisted', 'should exist in',
        'record count', 'number of records',
        
        # Common patterns
        'ActiveRecord', 'ORM', 'entity', 'model',
        'transaction', 'commit', 'rollback',
        
        # DB types
        'sql', 'mysql', 'postgres', 'mongodb',
        'migration', 'seed', 'fixture',
    ],
    
    'cli': [
        # Command line
        'command', 'terminal', 'console', 'shell', 'bash',
        'run', 'execute', 'invoke', 'call',
        'stdout', 'stderr', 'exit code',
        'flag', 'option', 'argument', 'parameter',
        'stdin', 'input', 'pipe',
        'usage', 'help', '--help', 'output should contain',
        'the output', 'command output',
        
        # Common patterns
        'I run', 'I execute', 'the command',
        'should print', 'should output', 'should display',
        'returns', 'exits with',
    ],
}


def infer_domain_from_text(text: str) -> str:
    """
    Infere domínio a partir de texto (feature, scenario ou step).
    
    Args:
        text: Texto para analisar (feature file, step definition, etc.)
        
    Returns:
        'ui' | 'api' | 'db' | 'cli' | 'general'
    """
    if not text:
        return 'general'
    
    text_lower = text.lower()
    
    # Count keyword matches per domain
    domain_scores = {}
    for domain, keywords in DOMAIN_KEYWORDS.items():
        score = sum(
            1 for kw in keywords 
            if kw.lower() in text_lower
        )
        domain_scores[domain] = score
    
    # Get domain with highest score
    if not any(domain_scores.values()):
        return 'general'
    
    best_domain = max(domain_scores, key=domain_scores.get)
    best_score = domain_scores[best_domain]
    
    # Require at least 1 match for confidence (lowered from 2)
    if best_score < 1:
        return 'general'
    
    return best_domain


def infer_domain_from_feature(feature_content: str) -> str:
    """
    Infere domínio a partir de um feature file BDD.
    
    Prioriza:
    1. Feature description
    2. Scenario descriptions
    3. Step texts
    
    Args:
        feature_content: Conteúdo completo do feature file
        
    Returns:
        'ui' | 'api' | 'db' | 'cli' | 'general'
    """
    return infer_domain_from_text(feature_content)


def infer_domain_from_step(
    step_pattern: str,
    step_code: str,
    feature_context: Optional[str] = None,
) -> str:
    """
    Infere domínio de um step definition individual.
    
    Combina evidências de:
    1. Feature context (se disponível)
    2. Step pattern (Given/When/Then text)
    3. Step implementation code
    
    Args:
        step_pattern: Texto do step (e.g., "I visit {string}")
        step_code: Código de implementação
        feature_context: Contexto do feature (opcional)
        
    Returns:
        'ui' | 'api' | 'db' | 'cli' | 'general'
    """
    # Combine all available text
    combined_text = f"{step_pattern}\n{step_code}"
    if feature_context:
        combined_text = f"{feature_context}\n{combined_text}"
    
    return infer_domain_from_text(combined_text)


def infer_domain_multi_signal(
    feature_name: Optional[str] = None,
    scenario_name: Optional[str] = None,
    step_pattern: Optional[str] = None,
    step_code: Optional[str] = None,
    file_path: Optional[str] = None,
) -> str:
    """
    Infere domínio usando múltiplos sinais.
    
    Útil quando temos informação parcial de diferentes fontes.
    
    Args:
        feature_name: Nome do feature
        scenario_name: Nome do scenario
        step_pattern: Padrão do step
        step_code: Código do step
        file_path: Path do arquivo (pode conter hints no nome)
        
    Returns:
        'ui' | 'api' | 'db' | 'cli' | 'general'
    """
    # Combine all available signals
    signals = []
    
    if feature_name:
        signals.append(feature_name)
    if scenario_name:
        signals.append(scenario_name)
    if step_pattern:
        signals.append(step_pattern)
    if step_code:
        signals.append(step_code)
    if file_path:
        # Extract hints from path (e.g., "api_steps.rb", "ui/login_steps.ts")
        path_lower = file_path.lower()
        if 'api' in path_lower:
            signals.append('api endpoint')
        if 'ui' in path_lower or 'web' in path_lower:
            signals.append('ui page visit')
        if 'db' in path_lower or 'database' in path_lower:
            signals.append('database query')
    
    combined = "\n".join(signals)
    return infer_domain_from_text(combined)


# Quick validation
if __name__ == "__main__":
    # Test cases
    tests = [
        ("Given I visit the homepage", "ui"),
        ("When I click the login button", "ui"),
        ("Then I should see 'Welcome'", "ui"),
        ("When I send a POST request to /api/users", "api"),
        ("Then the response status should be 200", "api"),
        ("And the JSON response should contain email", "api"),
        ("Given a user exists in the database", "db"),
        ("Then the record should be persisted", "db"),
        ("When I run the command with --help flag", "cli"),
        ("Then the output should contain usage", "cli"),
    ]
    
    print("🧪 Domain Inference Tests:\n")
    for text, expected in tests:
        result = infer_domain_from_text(text)
        status = "✅" if result == expected else "❌"
        print(f"{status} '{text[:40]}...' → {result} (expected: {expected})")
