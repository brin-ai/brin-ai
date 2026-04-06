"""
Testes para ProjectAnalyzer.

Valida que:
1. Arquivos de suporte são identificados corretamente
2. Step definitions são IGNORADOS (never look at ground truth)
3. Imports, utilities e patterns são extraídos
4. ProjectKnowledge é formatado corretamente
"""

import json
import tempfile
from pathlib import Path

import pytest

from src.core.project_analyzer import (
    ProjectAnalyzer,
    ProjectKnowledge,
    analyze_project,
)


class TestProjectKnowledge:
    """Testes para a classe ProjectKnowledge."""
    
    def test_empty_knowledge(self):
        """Conhecimento vazio deve ter valores default."""
        knowledge = ProjectKnowledge(repository="test/repo", language="nodejs")
        
        assert knowledge.repository == "test/repo"
        assert knowledge.language == "nodejs"
        assert knowledge.support_files == []
        assert knowledge.common_imports == []
        assert knowledge.available_utilities == {}
        assert knowledge.http_client is None
    
    def test_to_context_string_empty(self):
        """Contexto vazio deve retornar apenas header."""
        knowledge = ProjectKnowledge(repository="test/repo", language="nodejs")
        context = knowledge.to_context_string()
        
        assert "Conhecimento do Projeto: test/repo" in context
        assert len(context) < 200  # Should be minimal
    
    def test_to_context_string_full(self):
        """Contexto completo deve incluir todas as seções."""
        knowledge = ProjectKnowledge(
            repository="test/repo",
            language="nodejs",
            common_imports=["import axios from 'axios';", "import { expect } from 'chai';"],
            http_client="axios",
            assertion_library="chai",
            available_utilities={"helper.js::makeRequest": "makeRequest(url, options)"},
            setup_patterns=["BeforeAll usage detected"],
            library_usage_examples={"axios": "axios.get('/api/users')"},
        )
        
        context = knowledge.to_context_string()
        
        assert "Conhecimento do Projeto: test/repo" in context
        assert "Imports Comuns" in context
        assert "axios" in context
        assert "HTTP Client" in context
        assert "Assertions" in context
        assert "chai" in context
        assert "Utilities Disponíveis" in context
        assert "makeRequest" in context
        assert "Setup/Teardown" in context
        assert "BeforeAll" in context
    
    def test_to_context_string_max_chars(self):
        """Contexto deve respeitar limite de caracteres."""
        knowledge = ProjectKnowledge(
            repository="test/repo",
            language="nodejs",
            common_imports=["import axios from 'axios';"] * 100,
            available_utilities={f"util{i}": f"function{i}()" for i in range(50)},
        )
        
        context = knowledge.to_context_string(max_chars=500)
        
        assert len(context) <= 560  # Some buffer for truncation message
        # If there's a lot of content, it should be truncated
        if len(" ".join(knowledge.common_imports)) > 400:
            assert "truncado" in context or len(context) < 600


class TestProjectAnalyzer:
    """Testes para ProjectAnalyzer."""
    
    @pytest.fixture
    def temp_repo(self):
        """Cria um repositório temporário para testes."""
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_path = Path(tmpdir)
            
            # Estrutura de diretórios
            (repo_path / "support").mkdir()
            (repo_path / "features").mkdir()
            (repo_path / "features" / "steps").mkdir()
            
            # package.json
            package_json = {
                "dependencies": {
                    "axios": "^1.0.0",
                    "@cucumber/cucumber": "^10.0.0"
                },
                "devDependencies": {
                    "chai": "^4.0.0"
                }
            }
            (repo_path / "package.json").write_text(json.dumps(package_json))
            
            # Support file (DEVE ser analisado)
            support_code = """
import axios from 'axios';
import { expect } from 'chai';

export async function makeRequest(url: string) {
    const response = await axios.get(url);
    return response.data;
}

export const validateResponse = (data: any) => {
    expect(data).to.not.be.null;
};
"""
            (repo_path / "support" / "helpers.ts").write_text(support_code)
            
            # Step definition file (NÃO DEVE ser analisado - ground truth!)
            step_code = """
import { Given, When, Then } from '@cucumber/cucumber';
import { makeRequest } from '../support/helpers';

Given('I have data', async function() {
    this.data = await makeRequest('/api/data');
});

When('I validate it', function() {
    expect(this.data).to.exist;
});
"""
            (repo_path / "features" / "steps" / "api.steps.ts").write_text(step_code)
            
            # Hooks file (DEVE ser analisado)
            hooks_code = """
import { BeforeAll, AfterAll } from '@cucumber/cucumber';

BeforeAll(async () => {
    console.log('Starting tests');
});

AfterAll(async () => {
    console.log('Finished tests');
});
"""
            (repo_path / "support" / "hooks.ts").write_text(hooks_code)
            
            yield repo_path
    
    def test_find_support_files(self, temp_repo):
        """Deve encontrar apenas arquivos de suporte."""
        analyzer = ProjectAnalyzer(str(temp_repo), "nodejs")
        support_files = analyzer._find_support_files()
        
        file_names = [f.name for f in support_files]
        
        # DEVE incluir
        assert "helpers.ts" in file_names
        assert "hooks.ts" in file_names
        assert "package.json" in file_names
        
        # NÃO DEVE incluir (ground truth!)
        assert "api.steps.ts" not in file_names
        assert not any("steps" in str(f) and f.suffix in ['.ts', '.js'] for f in support_files)
    
    def test_analyze_extracts_imports(self, temp_repo):
        """Deve extrair imports comuns."""
        knowledge = analyze_project(str(temp_repo), "test/repo", "nodejs")
        
        import_strings = " ".join(knowledge.common_imports)
        
        assert "axios" in import_strings
        assert "chai" in import_strings or "expect" in import_strings
        
        # NÃO deve incluir imports de step definitions (ground truth)
        assert "@cucumber/cucumber" not in import_strings or "Given" not in import_strings
    
    def test_analyze_extracts_utilities(self, temp_repo):
        """Deve extrair funções helper."""
        knowledge = analyze_project(str(temp_repo), "test/repo", "nodejs")
        
        util_names = list(knowledge.available_utilities.values())
        util_str = " ".join(util_names)
        
        assert "makeRequest" in util_str
        assert "validateResponse" in util_str
    
    def test_analyze_detects_http_client(self, temp_repo):
        """Deve detectar HTTP client (axios)."""
        knowledge = analyze_project(str(temp_repo), "test/repo", "nodejs")
        
        assert knowledge.http_client == "axios"
    
    def test_analyze_detects_assertion_library(self, temp_repo):
        """Deve detectar assertion library (chai)."""
        knowledge = analyze_project(str(temp_repo), "test/repo", "nodejs")
        
        assert knowledge.assertion_library == "chai"
    
    def test_analyze_extracts_setup_patterns(self, temp_repo):
        """Deve detectar BeforeAll/AfterAll."""
        knowledge = analyze_project(str(temp_repo), "test/repo", "nodejs")
        
        assert len(knowledge.setup_patterns) > 0
        pattern_str = " ".join(knowledge.setup_patterns)
        assert "BeforeAll" in pattern_str or "AfterAll" in pattern_str
    
    def test_analyze_extracts_code_patterns(self, temp_repo):
        """Deve identificar padrões de código."""
        knowledge = analyze_project(str(temp_repo), "test/repo", "nodejs")
        
        patterns_str = " ".join(knowledge.code_patterns)
        
        # Deve sugerir uso de axios
        assert "axios" in patterns_str.lower()
        
        # Deve sugerir uso de chai
        assert "chai" in patterns_str.lower()
    
    def test_never_looks_at_step_definitions(self, temp_repo):
        """CRÍTICO: Nunca deve analisar step definitions (ground truth)."""
        knowledge = analyze_project(str(temp_repo), "test/repo", "nodejs")
        
        # Step definition file não deve estar em support_files
        assert not any("api.steps.ts" in sf for sf in knowledge.support_files)
        
        # Given/When/Then não devem aparecer em utilities
        util_str = str(knowledge.available_utilities)
        assert "Given" not in util_str
        assert "When" not in util_str
        assert "Then" not in util_str
        
        # Imports de cucumber devem vir apenas de hooks (se houver), não de steps
        # Mas preferencialmente não deve capturar Given/When/Then
        import_str = " ".join(knowledge.common_imports)
        if "Given" in import_str or "When" in import_str or "Then" in import_str:
            pytest.fail("Step definition keywords found in imports - ground truth leak!")


class TestIntegration:
    """Testes de integração do ProjectAnalyzer."""
    
    def test_analyze_project_function(self):
        """Função helper analyze_project deve funcionar."""
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_path = Path(tmpdir)
            
            # Minimal package.json
            (repo_path / "package.json").write_text('{"dependencies": {}}')
            
            knowledge = analyze_project(str(repo_path), "test/repo", "nodejs")
            
            assert knowledge.repository == "test/repo"
            assert knowledge.language == "nodejs"
            assert isinstance(knowledge.support_files, list)
    
    def test_context_string_usable_in_prompts(self):
        """Contexto deve ser injetável em prompts."""
        knowledge = ProjectKnowledge(
            repository="test/repo",
            language="nodejs",
            http_client="axios",
            assertion_library="chai",
            common_imports=["import axios from 'axios';"],
        )
        
        context = knowledge.to_context_string()
        
        # Deve ser string válida
        assert isinstance(context, str)
        assert len(context) > 0
        
        # Deve conter informações úteis
        assert "axios" in context
        assert "chai" in context
        
        # Deve ser formatado de forma legível
        assert "###" in context or "##" in context  # Markdown headers
