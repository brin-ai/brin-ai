"""
Template para geração de Step Definitions em TypeScript
"""

from typing import Optional
from .base import LanguageTemplate, StepPattern
from .javascript import JavaScriptTemplate


class TypeScriptTemplate(JavaScriptTemplate):
    """Template para TypeScript (Cucumber.js com tipos)"""
    
    def __init__(self):
        super().__init__(use_es6=True)
    
    @property
    def language_name(self) -> str:
        return "TypeScript"
    
    @property
    def file_extension(self) -> str:
        return "ts"
    
    def generate_imports(self) -> str:
        return """import { Given, When, Then } from '@cucumber/cucumber';
import { expect } from '@playwright/test';  // ou chai, jest, etc"""
    
    def _map_type_to_ts(self, param_type: str) -> str:
        """Mapeia tipo do parâmetro para TypeScript"""
        type_map = {
            "string": "string",
            "int": "number",
            "float": "number",
        }
        return type_map. get(param_type, "any")
    
    def generate_step_definition(
        self,
        step_pattern: StepPattern,
        implementation_hint: Optional[str] = None
    ) -> str:
        """Gera step definition TypeScript com tipos"""
        
        # Monta parâmetros com tipos
        params = ", ".join([
            f"{p['name']}: {self._map_type_to_ts(p['type'])}"
            for p in step_pattern.parameters
        ])
        
        keyword = step_pattern.step_type
        if keyword in ["And", "But"]:
            keyword = "Given"
        
        if implementation_hint:
            body = f"  {implementation_hint}"
        else:
            body = "  // TODO: Implementar este step\n  return 'pending';"
        
        return f"""{keyword}('{step_pattern.pattern_regex}', async ({params}) => {{
{body}
}});"""