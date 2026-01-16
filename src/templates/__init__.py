"""Templates module"""
from .base import LanguageTemplate, StepPattern
from .javascript import JavaScriptTemplate
from . typescript import TypeScriptTemplate
from .ruby import RubyTemplate
from . java import JavaTemplate

LANGUAGE_TEMPLATES = {
    "javascript": JavaScriptTemplate(),
    "typescript": TypeScriptTemplate(),
    "ruby": RubyTemplate(),
    "java": JavaTemplate(),
}

def get_template(language: str) -> LanguageTemplate:
    """Retorna o template apropriado para a linguagem"""
    lang_lower = language.lower()
    
    if lang_lower not in LANGUAGE_TEMPLATES: 
        raise ValueError(
            f"Linguagem '{language}' não suportada. "
            f"Use uma das:  {list(LANGUAGE_TEMPLATES.keys())}"
        )
    
    return LANGUAGE_TEMPLATES[lang_lower]

__all__ = [
    "LanguageTemplate",
    "StepPattern",
    "JavaScriptTemplate",
    "TypeScriptTemplate",
    "RubyTemplate",
    "JavaTemplate",
    "get_template",
]