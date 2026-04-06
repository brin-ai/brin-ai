"""
Testes para o sistema de diffs.

Valida:
- Criação e validação de CodeDiff
- Aplicação de diffs (REPLACE, INSERT, DELETE, APPEND)
- Match fuzzy e com contexto
- Tratamento de erros
- Edge cases
"""

import pytest
from src.core.diff_system import (
    CodeDiff,
    DiffApplicator,
    DiffOperation,
    DiffValidationError,
    create_replace_diff,
    create_insert_diff,
    create_delete_diff,
    create_append_diff,
    compute_similarity,
)


# ═══════════════════════════════════════════════════════════════════
# Testes de CodeDiff
# ═══════════════════════════════════════════════════════════════════

def test_codediff_validation_replace():
    """REPLACE deve ter old_code e new_code."""
    diff = CodeDiff(operation=DiffOperation.REPLACE, old_code="old", new_code="new")
    diff.validate()  # Não deve lançar exceção
    
    with pytest.raises(DiffValidationError):
        CodeDiff(operation=DiffOperation.REPLACE, old_code="old").validate()


def test_codediff_validation_insert():
    """INSERT deve ter new_code."""
    diff = CodeDiff(operation=DiffOperation.INSERT, new_code="code")
    diff.validate()
    
    with pytest.raises(DiffValidationError):
        CodeDiff(operation=DiffOperation.INSERT).validate()


def test_codediff_validation_delete():
    """DELETE deve ter old_code."""
    diff = CodeDiff(operation=DiffOperation.DELETE, old_code="code")
    diff.validate()
    
    with pytest.raises(DiffValidationError):
        CodeDiff(operation=DiffOperation.DELETE).validate()


def test_codediff_serialization():
    """To/from dict deve preservar dados."""
    diff = CodeDiff(
        operation=DiffOperation.REPLACE,
        old_code="old",
        new_code="new",
        reason="test",
        line_number=10,
    )
    
    data = diff.to_dict()
    restored = CodeDiff.from_dict(data)
    
    assert restored.operation == diff.operation
    assert restored.old_code == diff.old_code
    assert restored.new_code == diff.new_code
    assert restored.reason == diff.reason
    assert restored.line_number == diff.line_number


# ═══════════════════════════════════════════════════════════════════
# Testes de DiffApplicator - REPLACE
# ═══════════════════════════════════════════════════════════════════

def test_apply_simple_replace():
    """REPLACE básico deve funcionar."""
    code = "import axios from 'axios-old';\nconst x = 1;"
    diff = create_replace_diff(
        old_code="import axios from 'axios-old';",
        new_code="import axios from 'axios';",
        reason="fix import"
    )
    
    applicator = DiffApplicator(code)
    result = applicator.apply_all([diff])
    
    assert "axios-old" not in result
    assert "import axios from 'axios';" in result
    assert "const x = 1;" in result


def test_apply_multiline_replace():
    """REPLACE com múltiplas linhas."""
    code = """function old() {
    return 1;
}
const x = 2;"""
    
    diff = create_replace_diff(
        old_code="""function old() {
    return 1;
}""",
        new_code="""function newFunc() {
    return 2;
}""",
        reason="rename function"
    )
    
    applicator = DiffApplicator(code)
    result = applicator.apply_all([diff])
    
    assert "function newFunc()" in result
    assert "return 2;" in result
    assert "const x = 2;" in result


def test_apply_fuzzy_replace():
    """REPLACE deve funcionar com whitespace diferente."""
    code = "function  test()  {\n  return   1;\n}"
    diff = create_replace_diff(
        old_code="function test() {\n return 1;\n}",
        new_code="function test() {\n return 2;\n}",
    )
    
    applicator = DiffApplicator(code, strict=False)
    result = applicator.apply_all([diff])
    
    assert "return 2;" in result or "return   2;" in result


# ═══════════════════════════════════════════════════════════════════
# Testes de DiffApplicator - INSERT
# ═══════════════════════════════════════════════════════════════════

def test_apply_insert_with_context():
    """INSERT após contexto específico."""
    code = """import axios from 'axios';

const x = 1;"""
    
    diff = create_insert_diff(
        new_code="import { expect } from 'chai';",
        after_context="import axios from 'axios';",
        reason="add chai import"
    )
    
    applicator = DiffApplicator(code)
    result = applicator.apply_all([diff])
    
    assert "import axios from 'axios';" in result
    assert "import { expect } from 'chai';" in result
    assert result.index("axios") < result.index("chai")


def test_apply_insert_without_context():
    """INSERT sem contexto vai pro início."""
    code = "const x = 1;"
    diff = create_insert_diff(
        new_code="// Header comment",
        after_context=None,
    )
    
    applicator = DiffApplicator(code)
    result = applicator.apply_all([diff])
    
    assert result.startswith("// Header comment")


# ═══════════════════════════════════════════════════════════════════
# Testes de DiffApplicator - DELETE
# ═══════════════════════════════════════════════════════════════════

def test_apply_delete():
    """DELETE deve remover código."""
    code = """import bad from 'bad-module';
import good from 'good-module';
const x = 1;"""
    
    diff = create_delete_diff(
        old_code="import bad from 'bad-module';",
        reason="remove invalid import"
    )
    
    applicator = DiffApplicator(code)
    result = applicator.apply_all([diff])
    
    assert "bad-module" not in result
    assert "good-module" in result
    assert "const x = 1;" in result


# ═══════════════════════════════════════════════════════════════════
# Testes de DiffApplicator - APPEND
# ═══════════════════════════════════════════════════════════════════

def test_apply_append():
    """APPEND deve adicionar ao final."""
    code = "const x = 1;"
    diff = create_append_diff(
        new_code="export default x;",
        reason="add export"
    )
    
    applicator = DiffApplicator(code)
    result = applicator.apply_all([diff])
    
    assert result.strip().endswith("export default x;")


# ═══════════════════════════════════════════════════════════════════
# Testes de múltiplos diffs
# ═══════════════════════════════════════════════════════════════════

def test_apply_multiple_diffs():
    """Múltiplos diffs devem ser aplicados em ordem."""
    code = """import old from 'old';
const x = 1;"""
    
    diffs = [
        create_replace_diff("import old from 'old';", "import new from 'new';"),
        create_append_diff("const y = 2;"),
    ]
    
    applicator = DiffApplicator(code)
    result = applicator.apply_all(diffs)
    
    assert "import new from 'new';" in result
    assert "const x = 1;" in result
    assert "const y = 2;" in result


def test_apply_with_failures_non_strict():
    """Em modo non-strict, continua após falha."""
    code = "const x = 1;"
    
    diffs = [
        create_replace_diff("nonexistent", "new"),  # Vai falhar
        create_append_diff("const y = 2;"),         # Deve aplicar
    ]
    
    applicator = DiffApplicator(code, strict=False)
    result = applicator.apply_all(diffs)
    
    assert "const y = 2;" in result
    assert len(applicator.failed_diffs) == 1
    assert len(applicator.applied_diffs) == 1


def test_apply_with_failures_strict():
    """Em modo strict, lança exceção."""
    code = "const x = 1;"
    
    diffs = [
        create_replace_diff("nonexistent", "new"),
    ]
    
    applicator = DiffApplicator(code, strict=True)
    
    with pytest.raises(DiffValidationError):
        applicator.apply_all(diffs)


# ═══════════════════════════════════════════════════════════════════
# Testes de edge cases
# ═══════════════════════════════════════════════════════════════════

def test_empty_diffs_list():
    """Lista vazia de diffs retorna código original."""
    code = "const x = 1;"
    applicator = DiffApplicator(code)
    result = applicator.apply_all([])
    assert result == code


def test_diff_summary():
    """Summary deve conter informações corretas."""
    code = "const x = 1;"
    diffs = [
        create_append_diff("const y = 2;"),
        create_replace_diff("nonexistent", "new"),  # Vai falhar
    ]
    
    applicator = DiffApplicator(code, strict=False)
    applicator.apply_all(diffs)
    
    summary = applicator.get_diff_summary()
    assert summary["total_diffs"] == 2
    assert summary["applied"] == 1
    assert summary["failed"] == 1
    assert summary["code_changed"] is True


# ═══════════════════════════════════════════════════════════════════
# Testes de utilidades
# ═══════════════════════════════════════════════════════════════════

def test_compute_similarity_identical():
    """Códigos idênticos devem ter similaridade 1.0."""
    code = "const x = 1;\nconst y = 2;"
    assert compute_similarity(code, code) == 1.0


def test_compute_similarity_different():
    """Códigos completamente diferentes devem ter similaridade baixa."""
    code1 = "const x = 1;"
    code2 = "function test() { return 'totally different'; }"
    similarity = compute_similarity(code1, code2)
    assert 0.0 <= similarity < 0.3


def test_compute_similarity_partial():
    """Códigos parcialmente similares."""
    code1 = """import axios from 'axios';
const x = 1;
const y = 2;"""
    
    code2 = """import axios from 'axios';
const x = 1;
const z = 3;"""
    
    similarity = compute_similarity(code1, code2)
    assert 0.6 < similarity < 0.9


# ═══════════════════════════════════════════════════════════════════
# Testes de contexto
# ═══════════════════════════════════════════════════════════════════

def test_apply_with_context_before_and_after():
    """REPLACE com contexto before e after."""
    code = """// Before
const oldFunc = () => {
    return 1;
};
// After"""
    
    diff = CodeDiff(
        operation=DiffOperation.REPLACE,
        old_code="""const oldFunc = () => {
    return 1;
};""",
        new_code="""const newFunc = () => {
    return 2;
};""",
        context_before="// Before",
        context_after="// After",
        reason="update function"
    )
    
    applicator = DiffApplicator(code)
    result = applicator.apply_all([diff])
    
    assert "newFunc" in result
    assert "return 2;" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
