from src.core.syntax_validator import SyntaxValidator, ValidationSeverity


def _error_messages(issues):
    return [i.message for i in issues if i.severity == ValidationSeverity.ERROR]


def test_unclosed_string_validator_ignores_url_with_double_slash():
    code = "const baseUrl = process.env.BASE_URL || 'http://localhost:3000';"
    issues = SyntaxValidator().validate(code, "typescript")
    assert "String com ' não fechada" not in _error_messages(issues)


def test_unclosed_string_validator_detects_real_unclosed_quote():
    code = "const baseUrl = process.env.BASE_URL || 'http://localhost:3000;"
    issues = SyntaxValidator().validate(code, "typescript")
    assert "String com ' não fechada" in _error_messages(issues)


def test_unclosed_string_validator_ignores_quote_in_comment():
    code = "const ok = 'x'; // comentário com ' solta"
    issues = SyntaxValidator().validate(code, "typescript")
    assert "String com ' não fechada" not in _error_messages(issues)


def test_truncated_line_validator_ignores_comment_that_ends_with_comma():
    code = "\n".join(
        [
            "Then('the response body should be empty', function() {",
            "  expect(response.body).to.deep.equal({});",
            "  // Alternatively, if the API truly returns no body,",
            "});",
        ]
    )
    issues = SyntaxValidator().validate(code, "typescript")
    assert "Linha parece truncada/incompleta" not in _error_messages(issues)


def test_truncated_line_validator_accepts_multiline_typescript_assignment_and_trailing_commas():
    code = """
const defaultPayload =
  {
    title: 'Clean Code',
    metadata: {
      source: 'bdd',
    },
  };
""".strip()
    issues = SyntaxValidator().validate(code, "typescript")
    assert "Linha parece truncada/incompleta" not in _error_messages(issues)
