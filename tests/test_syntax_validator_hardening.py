from src.core.syntax_validator import (
    SyntaxValidator,
    ValidationSeverity,
    mask_strings_and_comments,
    validate_and_fix,
)


def _error_messages(issues):
    return [i.message for i in issues if i.severity == ValidationSeverity.ERROR]


def test_unclosed_string_validator_ignores_url_with_double_slash():
    code = "const baseUrl = process.env.BASE_URL || 'http://localhost:3000';"
    issues = SyntaxValidator().validate(code, "typescript")
    assert "String with ' was not closed" not in _error_messages(issues)


def test_unclosed_string_validator_detects_real_unclosed_quote():
    code = "const baseUrl = process.env.BASE_URL || 'http://localhost:3000;"
    issues = SyntaxValidator().validate(code, "typescript")
    assert "String with ' was not closed" in _error_messages(issues)


def test_unclosed_string_validator_ignores_quote_in_comment():
    code = "const ok = 'x'; // comentário com ' solta"
    issues = SyntaxValidator().validate(code, "typescript")
    assert "String with ' was not closed" not in _error_messages(issues)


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
    assert "Line appears truncated/incomplete" not in _error_messages(issues)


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
    assert "Line appears truncated/incomplete" not in _error_messages(issues)


def test_ruby_step_signature_validator_accepts_balanced_regex_step():
    code = """
# frozen_string_literal: true
Given(/^spec "([^"]+)" contains:$/) do |name, content|
  write_file("spec/#{name}_spec.rb", content)
end
""".strip()
    issues = SyntaxValidator().validate(code, "ruby")
    assert "Invalid Ruby step regex" not in _error_messages(issues)
    assert "Ruby step signature has an incomplete regex" not in _error_messages(issues)


def test_ruby_step_signature_validator_detects_malformed_regex_step():
    code = """
# frozen_string_literal: true
Given(/^spec "([^"]+" contains:$/) do |name, content|
  write_file("spec/#{name}_spec.rb", content)
end)
""".strip()
    issues = SyntaxValidator().validate(code, "ruby")
    errors = _error_messages(issues)

    assert any(
        message.startswith("Invalid Ruby step regex")
        or message == "Ruby `end` followed immediately by an extra closing delimiter"
        for message in errors
    )


def test_ruby_step_signature_validator_ignores_do_inside_double_word_and_inline_unless():
    code = """
# frozen_string_literal: true
When('I double click on the item') do
  raise 'First item not set' unless @first_item
  @first_item.double_click
end
""".strip()
    issues = SyntaxValidator().validate(code, "ruby")
    messages = [issue.message for issue in issues]

    assert "Ruby step signature with ' was not closed" not in messages
    assert not any(message.startswith("Missing ") and "'end' in the code" in message for message in messages)


def test_typescript_step_regex_validator_reports_regex_error_instead_of_bracket_mismatch():
    code = """
Given(/^an existing "book" with id "([^"]+"$/, async function (id: string) {
  return id;
});
""".strip()
    issues = SyntaxValidator().validate(code, "typescript")
    errors = _error_messages(issues)

    assert any(message.startswith("Invalid JS/TS step regex") for message in errors)
    assert not any("opened on line" in message for message in errors)


def test_typescript_step_regex_validator_accepts_quotes_and_char_classes_in_valid_step_regex():
    code = """
Given(/^an authenticated GET request to "([^"]+)"$/, async function (path: string) {
  return path;
});
""".strip()
    issues = SyntaxValidator().validate(code, "typescript")
    errors = _error_messages(issues)

    assert "JS/TS step signature has an incomplete regex" not in errors
    assert not any(message.startswith("Invalid JS/TS step regex") for message in errors)


def test_typescript_validator_masks_comments_before_strings():
    code = """
Given('an authenticated GET request to {string}', async function (path: string) {
  // if server ignores auth for GET, it's okay.
  this.response = await request.get(path);
});

Then('the response status code should be {int}', async function (status: number) {
  expect(this.response.status).to.equal(status);
});
""".strip()
    issues = SyntaxValidator().validate(code, "typescript")
    errors = _error_messages(issues)

    assert not any("opened on line" in message for message in errors)
    assert not any("was not closed" in message for message in errors)


def test_typescript_fixer_closes_truncated_cucumber_step_at_eof():
    code = """
Then('the response body will be an array containing', async function (docString: string) {
  const expected = JSON.parse(docString);
  function matches(expectedPart: any, actualPart: any): boolean {
    return expectedPart === actualPart;
  }
  const found = this.response.body.some((item: any) => matches(expected, item));
  expect(found, `Expected to find ${JSON.stringify(expected)}`).to.equal(true);
;
""".strip()
    fixed, changed, corrections, remaining = validate_and_fix(code, "typescript")

    assert changed is True
    assert "Closed truncated JS/TS step definition at the end with `});`" in corrections
    assert fixed.rstrip().endswith("});")
    assert not [i for i in remaining if i.severity == ValidationSeverity.ERROR]


def test_mask_strings_and_comments_masks_ruby_heredoc_body_preserving_layout():
    code = "\n".join(
        [
            "run(<<~JS, target.native)",
            "  const evt = new MouseEvent('dblclick', { bubbles: true });",
            "  let done = arguments[0].dispatchEvent(evt);",
            "JS",
        ]
    )
    masked = mask_strings_and_comments(code, "ruby")

    # Corpo JS do heredoc foi mascarado...
    assert "const" not in masked
    assert "let done" not in masked
    # ...mas a abertura e o terminador (código real) permanecem.
    assert "<<~JS" in masked
    # Offsets/linhas preservados para os números de linha continuarem corretos.
    assert masked.count("\n") == code.count("\n")
    assert len(masked) == len(code)


def test_balanced_brackets_ignores_js_braces_inside_ruby_heredoc():
    code = "\n".join(
        [
            "When('I run a script') do",
            "  page.execute_script(<<~JS)",
            "    if (ready) { start(); } else { stop(); }",
            "  JS",
            "end",
        ]
    )
    issues = SyntaxValidator().validate(code, "ruby")
    assert not _error_messages(issues)
