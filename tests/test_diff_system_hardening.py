from src.core.diff_system import CodeDiff, DiffApplicator, DiffOperation, DiffValidator


def test_diff_validator_tolerates_escaped_quotes_in_old_code():
    code = 'Given(/^spec "([^"]+)" contains:$/) do |name, content|'
    diff = CodeDiff(
        operation=DiffOperation.REPLACE,
        old_code=r'Given(/^spec "([^\"]+)" contains:$/) do |name, content|',
        new_code='Given(/^spec "([^"]+)" contains:$/) do |spec_number, content|',
    )

    valid, error = DiffValidator(code, "ruby").validate_diff(diff)

    assert valid is True
    assert error is None


def test_diff_applicator_fuzzy_replace_tolerates_escaped_quotes():
    original_code = """
# frozen_string_literal: true
Given(/^spec "([^"]+)" contains:$/) do |name, content|
  write_file("spec/#{name}_spec.rb", content)
end
""".strip()
    diff = CodeDiff(
        operation=DiffOperation.REPLACE,
        old_code=r'Given(/^spec "([^\"]+)" contains:$/) do |name, content|',
        new_code='Given(/^spec "([^"]+)" contains:$/) do |spec_number, content|',
    )

    updated = DiffApplicator(original_code, strict=False, language="ruby").apply_all([diff])

    assert "|spec_number, content|" in updated


def test_diff_append_allows_newline_only_correction():
    original_code = "# frozen_string_literal: true\nGiven 'I am signed in' do\nend"
    diff = CodeDiff(
        operation=DiffOperation.APPEND,
        new_code="\n",
        reason="ensure final newline",
    )

    valid, error = DiffValidator(original_code, "ruby").validate_diff(diff)
    updated = DiffApplicator(original_code, strict=True, language="ruby").apply_all([diff])

    assert valid is True
    assert error is None
    assert updated.endswith("\n")
    assert DiffApplicator(updated, strict=True, language="ruby").apply_all([diff]) == updated
