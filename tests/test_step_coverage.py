from src.core.step_coverage import compute_step_coverage, extract_step_patterns, step_pattern_matches


def test_step_pattern_does_not_match_partial_literal_prefix():
    assert step_pattern_matches("Given I have a phonebook", "I have") is False


def test_step_coverage_does_not_count_partial_literal_prefix_as_covered():
    code = """
import { Given } from '@cucumber/cucumber';

Given('I have', function () {
});
""".strip()

    coverage = compute_step_coverage(
        ["Given I have a phonebook"],
        code,
        "typescript",
    )

    assert coverage["covered_steps"] == 0
    assert coverage["missing_steps"] == ["Given I have a phonebook"]


def test_step_coverage_still_supports_cucumber_expression_parameters():
    code = """
import { Given } from '@cucumber/cucumber';

Given('a POST request to {string}', function () {
});
""".strip()

    coverage = compute_step_coverage(
        ['Given a POST request to "/register"'],
        code,
        "typescript",
    )

    assert coverage["covered_steps"] == 1


def test_step_coverage_still_supports_regex_captures():
    code = """
When /^I follow "(.*?)"$/ do |link|
end
""".strip()

    coverage = compute_step_coverage(
        ['When I follow "Edit"'],
        code,
        "ruby",
    )

    assert coverage["covered_steps"] == 1


def test_typescript_extraction_keeps_inner_double_quotes():
    code = """
import { Given } from '@cucumber/cucumber';

Given('an existing "book" with id "9a6e0804-2bd0-4672-a79d-d97027f9071c"', function () {
});
""".strip()

    coverage = compute_step_coverage(
        ['Given an existing "book" with id "9a6e0804-2bd0-4672-a79d-d97027f9071c"'],
        code,
        "typescript",
    )

    assert extract_step_patterns(code, "typescript") == [
        'an existing "book" with id "9a6e0804-2bd0-4672-a79d-d97027f9071c"'
    ]
    assert coverage["covered_steps"] == 1


def test_java_extraction_keeps_escaped_inner_quotes():
    code = r'''
import io.cucumber.java.en.Given;

public class Steps {
    @Given("an existing \"book\" with id \"9a6e0804\"")
    public void existingBook() {
    }
}
'''.strip()

    assert extract_step_patterns(code, "java") == ['an existing "book" with id "9a6e0804"']


def test_ruby_extraction_keeps_inner_double_quotes():
    code = """
Given 'an existing "book" with id "9a6e0804"' do
end
""".strip()

    assert extract_step_patterns(code, "ruby") == ['an existing "book" with id "9a6e0804"']


def test_step_coverage_ignores_docstring_attachment_metadata():
    code = """
import { Then } from '@cucumber/cucumber';

Then('the response body will be an array containing', function (docString: string) {
});
""".strip()

    coverage = compute_step_coverage(
        [
            "Then the response body will be an array containing [DocString]",
            "Then the response body will be an array containing [DocString]",
            "Then the response body will be an array containing [DocString]",
        ],
        code,
        "typescript",
    )

    assert coverage["covered_steps"] == 3
    assert coverage["missing_steps"] == []


def test_step_coverage_ignores_datatable_attachment_metadata():
    code = """
Given('the following users exist', function (dataTable: any) {
});
""".strip()

    coverage = compute_step_coverage(
        ["Given the following users exist [DataTable]"],
        code,
        "typescript",
    )

    assert coverage["covered_steps"] == 1
