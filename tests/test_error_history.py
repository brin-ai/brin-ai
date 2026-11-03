from src.core.error_analysis import AttemptRecord, ErrorAnalysis, ErrorHistory


def test_error_history_summary_includes_recent_strategies_and_outcomes():
    history = ErrorHistory()
    history.add(
        AttemptRecord(
            attempt=1,
            phase="generation",
            code="// pending",
            error_log="return 'pending'",
            analysis=ErrorAnalysis("return 'pending'"),
            correction_strategy="generation",
            failure_reason="pending_step",
            primary_blocker="pending_step",
        )
    )
    history.add(
        AttemptRecord(
            attempt=2,
            phase="correction",
            code="// collapsed",
            error_log="Undefined. Implement with the following snippet",
            analysis=ErrorAnalysis("Undefined. Implement with the following snippet"),
            correction_strategy="json_diff",
            failure_reason="step_coverage_mismatch",
            primary_blocker="step_coverage",
        )
    )

    summary = history.format_deduplicated_summary(max_chars=2000)

    assert "via `generation` -> pending_step" in summary
    assert "via `json_diff` -> step_coverage_mismatch" in summary


def test_error_analysis_extracts_undefined_step_snippets_for_prompts():
    error_log = """
Failures:

1) Scenario: books
   ? Given a book exists
       Undefined. Implement with the following snippet:

         Given('a book exists', function () {
           return 'pending';
         });
"""
    analysis = ErrorAnalysis(error_log)

    assert analysis.undefined_step_snippets
    assert "Given('a book exists'" in analysis.undefined_step_snippets[0]
    formatted = analysis.format_for_prompt()
    assert "Use the suggested signatures below as an initial hint" in formatted


def test_error_analysis_classifies_rubocop_and_ruby_name_error():
    rubocop_log = (
        "features/step_definitions/item.rb:2:1: C: "
        "Layout/EmptyLineAfterMagicComment: Add an empty line after magic comments.\n"
    )
    name_error_log = (
        "undefined local variable or method `flatware_process' "
        "for #<Object:0x0000> (NameError)\n"
    )

    rubocop = ErrorAnalysis(rubocop_log)
    name_error = ErrorAnalysis(name_error_log)

    assert rubocop.primary_category == "rubocop_lint"
    assert "Layout/EmptyLineAfterMagicComment" in rubocop.format_for_prompt()
    assert name_error.primary_category == "ruby_name_error"
    assert "flatware_process" in name_error.format_for_prompt()


def test_error_analysis_classifies_selenium_stale_element():
    analysis = ErrorAnalysis(
        "stale element reference: element is not attached to the page document\n"
        "(Selenium::WebDriver::Error::StaleElementReferenceError)"
    )

    assert analysis.primary_category == "selenium_stale_element"
    assert "do not reuse elements" in analysis.format_for_prompt()


def test_error_analysis_classifies_browser_storage_before_visit():
    analysis = ErrorAnalysis(
        "Failed to read the 'localStorage' property from 'Window': "
        "Storage is disabled inside 'data:' URLs.\n"
        "(Selenium::WebDriver::Error::WebDriverError)"
    )

    assert analysis.primary_category == "selenium_storage_unavailable"
    assert "after visiting the app URL" in analysis.format_for_prompt()


def test_error_analysis_classifies_selenium_invalid_argument_navigation():
    analysis = ErrorAnalysis(
        'Given I am on "TodoMVC" page # features/step_definitions/steps.rb:3\n'
        "  invalid argument\n"
        "    (Session info: headless chrome=96.0.4664.93) "
        "(Selenium::WebDriver::Error::InvalidArgumentError)\n"
        './features/step_definitions/steps.rb:4:in `"I am on {string} page"\''
    )

    assert analysis.primary_category == "selenium_invalid_argument"
    formatted = analysis.format_for_prompt()
    assert "Selenium invalid argument" in formatted
    assert "first failed navigation" in formatted


def test_error_analysis_classifies_capybara_ambiguous_selector():
    analysis = ErrorAnalysis(
        'Ambiguous match, found 2 elements matching visible field "user_password" '
        'that is not disabled within #<Capybara::Node::Element tag="body"> '
        "(Capybara::Ambiguous)"
    )

    assert analysis.primary_category == "capybara_ambiguous"
    formatted = analysis.format_for_prompt()
    assert "Capybara selector ambiguity" in formatted
    assert "instead of `body`" in formatted


def test_error_analysis_classifies_step_definition_ambiguity():
    analysis = ErrorAnalysis(
        "correção gerou step definitions ambíguas (1 step(s) com múltiplos matches): "
        "'Then I should be on the password reset page' matches "
        "['I should be on the password reset page', 'I should be on the (.+)']"
    )

    assert analysis.primary_category == "step_definition_ambiguous"
    formatted = analysis.format_for_prompt()
    assert "Cucumber step-definition ambiguity" in formatted
    assert "(?!password reset page)" in formatted


def test_error_analysis_classifies_cucumber_ambiguous_step_log():
    analysis = ErrorAnalysis(
        'Ambiguous match of "I fill in \\"email\\" with \\"user@example.com\\" within the main body":\n'
        "features/step_definitions/example_steps.rb:65:in `/^I fill in \"([^\"]*)\" with \"([^\"]*)\" within the main body$/'\n"
        "features/step_definitions/example_steps.rb:118:in `/^I fill in \"([^\"]*)\" with \"([^\"]*)\" within the main body$/'\n"
        "(Cucumber::Ambiguous)"
    )

    assert analysis.primary_category == "step_definition_ambiguous"


def test_error_analysis_classifies_ruby_uninitialized_constant_over_postgres_noise():
    analysis = ErrorAnalysis(
        'db_1 | ERROR:  database "ls_test" already exists\n'
        "uninitialized constant Db (NameError)\n"
        "./features/step_definitions/retrieving_passwords_6b01a155_snapshot_steps.rb:12"
    )

    assert analysis.primary_category == "ruby_uninitialized_constant"
    assert "generic_error" not in analysis.categories
    formatted = analysis.format_for_prompt()
    assert "`Db` is not loaded" in formatted
    assert "ActiveRecord models" in formatted
    assert "ls_test" not in formatted


def test_error_analysis_classifies_capybara_element_not_found_over_postgres_noise():
    analysis = ErrorAnalysis(
        'db_1 | ERROR:  database "ls_test" already exists\n'
        'Unable to find css "#main-content"\n'
        "(Capybara::ElementNotFound)"
    )

    assert analysis.primary_category == "capybara_element_not_found"
    assert "generic_error" not in analysis.categories
    formatted = analysis.format_for_prompt()
    assert "#main-content" in formatted
    assert "do not invent" in formatted
    assert "ls_test" not in formatted


def test_error_analysis_classifies_truncated_code_from_parser_eof():
    analysis = ErrorAnalysis(
        "Parser ruby reprovou o código: -:89: syntax error, "
        "unexpected end-of-input, expecting end"
    )

    assert analysis.primary_category == "truncated_code"
    formatted = analysis.format_for_prompt()
    assert "Truncated/incomplete code" in formatted
    assert "Regenerate a complete file" in formatted


def test_error_analysis_does_not_classify_generic_lint_as_rubocop_without_ruby_context():
    analysis = ErrorAnalysis(
        "java.lang.AssertionError: expected true\n"
        "Lint/UselessAssignment: lint saw candidate\n"
    )

    assert analysis.primary_category != "rubocop_lint"


def test_error_analysis_classifies_cucumber_data_table_errors():
    qavajs = ErrorAnalysis("TypeError: Cannot read properties of undefined (reading 'table')\nData table should be available in memory")
    assertion = ErrorAnalysis("AssertionError [ERR_ASSERTION]: Should have one row in data table")

    assert qavajs.primary_category == "cucumber_data_table"
    assert assertion.primary_category == "cucumber_data_table"
    assert "dataTable.raw()" in qavajs.format_for_prompt()


def test_error_analysis_does_not_classify_java_assertion_with_datatable_word_as_data_table():
    analysis = ErrorAnalysis(
        "java.lang.AssertionError: Personal detail page was not displayed, current URL: "
        "https://opensource-demo.orangehrmlive.com/web/index.php/dashboard/index\n"
        "at org.junit.Assert.fail(Assert.java:89)\n"
        "Expected step signature may mention io.cucumber.datatable.DataTable"
    )

    assert analysis.primary_category == "assertion_error"
    assert "cucumber_data_table" not in analysis.categories


def test_error_analysis_classifies_java_api_failures():
    reserved = ErrorAnalysis(
        "wait() in BiddingFeature cannot override wait() in java.lang.Object\n"
        "overridden method is final"
    )
    missing_symbol = ErrorAnalysis(
        "cannot find symbol\n"
        "  symbol:   method getComment()\n"
        "  location: variable c of type Comment"
    )

    assert reserved.primary_category == "java_reserved_method"
    assert missing_symbol.primary_category == "java_missing_symbol"
