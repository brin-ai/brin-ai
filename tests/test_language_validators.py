from src.core.language_validators import validate_code


def test_java_validator_ignores_placeholder_attribute_inside_xpath_string():
    code = """
import io.cucumber.java.en.Given;
import org.openqa.selenium.By;
import org.openqa.selenium.WebDriver;
import org.openqa.selenium.WebElement;

public class BiddingFeature {
    private WebDriver webDriver;

    @Given("Freelancer adds his bid")
    public void freelancer_adds_his_bid() {
        WebElement amount = webDriver.findElement(By.xpath("//input[contains(@placeholder,'Amount')]"));
        amount.clear();
        amount.sendKeys("100");
    }
}
""".strip()

    result = validate_code(code, "java")

    assert result["valid"] is True
    assert not any("Placeholder marker" in issue.message for issue in result["issues"])


def test_java_validator_still_flags_real_placeholder_comment():
    code = """
import io.cucumber.java.en.Given;

public class BiddingFeature {
    @Given("Freelancer adds his bid")
    public void freelancer_adds_his_bid() {
        // placeholder: add real selenium interaction here
    }
}
""".strip()

    result = validate_code(code, "java")

    assert any("Placeholder marker" in issue.message for issue in result["issues"])


def test_node_validator_allows_descriptive_placeholder_word_in_comment():
    code = """
import { Given } from '@cucumber/cucumber';

Given('an authenticated request', async function () {
  // Use a placeholder bearer token only when the API accepts test auth.
  this.headers = { Authorization: 'Bearer test-token' };
});
""".strip()

    result = validate_code(code, "typescript")

    assert result["valid"] is True
    assert not any("Placeholder marker" in issue.message for issue in result["issues"])


def test_java_validator_blocks_helpers_named_like_final_object_methods():
    code = """
import io.cucumber.java.en.Given;

public class BiddingFeature {
    @Given("bidding is enabled")
    public void biddingIsEnabled() {
        wait();
    }

    private Object wait() {
        return null;
    }
}
""".strip()

    result = validate_code(code, "java")

    assert result["valid"] is False
    assert any("wait()" in issue.message for issue in result["issues"])


def test_ruby_validator_allows_js_const_let_inside_heredoc():
    # JavaScript num heredoc passado a execute_script (idiomático com Capybara/Selenium)
    # NÃO é contaminação de linguagem — não pode bloquear.
    code = """
# frozen_string_literal: true
When('I double click on the item') do
  page.execute_script(<<~JS, target.native)
    const evt = new MouseEvent('dblclick', { bubbles: true });
    let done = arguments[0].dispatchEvent(evt);
  JS
end
""".strip()

    result = validate_code(code, "ruby")

    assert result["valid"] is True
    assert not any("Wrong language" in issue.message for issue in result["issues"])


def test_ruby_validator_still_flags_top_level_js_const():
    # Contaminação de verdade (JS como código Ruby de topo) continua sendo erro.
    code = """
When('I do something') do
  const evt = 1
end
""".strip()

    result = validate_code(code, "ruby")

    assert result["valid"] is False
    assert any("const declaration" in issue.message for issue in result["issues"])


def test_node_validator_warns_when_step_file_creates_express_fake_app():
    code = """
import express from 'express';
import { Given } from '@cucumber/cucumber';

const app = express();

Given('I am authenticated', async function () {
  this.app = app;
});
""".strip()

    result = validate_code(code, "typescript")

    assert result["valid"] is True
    assert any("system-under-test fake" in issue.message for issue in result["issues"])


def test_node_validator_blocks_assignment_to_this():
    code = """
import { BeforeAll, Given } from '@cucumber/cucumber';

BeforeAll(async function () {
  (this as any) = {};
});

Given('I am authenticated', async function () {
  this.headers = {};
});
""".strip()

    result = validate_code(code, "typescript")

    assert result["valid"] is False
    assert any("Invalid assignment to TypeScript `this` assertion" in issue.message for issue in result["issues"])


def test_node_validator_warns_when_api_steps_use_local_fallback_state():
    code = """
import { Given, Then } from '@cucumber/cucumber';

Given('an authenticated GET request to {string}', async function (path: string) {
  this.__localInsertedScenes = [{ id: 'scene-1' }];
  this.response = { status: 200, body: this.__localInsertedScenes };
  this.authToken = 'test-token';
});

Then('the response status code should be {int}', async function (status: number) {
  if (this.response.status !== status) throw new Error('wrong status');
});
""".strip()

    result = validate_code(code, "typescript")

    assert result["valid"] is True
    messages = [issue.message for issue in result["issues"]]
    assert any("local memory instead of the real app state" in msg for msg in messages)
    assert any("fabricates an HTTP response object" in msg for msg in messages)
