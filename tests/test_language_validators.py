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
