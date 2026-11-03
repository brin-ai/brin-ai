from src.core.prompt_safety import redact_sensitive_text


def test_redact_sensitive_text_masks_bearer_jwt_and_secret_assignment():
    bearer = "eyJhbGciOiJIUzI1NiJ9.abcdefghijklmno.pqrstuvwxyz123456"
    standalone = "eyJ0eXAiOiJKV1QifQ.abcdefghijkl.mnopqrstuvwxyz"
    text = (
        f"Authorization: Bearer {bearer}\n"
        f"decoded={standalone}\n"
        "api_key = 'super-secret-value'\n"
        '"access_token": "another-secret-value"\n'
        "PASSWORD=plain-secret-value\n"
    )

    redacted = redact_sensitive_text(text)

    assert bearer not in redacted
    assert standalone not in redacted
    assert "super-secret-value" not in redacted
    assert "another-secret-value" not in redacted
    assert "plain-secret-value" not in redacted
    assert redacted.count("[REDACTED]") == 5
