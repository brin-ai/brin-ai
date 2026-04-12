from types import SimpleNamespace

from src.core.gemini_wrapper import ChatGemini


def _wrapper() -> ChatGemini:
    return ChatGemini(model="gemini-2.5-flash", google_api_key="test-key")


def test_extract_text_from_response_uses_text_when_present():
    wrapper = _wrapper()
    response = SimpleNamespace(text="hello")
    assert wrapper._extract_text_from_response(response) == "hello"


def test_extract_text_from_response_falls_back_to_candidates_parts():
    wrapper = _wrapper()
    response = SimpleNamespace(
        text=None,
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(parts=[SimpleNamespace(text="fallback-text")])
            )
        ],
    )
    assert wrapper._extract_text_from_response(response) == "fallback-text"


def test_extract_text_from_response_returns_empty_when_unavailable():
    wrapper = _wrapper()
    response = SimpleNamespace(text=None, candidates=[])
    assert wrapper._extract_text_from_response(response) == ""

