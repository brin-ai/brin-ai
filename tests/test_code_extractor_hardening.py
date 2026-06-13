from src.utils.code_extractor import (
    contains_generation_artifacts,
    extract_code,
    sanitize_code_artifacts,
)


def test_extract_code_handles_missing_end_marker():
    raw = "<BEGIN_CODE>\nimport { Given } from '@cucumber/cucumber';\nGiven('x', function () {});"
    extracted = extract_code(raw)
    assert "<BEGIN_CODE>" not in extracted
    assert "Given('x'" in extracted


def test_sanitize_code_artifacts_removes_markers_and_fences():
    raw = "```typescript\n<BEGIN_CODE>\nconst x = 1;\n<END_CODE>\n```"
    cleaned = sanitize_code_artifacts(raw)
    assert cleaned == "const x = 1;"
    assert not contains_generation_artifacts(cleaned)


def test_sanitize_code_artifacts_removes_xml_style_end_marker():
    raw = "class Example {}\n</END_CODE>"
    cleaned = sanitize_code_artifacts(raw)
    assert cleaned == "class Example {}"
    assert not contains_generation_artifacts(cleaned)
