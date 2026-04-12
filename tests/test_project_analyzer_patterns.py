from pathlib import Path

from src.core.project_analyzer import ProjectAnalyzer


def test_project_analyzer_extracts_node_patterns_from_ts_and_js_files(tmp_path: Path):
    step_dir = tmp_path / "features" / "step_definitions"
    step_dir.mkdir(parents=True)

    ts_file = step_dir / "api.steps.ts"
    ts_file.write_text(
        """
import request from 'supertest';
import { expect } from 'chai';

When('I call the endpoint', async function () {
  const response = await request(this.app).get('/health');
  expect(response.status).to.equal(200);
});
""".strip(),
        encoding="utf-8",
    )

    js_file = step_dir / "extra.steps.js"
    js_file.write_text(
        """
const axios = require('axios');
Then('I see the response', async function () {
  const response = await axios.get('/health');
  expect(response.status).to.equal(200);
});
""".strip(),
        encoding="utf-8",
    )

    analyzer = ProjectAnalyzer()
    patterns = analyzer._extract_patterns(
        step_dirs=[step_dir],
        language="nodejs",
        target_file=tmp_path / "non_target.steps.ts",
    )

    assert analyzer is not None
    assert patterns.uses_async is True
    assert any("supertest" in pattern.lower() for pattern in patterns.http_patterns)
    assert any("axios" in pattern.lower() for pattern in patterns.http_patterns)
    assert any("chai" in pattern.lower() for pattern in patterns.assertion_patterns)
