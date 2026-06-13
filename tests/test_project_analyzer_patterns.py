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


def test_project_analyzer_extracts_helper_utilities_from_factory_files(tmp_path: Path):
    helper_dir = tmp_path / "tests" / "helpers"
    helper_dir.mkdir(parents=True)

    payload_factory = helper_dir / "PayloadFactory.ts"
    payload_factory.write_text(
        """
export class PayloadFactory {
  static async getPayload(entity: string, id: string): Promise<object> {
    return { entity, id };
  }
}
""".strip(),
        encoding="utf-8",
    )

    arranger = helper_dir / "EnvironmentArranger.ts"
    arranger.write_text(
        """
export class EnvironmentArranger {
  async arrangeBooks(ids: string[]): Promise<void> {
    return;
  }
}
""".strip(),
        encoding="utf-8",
    )

    analyzer = ProjectAnalyzer()
    helpers = analyzer._find_helpers(tmp_path, "nodejs")
    utilities = analyzer._extract_available_utilities(tmp_path, "nodejs")

    assert any("PayloadFactory.ts" in helper for helper in helpers)
    assert any(key.startswith("PayloadFactory") for key in utilities)
    assert any("getPayload" in signature for signature in utilities.values())
