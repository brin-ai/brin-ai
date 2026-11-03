from src.core.patch_reranker import PatchCandidate, rank_patch_candidates, summarize_patch_attempts


BASE_CODE = """
const { Given, When, Then } = require('@cucumber/cucumber');

Given('I have a basket', function () {
  this.items = [];
});

When('I add an apple', function () {
  throw new Error('not implemented');
});

Then('the basket should contain 1 item', function () {
  if (this.items.length !== 1) { throw new Error('wrong size'); }
});
""".strip()


SEARCH_REPLACE_CANDIDATE = """
const { Given, When, Then } = require('@cucumber/cucumber');

Given('I have a basket', function () {
  this.items = [];
});

When('I add an apple', function () {
  this.items.push('apple');
});

Then('the basket should contain 1 item', function () {
  if (this.items.length !== 1) { throw new Error('wrong size'); }
});
""".strip()


FULL_REGENERATION_CANDIDATE = """
const { Given, When, Then } = require('@cucumber/cucumber');

function ensureItems(world) { if (!world.items) { world.items = []; } }

Given('I have a basket', function () { ensureItems(this); });

When('I add an apple', function () { ensureItems(this); this.items.push('apple'); });

Then('the basket should contain 1 item', function () {
  ensureItems(this);
  if (this.items.length !== 1) { throw new Error('wrong size'); }
});
""".strip()


PARTIAL_CANDIDATE = """
const { Given, When, Then } = require('@cucumber/cucumber');

Given('I have a basket', function () { this.items = []; });

When('I add an apple', function () { this.items.push('apple'); });
""".strip()


BROKEN_SYNTAX_CANDIDATE = """
const { Given, When, Then } = require('@cucumber/cucumber');

Given('I have a basket', function () { this.items = [; });

When('I add an apple', function () { this.items.push('apple'); });

Then('the basket should contain 1 item', function () {
  if (this.items.length !== 1) { throw new Error('wrong size'); }
});
""".strip()


COLLAPSED_TS_CANDIDATE = """
import { Given, Then } from '@cucumber/cucumber';
import { expect } from 'chai';
import request from 'supertest';

let response;

Given('an authenticated GET request to {string}', async function (path: string) {
  response = await request(this.app).get(path).set('Authorization', 'Bearer token');
});

Then('the response status code should be {int}', function (statusCode: number) {
  expect(response.status).to.equal(statusCode);
});
""".strip()


EXACT_TS_CANDIDATE = """
import { Given, Then } from '@cucumber/cucumber';
import { expect } from 'chai';
import request from 'supertest';

let response;

Given('an authenticated GET request to "/api/v1/Books"', async function () {
  response = await request(this.app)
    .get('/api/v1/Books')
    .set('Authorization', 'Bearer token');
});

Given('an authenticated GET request to "/api/v1/Books?include=author"', async function () {
  response = await request(this.app)
    .get('/api/v1/Books?include=author')
    .set('Authorization', 'Bearer token');
});

Then('the response status code should be 200', function () {
  expect(response.status).to.equal(200);
});
""".strip()


FORBIDDEN_IMPORT_TS_CANDIDATE = """
import { Given, When, Then } from '@cucumber/cucumber';
import request from 'supertest';
import axiosMock from 'axios-mock-adapter';

Given('I have a basket', async function () {
  this.items = [];
});

When('I add an apple', async function () {
  this.items.push('apple');
});

Then('the basket should contain 1 item', function () {
  if (this.items.length !== 1) {
    throw new Error('wrong size');
  }
});
""".strip()


EXPECTED_STEPS = [
    "Given I have a basket",
    "When I add an apple",
    "Then the basket should contain 1 item",
]


def test_patch_reranker_prefers_small_valid_patch_near_error_hint():
    ranked = rank_patch_candidates(
        base_code=BASE_CODE,
        candidates=[
            PatchCandidate(strategy="full_regeneration", code=FULL_REGENERATION_CANDIDATE),
            PatchCandidate(strategy="search_replace", code=SEARCH_REPLACE_CANDIDATE),
        ],
        language="nodejs",
        expected_steps=EXPECTED_STEPS,
        file_extension=".js",
        error_log="line 8",
    )

    assert ranked[0].strategy == "search_replace"
    assert ranked[0].gate_result["should_skip_docker"] is False
    assert ranked[0].similarity > ranked[1].similarity


def test_patch_reranker_prioritizes_full_step_coverage():
    ranked = rank_patch_candidates(
        base_code=BASE_CODE,
        candidates=[
            PatchCandidate(strategy="search_replace", code=PARTIAL_CANDIDATE),
            PatchCandidate(strategy="full_regeneration", code=FULL_REGENERATION_CANDIDATE),
        ],
        language="nodejs",
        expected_steps=EXPECTED_STEPS,
        file_extension=".js",
        error_log="line 8",
    )

    assert ranked[0].strategy == "full_regeneration"
    assert ranked[1].gate_result["primary_blocker"] == "step_coverage"
    assert ranked[1].gate_result["step_coverage"]["covered_steps"] == 2


def test_patch_reranker_penalizes_syntax_breakers():
    ranked = rank_patch_candidates(
        base_code=BASE_CODE,
        candidates=[
            PatchCandidate(strategy="search_replace", code=BROKEN_SYNTAX_CANDIDATE),
            PatchCandidate(strategy="json_diff", code=SEARCH_REPLACE_CANDIDATE),
        ],
        language="nodejs",
        expected_steps=EXPECTED_STEPS,
        file_extension=".js",
        error_log="line 3",
    )

    assert ranked[0].strategy == "json_diff"
    assert ranked[1].gate_result["primary_blocker"] == "syntax"
    assert ranked[1].gate_result["syntax"]["errors"] >= 1
    assert ranked[1].total_score < ranked[0].total_score


def test_patch_reranker_penalizes_collapsed_step_definition_counts():
    expected_steps = [
        'Given an authenticated GET request to "/api/v1/Books"',
        'Given an authenticated GET request to "/api/v1/Books?include=author"',
        "Then the response status code should be 200",
    ]
    ranked = rank_patch_candidates(
        base_code=COLLAPSED_TS_CANDIDATE,
        candidates=[
            PatchCandidate(strategy="search_replace", code=COLLAPSED_TS_CANDIDATE),
            PatchCandidate(strategy="full_regeneration", code=EXACT_TS_CANDIDATE),
        ],
        language="nodejs",
        expected_steps=expected_steps,
        file_extension=".ts",
        error_log="steps.ts:6:3",
    )

    assert ranked[0].strategy == "full_regeneration"
    assert ranked[1].gate_result["primary_blocker"] is None
    assert ranked[1].gate_result["should_skip_docker"] is False
    assert ranked[1].gate_result["step_coverage"]["covered_steps"] == 3
    assert ranked[1].gate_result["step_coverage"]["detected_step_definitions"] == 2
    assert ranked[1].score_breakdown["collapsed_step_defs_penalty"] < 0


def test_patch_reranker_penalizes_candidates_that_reintroduce_forbidden_modules():
    safe_candidate = """
import { Given, When, Then } from '@cucumber/cucumber';

Given('I have a basket', async function () {
  this.items = [];
});

When('I add an apple', async function () {
  this.items.push('apple');
});

Then('the basket should contain 1 item', function () {
  if (this.items.length !== 1) {
    throw new Error('wrong size');
  }
});
""".strip()
    base_candidate = safe_candidate.replace(
        "  this.items.push('apple');",
        "  throw new Error('pending');",
    )

    ranked = rank_patch_candidates(
        base_code=base_candidate,
        candidates=[
            PatchCandidate(
                strategy="full_regeneration",
                code=FORBIDDEN_IMPORT_TS_CANDIDATE,
                metadata={"forbidden_modules": ["axios-mock-adapter"]},
            ),
            PatchCandidate(strategy="json_diff", code=safe_candidate),
        ],
        language="nodejs",
        expected_steps=EXPECTED_STEPS,
        file_extension=".ts",
        error_log="line 8",
    )

    assert ranked[0].strategy == "json_diff"
    assert ranked[1].score_breakdown["forbidden_modules"] < 0
    assert ranked[1].metadata["forbidden_module_hits"] == ["axios-mock-adapter"]


def test_patch_reranker_penalizes_fake_system_under_test_candidate():
    fake_candidate = """
import express from 'express';
import { Given, When, Then } from '@cucumber/cucumber';

const app = express();

Given('I have a basket', async function () {
  this.items = [];
});

When('I add an apple', async function () {
  this.items.push('apple');
});

Then('the basket should contain 1 item', function () {
  if (this.items.length !== 1) {
    throw new Error('wrong size');
  }
});
""".strip()
    safe_candidate = fake_candidate.replace(
        "import express from 'express';\n",
        "",
    ).replace(
        "\nconst app = express();\n",
        "",
    )

    ranked = rank_patch_candidates(
        base_code=safe_candidate.replace("this.items.push('apple');", "throw new Error('pending');"),
        candidates=[
            PatchCandidate(strategy="full_regeneration", code=fake_candidate),
            PatchCandidate(strategy="json_diff", code=safe_candidate),
        ],
        language="nodejs",
        expected_steps=EXPECTED_STEPS,
        file_extension=".ts",
        error_log="line 8",
    )

    assert ranked[0].strategy == "json_diff"
    assert ranked[1].score_breakdown["fake_system_under_test"] < 0
    assert ranked[1].metadata["quality_warning"] == "possible_system_under_test_fake"


def test_patch_reranker_penalizes_local_api_response_fake_candidate():
    fake_candidate = """
import { Given, Then } from '@cucumber/cucumber';

Given('an authenticated GET request to {string}', async function () {
  this.__localInsertedScenes = [{ id: 'scene-1' }];
  this.response = { status: 200, body: this.__localInsertedScenes };
  this.authToken = 'test-token';
});

Then('the response status code should be {int}', function (status: number) {
  if (this.response.status !== status) throw new Error('wrong status');
});
""".strip()
    safe_candidate = """
import { Given, Then } from '@cucumber/cucumber';
import request from 'supertest';
import { ApiApp } from '../../src/apps/apiApp/ApiApp';

const app = new ApiApp();

Given('an authenticated GET request to {string}', async function (path: string) {
  this.response = await request(app.httpServer).get(path);
});

Then('the response status code should be {int}', function (status: number) {
  if (this.response.status !== status) throw new Error('wrong status');
});
""".strip()

    ranked = rank_patch_candidates(
        base_code=safe_candidate.replace("await request(app.httpServer).get(path);", "{};"),
        candidates=[
            PatchCandidate(strategy="full_regeneration", code=fake_candidate),
            PatchCandidate(strategy="json_diff", code=safe_candidate),
        ],
        language="nodejs",
        expected_steps=[
            "Given an authenticated GET request to \"/api/v1/Scenes\"",
            "Then the response status code should be 200",
        ],
        file_extension=".ts",
        error_log="line 8",
    )

    assert ranked[0].strategy == "json_diff"
    assert ranked[1].score_breakdown["fake_system_under_test"] < 0
    assert ranked[1].metadata["quality_warning"] == "possible_system_under_test_fake"


def test_summarize_patch_attempts_reports_localization_and_selection_metrics():
    summary = summarize_patch_attempts(
        [
            {
                "patch_ranking": [
                    {
                        "strategy": "search_replace",
                        "total_score": 82.0,
                        "similarity": 0.92,
                        "changed_lines": 3,
                        "line_hint": 12,
                        "changed_line_ranges": [{"start": 11, "end": 12}],
                        "gate_result": {
                            "should_skip_docker": False,
                            "step_coverage": {"covered_steps": 3, "expected_steps": 3},
                        },
                    },
                    {
                        "strategy": "full_regeneration",
                        "total_score": 70.0,
                        "similarity": 0.61,
                        "changed_lines": 14,
                        "line_hint": 12,
                        "changed_line_ranges": [{"start": 8, "end": 20}],
                        "gate_result": {
                            "should_skip_docker": False,
                            "step_coverage": {"covered_steps": 3, "expected_steps": 3},
                        },
                    },
                ],
                "passed": True,
            },
            {
                "patch_ranking": [
                    {
                        "strategy": "full_regeneration",
                        "total_score": 48.0,
                        "similarity": 0.44,
                        "changed_lines": 18,
                        "line_hint": 40,
                        "changed_line_ranges": [{"start": 55, "end": 60}],
                        "gate_result": {
                            "should_skip_docker": True,
                            "step_coverage": {"covered_steps": 2, "expected_steps": 3},
                        },
                    }
                ],
                "passed": False,
            },
        ]
    )

    assert summary["reranked_attempts"] == 2
    assert summary["selected_strategy_counts"] == {
        "search_replace": 1,
        "full_regeneration": 1,
    }
    assert summary["avg_candidates_per_ranked_attempt"] == 1.5
    assert summary["selected_gate_pass_rate"] == 0.5
    assert summary["selected_execution_pass_rate"] == 0.5
    assert summary["selected_full_coverage_rate"] == 0.5
    assert summary["selected_exact_line_hit_rate"] == 0.5
    assert summary["selected_radius_10_line_hit_rate"] == 0.5
    assert summary["avg_top1_margin"] == 12.0
