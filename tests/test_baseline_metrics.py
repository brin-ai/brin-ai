"""Testes da coleta de métricas no formato do baseline gwt (rubric_v3 determinística,
classificação de execução, custo consolidado). Puros — não exigem Docker/LLM."""

import json

from src.eval import baseline_metrics as bm


def _success_result():
    return {
        "repository": "vinjatovix_ts-api",
        "language": "nodejs",
        "model_name": "openai/gpt-5-mini",
        "scenario_name": "register_valid",
        "success": True,
        "final_code": "import x;\nGiven('a', () => {});\nWhen('b', () => {});\nThen('c', () => {});",
        "cucumber_metrics": {
            "scenarios": {"passed": 1, "total": 1, "failed": 0},
            "steps": {"passed": 3, "total": 3, "failed": 0},
        },
        "attempts": 1,
        "rag_enabled": True,
        "rag_mode": "rag_on",
        "attempts_log": [{"passed": True, "returncode": 0, "phase": "geração",
                          "correction_strategy": "generation", "attempt": 1}],
        "effectiveness": {
            "compilation": True,
            "reproduction": {"avg_precision": 0.25, "avg_recall": 0.33, "avg_f1": 0.29},
        },
    }


_GLUE = "import x;\nGiven('a', () => {});\nWhen('b', () => {});\nThen('c', () => {});"


def _snapshot():
    # Inclui o ground truth (feature + matches + arquivos originais) para que a
    # reprodução seja recalculada de forma autoritativa (só os steps do feature).
    return {
        "id": "register_valid_8e97",
        "feature_content": "Scenario: x\n  Given a\n  When b\n  Then c",
        "docker_commands": ["docker-compose up"],
        "snapshot_step_definition_file": {"name": "s.ts", "path": "s.ts", "content": _GLUE},
        "step_definitions_files": [{"name": "s.ts", "path": "s.ts", "content": _GLUE}],
        "step_definition_matches": [
            {"step_order": 1, "step_keyword": "Given", "step_text": "a",
             "match_location": "s.ts:2", "step_definition": {"name": "s.ts", "path": "s.ts"}},
            {"step_order": 2, "step_keyword": "When", "step_text": "b",
             "match_location": "s.ts:3", "step_definition": {"name": "s.ts", "path": "s.ts"}},
            {"step_order": 3, "step_keyword": "Then", "step_text": "c",
             "match_location": "s.ts:4", "step_definition": {"name": "s.ts", "path": "s.ts"}},
        ],
    }


def test_columns_baseline_prefix_then_extras():
    baseline = [
        "repository", "snapshot", "language", "model", "prompt_type",
        "cost_usd", "input_tokens", "output_tokens",
        "code_valid", "compiled", "test_executed", "metrics_available",
        "functional_success", "command_success", "has_timeout",
        "execution_error", "execution_category",
        "steps_passed", "steps_failed", "steps_total",
        "scenarios_passed", "scenarios_failed", "scenarios_total",
        "repro_precision", "repro_recall", "repro_f1",
        "eval_composite_score", "eval_verdict",
        "score_step_coverage", "score_ecosystem_consistency", "score_syntax_signal",
        "score_command_alignment", "score_outcome_verification",
    ]
    # as colunas do baseline vêm PRIMEIRO (comparação direta), extras no fim
    assert bm.CSV_COLUMNS[:len(baseline)] == baseline
    assert bm.CSV_COLUMNS[len(baseline):] == [
        "attempts", "winning_agent", "winning_strategy", "success_attempt",
        "rag_enabled", "rag_mode",
        *bm._RAG_CSV_COLUMNS,
        *bm._LLM_COST_CSV_COLUMNS,
        "tool_calls_total", "tool_sequence_full",
        "tool_sequence_by_stage", "tool_sequence_by_attempt",
        "best_attempt_tool_calls", "best_attempt_tool_sequence",
        "best_attempt_tools_by_agent",
    ]


def test_extras_generation_win():
    row = bm.compute_row(_success_result(), _snapshot())
    assert row["attempts"] == 1
    assert row["winning_agent"] == "UnifiedStepsAgent"
    assert row["winning_strategy"] == "generation"
    assert row["success_attempt"] == 1
    assert row["rag_enabled"] is True
    assert row["rag_mode"] == "rag_on"


def test_rag_score_columns_keep_individual_scores_by_attempt():
    res = _success_result()
    res["attempts"] = 3
    res["attempts_log"] = [
        {
            "attempt": 1,
            "phase": "geração",
            "correction_strategy": "generation",
            "passed": False,
            "rag_debug": {
                "agent_name": "UnifiedStepsAgent",
                "purpose": "step_generation",
                "retrieved_scores": [0.91, 0.82],
                "used_scores": [0.91],
            },
        },
        {
            "attempt": 2,
            "phase": "correção",
            "correction_strategy": "json_diff",
            "passed": False,
            "rag_debug": {
                "agent_name": "CorrectionAgent",
                "purpose": "error_correction",
                "retrieved_scores": [0.71, 0.66],
                "used_scores": [0.71, 0.66],
            },
        },
        {
            "attempt": 3,
            "phase": "correção",
            "correction_strategy": "full_regeneration",
            "passed": True,
            "returncode": 0,
            "rag_debug": {
                "agent_name": "CorrectionAgent",
                "purpose": "error_correction",
                "retrieved_scores": [0.63],
                "used_scores": [],
            },
        },
    ]

    row = bm.compute_row(res, _snapshot())

    by_attempt = json.loads(row["rag_scores_by_attempt"])

    assert by_attempt == [
        {
            "attempt": 1,
            "phase": "geração",
            "agent_name": "UnifiedStepsAgent",
            "correction_strategy": "generation",
            "purpose": "step_generation",
            "used_scores": [0.91],
        },
        {
            "attempt": 2,
            "phase": "correção",
            "agent_name": "CorrectionAgent",
            "correction_strategy": "json_diff",
            "purpose": "error_correction",
            "used_scores": [0.71, 0.66],
        },
        {
            "attempt": 3,
            "phase": "correção",
            "agent_name": "CorrectionAgent",
            "correction_strategy": "full_regeneration",
            "purpose": "error_correction",
            "used_scores": [],
        },
    ]
    assert "retrieved_scores" not in by_attempt[0]


def test_llm_cost_columns_include_agent_breakdown():
    res = _success_result()
    res["planning_prompt_artifacts"] = [
        {
            "role": "planning",
            "agent_name": "PlanningAgent",
            "llm_usage": {
                "input_tokens": 100,
                "output_tokens": 10,
                "native_input_tokens": 120,
                "native_output_tokens": 12,
                "cost_usd": 0.001,
                "cost_available": True,
                "react_calls": 2,
            },
        }
    ]
    res["attempts_log"][0]["prompt_artifacts"] = [
        {
            "role": "generation",
            "agent_name": "UnifiedStepsAgent",
            "llm_usage": {
                "input_tokens": 200,
                "output_tokens": 20,
                "native_input_tokens": 240,
                "native_output_tokens": 24,
                "cost_usd": 0.002,
                "cost_available": True,
                "react_calls": 3,
            },
        },
        {
            "role": "self_eval",
            "agent_name": "PipelineSelfEval",
            "llm_usage": {
                "input_tokens": 50,
                "output_tokens": 5,
                "native_input_tokens": 55,
                "native_output_tokens": 6,
                "cost_usd": 0.0005,
                "cost_available": True,
                "react_calls": 1,
            },
        },
        {
            "role": "correction_json_diff",
            "agent_name": "CorrectionAgent",
            "llm_usage": {
                "input_tokens": 300,
                "output_tokens": 30,
                "native_input_tokens": 330,
                "native_output_tokens": 33,
                "cost_usd": 0.003,
                "cost_available": True,
                "react_calls": 4,
            },
        },
    ]

    row = bm.compute_row(res, _snapshot())

    assert row["cost_usd"] == 0.0065
    assert row["input_tokens"] == 745
    assert row["output_tokens"] == 75
    assert row["visible_input_tokens"] == 650
    assert row["visible_output_tokens"] == 65
    assert row["visible_total_tokens"] == 715
    assert row["llm_transactions"] == 4
    assert row["llm_model_calls"] == 10
    assert row["planning_agent_cost_usd"] == 0.001
    assert row["planning_agent_model_calls"] == 2
    assert row["generation_agent_input_tokens"] == 240
    assert row["correction_agent_output_tokens"] == 33
    assert row["self_eval_cost_usd"] == 0.0005


def test_extras_correction_win():
    res = _success_result()
    res["attempts"] = 3
    res["rag_enabled"] = False
    res["rag_mode"] = "rag_off"
    res["attempts_log"] = [
        {"passed": False, "phase": "geração", "correction_strategy": "generation", "attempt": 1},
        {"passed": False, "phase": "correção", "correction_strategy": "search_replace", "attempt": 2},
        {"passed": True, "phase": "correção", "correction_strategy": "json_diff", "attempt": 3, "returncode": 0},
    ]
    row = bm.compute_row(res, _snapshot())
    assert row["attempts"] == 3
    assert row["winning_agent"] == "CorrectionAgent"
    assert row["winning_strategy"] == "json_diff"
    assert row["success_attempt"] == 3
    assert row["rag_enabled"] is False
    assert row["rag_mode"] == "rag_off"


def test_tool_trace_columns_report_ordered_best_attempt_by_agent():
    res = _success_result()
    res["planning_agent_tools"] = {
        "role": "planning",
        "agent_name": "PlanningAgent",
        "tool_runtime": {
            "total_calls": 1,
            "successful_calls": 1,
            "failed_calls": 0,
            "unique_tools": ["inspect_project"],
            "events": [
                {
                    "tool_name": "inspect_project",
                    "status": "success",
                    "payload_bytes": 12,
                    "response_bytes": 80,
                    "execution_mode": "native_agent",
                }
            ],
        },
    }
    res["attempts_log"][0]["agent_tools"] = [
        {
            "role": "generation",
            "agent_name": "UnifiedStepsAgent",
            "tool_runtime": {
                "total_calls": 2,
                "successful_calls": 2,
                "failed_calls": 0,
                "unique_tools": ["read_file", "search_repo"],
                "events": [
                    {
                        "tool_name": "read_file",
                        "status": "success",
                        "payload_bytes": 10,
                        "response_bytes": 100,
                        "execution_mode": "native_agent",
                    },
                    {
                        "tool_name": "search_repo",
                        "status": "success",
                        "payload_bytes": 20,
                        "response_bytes": 200,
                        "execution_mode": "native_agent",
                    },
                ],
            },
        }
    ]

    row = bm.compute_row(res, _snapshot())

    assert row["tool_calls_total"] == 3
    assert row["tool_sequence_full"] == "inspect_project|read_file|search_repo"
    assert "planning_tool_sequence" not in row
    assert "planning_tools_by_agent" not in row
    assert row["best_attempt_tool_calls"] == 2
    assert row["best_attempt_tool_sequence"] == "read_file|search_repo"
    by_stage = json.loads(row["tool_sequence_by_stage"])
    assert by_stage[0]["stage"] == "planning"
    assert by_stage[0]["by_agent"][0]["agent_name"] == "PlanningAgent"
    assert by_stage[0]["tools"] == ["inspect_project"]
    assert by_stage[1]["stage"] == "attempt"
    assert by_stage[1]["tools"] == ["read_file", "search_repo"]
    by_attempt = json.loads(row["tool_sequence_by_attempt"])
    assert by_attempt == by_stage
    by_agent = json.loads(row["best_attempt_tools_by_agent"])
    assert by_agent == [
        {
            "role": "generation",
            "agent_name": "UnifiedStepsAgent",
            "tools": ["read_file", "search_repo"],
        }
    ]


def test_tool_trace_columns_do_not_report_empty_agent_tool_entries():
    res = _success_result()
    res["attempts_log"][0]["agent_tools"] = [
        {
            "role": "correction",
            "agent_name": "CorrectionAgent",
            "tool_runtime": {
                "total_calls": 0,
                "successful_calls": 0,
                "failed_calls": 0,
                "unique_tools": [],
                "events": [],
            },
        }
    ]

    row = bm.compute_row(res, _snapshot())

    assert row["best_attempt_tool_calls"] == 0
    assert row["best_attempt_tool_sequence"] == ""
    assert json.loads(row["best_attempt_tools_by_agent"]) == []
    by_stage = json.loads(row["tool_sequence_by_stage"])
    assert by_stage[0]["stage"] == "attempt"
    assert by_stage[0]["by_agent"] == []


def test_best_attempt_tool_columns_report_exact_best_attempt_only():
    res = _success_result()
    res["attempts_log"] = [
        {
            "attempt": 1,
            "phase": "geração",
            "correction_strategy": "generation",
            "passed": False,
            "agent_tools": [
                {
                    "role": "generation",
                    "agent_name": "UnifiedStepsAgent",
                    "tool_runtime": {
                        "total_calls": 2,
                        "successful_calls": 2,
                        "failed_calls": 0,
                        "unique_tools": ["read_file", "search_repo"],
                        "events": [
                            {"tool_name": "read_file", "status": "success"},
                            {"tool_name": "search_repo", "status": "success"},
                        ],
                    },
                }
            ],
        },
        {
            "attempt": 2,
            "phase": "correção",
            "correction_strategy": "json_diff",
            "passed": True,
            "returncode": 0,
            "agent_tools": [
                {
                    "role": "correction",
                    "agent_name": "CorrectionAgent",
                    "tool_runtime": {
                        "total_calls": 0,
                        "successful_calls": 0,
                        "failed_calls": 0,
                        "unique_tools": [],
                        "events": [],
                    },
                }
            ],
        },
    ]

    row = bm.compute_row(res, _snapshot())

    assert row["tool_calls_total"] == 2
    assert row["best_attempt_tool_calls"] == 0
    assert row["best_attempt_tool_sequence"] == ""
    assert json.loads(row["best_attempt_tools_by_agent"]) == []


def test_success_row():
    row = bm.compute_row(_success_result(), _snapshot())
    assert row["prompt_type"] == "agentic"
    assert row["execution_category"] == "success"
    assert row["functional_success"] is True
    assert row["execution_error"] == ""
    assert row["steps_passed"] == 3 and row["steps_total"] == 3
    assert row["scenarios_passed"] == 1 and row["scenarios_total"] == 1
    # rubric_v2
    assert row["score_step_coverage"] > 0.9
    assert row["score_ecosystem_consistency"] == 1.0
    assert row["score_syntax_signal"] == 1.0
    assert row["score_command_alignment"] == 1.0
    assert row["score_outcome_verification"] == 1.0
    assert row["eval_verdict"] == "pass"
    # repro recalculada a partir do ground truth (código gerado == alvo) → 1.0.
    # O effectiveness.reproduction "antigo" (0.29) NÃO é mais usado como fonte.
    assert row["repro_f1"] == 1.0


def test_infra_failure_row():
    res = {
        "repository": "r", "language": "nodejs", "model_name": "minimax/minimax-m2.5",
        "scenario_name": "s", "success": False,
        "final_code": "import x;\nGiven('a', () => {});",
        "cucumber_metrics": {
            "scenarios": {"passed": 0, "total": 1, "failed": 1},
            "steps": {"passed": 1, "total": 2, "failed": 1},
        },
        "attempts_log": [{
            "passed": False, "returncode": -1, "failure_reason": "exec_timeout",
            "error_analysis": {"primary_category": "timeout_error"},
            "log_tail": "[TIMEOUT 900s]",
        }],
        "effectiveness": {"compilation": True},
    }
    snap = {"id": "s_1", "feature_content": "Scenario: s\n  Given a\n  Then b", "docker_commands": ["npm test"]}
    row = bm.compute_row(res, snap)
    assert row["execution_category"] == "infrastructure_failure"
    assert row["execution_error"] == "exec_timeout"
    assert row["has_timeout"] is True
    assert row["functional_success"] is False
    assert row["steps_passed"] == 1 and row["steps_total"] == 2


def test_no_code_row():
    res = {
        "repository": "r", "language": "nodejs", "model_name": "m", "scenario_name": "s",
        "success": False, "final_code": "", "attempts_log": [{"failure_reason": "no_code_generated"}],
    }
    row = bm.compute_row(res, {"id": "z", "feature_content": ""})
    assert row["execution_category"] == "model_failure"
    assert row["execution_error"] == "no_code_generated"
    assert row["code_valid"] is False


def test_failed_row_reports_best_partial_attempt_from_trajectory(tmp_path):
    code_path = tmp_path / "attempt_03_correction.rb"
    code_path.write_text(
        "\n".join([
            "Given('there are {int} todo items') do |count|",
            "  count.times { |i| i }",
            "end",
            "When('I click on the page footer') do",
            "  find('footer.info').click",
            "end",
        ]),
        encoding="utf-8",
    )
    partial_metrics = {
        "scenarios": {"failed": 1, "total": 1},
        "steps": {"failed": 1, "skipped": 1, "passed": 6, "total": 8},
    }
    res = {
        "repository": "gowda_todomvc_feature",
        "language": "ruby",
        "model_name": "openai/gpt-5-mini",
        "scenario_name": "Removing focus from the form saves the item",
        "success": False,
        "final_code": None,
        "cucumber_metrics": None,
        "steps_passed": 0,
        "steps_total": 0,
        "attempts": 4,
        "attempts_log": [
            {
                "attempt": 1,
                "returncode": 1,
                "passed": False,
                "failure_reason": "rubocop_lint",
                "cucumber_metrics": {"scenarios": {}, "steps": {}},
            },
            {
                "attempt": 3,
                "returncode": 1,
                "passed": False,
                "failure_reason": "unknown",
                "cucumber_metrics": partial_metrics,
                "replay": {"code_path": str(code_path)},
                "effectiveness": {"compilation": True},
            },
            {
                "attempt": 4,
                "returncode": 1,
                "passed": False,
                "failure_reason": "rubocop_lint",
                "cucumber_metrics": {"scenarios": {}, "steps": {}},
            },
        ],
    }

    row = bm.compute_row(res, {"id": "removing_focus_from_the_form_saves_the_item_34d1a633"})

    assert row["code_valid"] is True
    assert row["compiled"] is True
    assert row["metrics_available"] is True
    assert row["execution_error"] == "model_failure"  # vocabulário controlado (não a categoria fina)
    assert row["steps_passed"] == 6
    assert row["steps_total"] == 8
    assert row["scenarios_failed"] == 1
    assert row["score_outcome_verification"] == 0.75


def test_failed_row_reports_zero_pass_execution_over_later_no_code(tmp_path):
    code_path = tmp_path / "attempt_02_correction.rb"
    code_path.write_text("Given('a') do\nend\n", encoding="utf-8")
    res = {
        "repository": "r",
        "language": "ruby",
        "model_name": "m",
        "scenario_name": "s",
        "success": False,
        "final_code": "",
        "cucumber_metrics": None,
        "attempts": 3,
        "attempts_log": [
            {
                "attempt": 2,
                "returncode": 1,
                "passed": False,
                "failure_reason": "unknown",
                "cucumber_metrics": {
                    "scenarios": {"failed": 1, "total": 1},
                    "steps": {"skipped": 3, "total": 3},
                },
                "replay": {"code_path": str(code_path)},
            },
            {"attempt": 3, "failure_reason": "agent_error"},
        ],
    }

    row = bm.compute_row(res, {"id": "s_1", "feature_content": "Scenario: s\n  Given a"})

    assert row["code_valid"] is True
    assert row["metrics_available"] is True
    assert row["execution_error"] == "model_failure"  # vocabulário controlado (não a categoria fina)
    assert row["steps_passed"] == 0
    assert row["steps_total"] == 3


def test_reportable_result_prefers_earliest_attempt_when_metrics_tie(tmp_path):
    attempt_02_code = "Given('a') do\n  :attempt_02\nend\n"
    attempt_03_code = "Given('a') do\n  :attempt_03\nend\n"
    code_path_02 = tmp_path / "attempt_02_correction.rb"
    code_path_03 = tmp_path / "attempt_03_correction.rb"
    code_path_02.write_text(attempt_02_code, encoding="utf-8")
    code_path_03.write_text(attempt_03_code, encoding="utf-8")
    tied_metrics = {
        "scenarios": {"failed": 1, "total": 1},
        "steps": {"failed": 1, "passed": 8, "total": 9},
    }
    res = {
        "repository": "r",
        "language": "ruby",
        "model_name": "m",
        "scenario_name": "s",
        "success": False,
        "final_code": attempt_03_code,
        "cucumber_metrics": tied_metrics,
        "steps_passed": 8,
        "steps_total": 9,
        "attempts": 3,
        "attempts_log": [
            {
                "attempt": 2,
                "returncode": 1,
                "passed": False,
                "failure_reason": "unknown",
                "cucumber_metrics": tied_metrics,
                "replay": {"code_path": str(code_path_02)},
            },
            {
                "attempt": 3,
                "returncode": 1,
                "passed": False,
                "failure_reason": "unknown",
                "cucumber_metrics": tied_metrics,
                "replay": {"code_path": str(code_path_03)},
            },
        ],
    }

    reported = bm._reportable_result(res)

    assert reported["reported_attempt"]["attempt"] == 2
    assert reported["best_attempt"] == 2
    assert reported["final_code"] == attempt_02_code


def test_verdict_thresholds():
    ok = {
        "exact_step_count": True, "minimum_step_coverage": True,
        "ecosystem_consistent": True, "tests_passed_when_executed": True,
    }
    assert bm._verdict_from_score(0.85, ok) == "pass"
    assert bm._verdict_from_score(0.60, ok) == "needs_review"
    assert bm._verdict_from_score(0.375, ok) == "fail"
    # rubric_v3: qualquer hard-check reprovado impede `pass` mesmo com score alto
    bad = dict(ok, minimum_step_coverage=False)
    assert bm._verdict_from_score(0.85, bad) == "needs_review"


def test_ecosystem_and_syntax_signals_by_language():
    assert bm._score_ecosystem_consistency("@Given('x')\nclass Foo {}", "java") == 1.0
    assert bm._score_ecosystem_consistency("Given('x') do\nend", "ruby") == 1.0
    assert bm._score_ecosystem_consistency("Given('x', () => {})", "nodejs") == 1.0
    assert bm._score_ecosystem_consistency("print('nope')", "nodejs") == 0.0
    assert bm._score_syntax_signal("class Foo { }", "java") == 1.0
    assert bm._score_syntax_signal("Given('x') do\n  y\nend", "ruby") == 1.0


def test_syntax_signal_nodejs_commonjs_require_not_zeroed():
    # Regressão: código CommonJS válido (require) COM `: ` (object literal) era
    # roteado para typescript e exigia `import`, zerando o sinal. Agora nodejs
    # aceita require OU import.
    code = ("const { Given } = require('@cucumber/cucumber');\n"
            "const opts = { a: 1 };\nGiven('a', () => {});")
    assert bm._score_syntax_signal(code, "nodejs") == 1.0
    # ESM/TS (rotulado nodejs no dataset) também vale
    assert bm._score_syntax_signal("import { Given } from 'x';\nGiven('a', () => {});", "nodejs") == 1.0


def test_ecosystem_ruby_multiline_given_not_zeroed():
    # Regressão: `Given(...)` com argumentos multi-linha antes de `do` falhava no
    # regex antigo `(Given|When|Then)\(.*\) do` (sem DOTALL) → falso-0 em código que
    # PASSAVA. Checagem leniente agora reconhece.
    code = "Given(\n  /^I have (\\d+) todos$/\n) do |count|\n  count.times { |i| i }\nend"
    assert bm._score_ecosystem_consistency(code, "ruby") == 1.0


def test_success_not_downgraded_by_static_step_count():
    # Regressão: um run que PASSOU funcionalmente não pode virar `fail`/`needs_review`
    # por mismatch da extração estática de steps (exact_step_count). Código CommonJS
    # (require) que passou → syn=1 e verdict=pass.
    glue = ("const { Given, When, Then } = require('@cucumber/cucumber');\n"
            "const opts = { a: 1 };\n"
            "Given('a', () => {});\nWhen('b', () => {});\nThen('c', () => {});")
    res = {
        "repository": "r", "language": "nodejs", "model_name": "m", "scenario_name": "x",
        "success": True, "final_code": glue, "attempts": 1,
        "cucumber_metrics": {"scenarios": {"passed": 1, "total": 1},
                             "steps": {"passed": 3, "total": 3}},
        "attempts_log": [{"attempt": 1, "phase": "geração", "passed": True, "returncode": 0}],
        "effectiveness": {"compilation": True},
    }
    snap = {"id": "x_1", "feature_content": "Scenario: x\n  Given a\n  When b\n  Then c",
            "docker_commands": ["docker-compose up"]}
    row = bm.compute_row(res, snap)
    assert row["score_syntax_signal"] == 1.0
    assert row["functional_success"] is True
    assert row["eval_verdict"] == "pass"


def test_green_cucumber_metrics_override_stale_failed_pipeline_status():
    glue = (
        "const { Given, When, Then } = require('@cucumber/cucumber');\n"
        "Given('a', () => {});\n"
        "When('b', () => {});\n"
        "Then('c', () => {});"
    )
    metrics = {
        "scenarios": {"passed": 1, "failed": 0, "total": 1},
        "steps": {"passed": 3, "failed": 0, "total": 3},
    }
    res = {
        "repository": "r",
        "language": "nodejs",
        "model_name": "m",
        "scenario_name": "x",
        "success": False,
        "final_code": glue,
        "attempts": 4,
        "cucumber_metrics": metrics,
        "attempts_log": [
            {
                "attempt": 4,
                "phase": "correção",
                "correction_strategy": "json_diff",
                "passed": False,
                "returncode": 0,
                "failure_reason": "model_failure",
                "cucumber_metrics": metrics,
            }
        ],
        "effectiveness": {"compilation": True},
    }
    snap = {
        "id": "x_1",
        "feature_content": "Scenario: x\n  Given a\n  When b\n  Then c",
        "docker_commands": ["docker-compose up"],
    }

    row = bm.compute_row(res, snap)

    assert row["execution_category"] == "success"
    assert row["execution_error"] == ""
    assert row["functional_success"] is True
    assert row["command_success"] is True
    assert row["winning_agent"] == "CorrectionAgent"
    assert row["success_attempt"] == 4
    assert row["eval_verdict"] == "pass"


def test_functional_success_not_blocked_by_static_minimum_step_coverage_proxy():
    glue = (
        "const { Given, When, Then } = require('@cucumber/cucumber');\n"
        "Given('a', () => {});\n"
        "When('b', () => {});\n"
        "Then('c', () => {});"
    )
    res = _success_result()
    res["final_code"] = glue
    res["cucumber_metrics"] = {
        "scenarios": {"passed": 1, "failed": 0, "total": 1},
        "steps": {"passed": 4, "failed": 0, "total": 4},
    }
    snap = {
        "id": "x_1",
        "feature_content": (
            "Scenario: x\n"
            "  Given a\n"
            "  When b\n"
            "  Then c\n"
            "  Then statically unmatched but already green at runtime"
        ),
        "docker_commands": ["docker-compose up"],
    }

    row = bm.compute_row(res, snap)

    assert row["score_step_coverage"] < 0.8
    assert row["functional_success"] is True
    assert row["eval_verdict"] == "pass"


def test_snapshot_id_from_target_file():
    snap = {"target_file": "/home/x/gwt-llms-research/repositories/snapshots/"
                           "qavajs_html-formatter/data_table_a0f7f6ee/features/step_definitions/s.ts"}
    res = {"repository": "qavajs_html-formatter"}
    assert bm._snapshot_id(res, snap) == "data_table_a0f7f6ee"


def test_snapshot_id_trailing_slash_and_snapshot_path():
    res = {"repository": "qavajs_html-formatter"}
    assert bm._snapshot_id(res, {"target_file": "/x/qavajs_html-formatter/data_table_a0f7f6ee/"}) == "data_table_a0f7f6ee"
    assert bm._snapshot_id(res, {"snapshot_path": "/x/qavajs_html-formatter/data_table_a0f7f6ee"}) == "data_table_a0f7f6ee"


def test_cost_price_estimate_is_default(monkeypatch):
    # Por padrão estimamos por input/cache/output quando o provider não reporta
    # custo total, espelhando a contagem real de usage_metadata do LangChain.
    monkeypatch.delenv("BRINAI_COST_ESTIMATE", raising=False)
    from src.core.llm_costs import summarize_prompt_artifact_costs
    art = {"llm_usage": {"model": "openai/gpt-5-mini", "prompt_tokens": 2367,
                         "completion_tokens": 1973, "cost_usd": 0.0, "cost_available": False}}
    summary = summarize_prompt_artifact_costs([art])
    assert abs(summary["cost_usd"] - 0.00453775) < 1e-9
    assert summary["transactions_with_cost"] == 1
    assert summary["missing_cost_transactions"] == 0


def test_cost_price_estimate_can_be_disabled(monkeypatch):
    monkeypatch.setenv("BRINAI_COST_ESTIMATE", "0")
    from src.core.llm_costs import summarize_prompt_artifact_costs
    art = {"llm_usage": {"model": "openai/gpt-5-mini", "prompt_tokens": 2367,
                         "completion_tokens": 1973, "cost_usd": 0.0, "cost_available": False}}
    summary = summarize_prompt_artifact_costs([art])
    assert summary["cost_usd"] == 0.0
    assert summary["missing_cost_transactions"] == 1


def test_cost_provider_value_not_overwritten():
    from src.core.llm_costs import summarize_prompt_artifact_costs
    art = {"llm_usage": {"model": "openai/gpt-5-mini", "prompt_tokens": 100,
                         "completion_tokens": 100, "cost_usd": 0.009, "cost_available": True}}
    assert abs(summarize_prompt_artifact_costs([art])["cost_usd"] - 0.009) < 1e-9


def test_write_csv(tmp_path):
    rows = [bm.compute_row(_success_result(), _snapshot())]
    out = tmp_path / "metrics.csv"
    bm.write_baseline_csv(rows, out)
    content = out.read_text(encoding="utf-8")
    assert content.splitlines()[0] == ",".join(bm.CSV_COLUMNS)
    assert "vinjatovix_ts-api" in content
