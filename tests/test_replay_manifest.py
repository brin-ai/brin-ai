import json

from src.core.trajectory_saver import TrajectorySaver
from src.eval.reporter import EvalReporter
from src.eval.task import Transcript, Trial


def test_trajectory_saver_builds_replay_manifest_and_lists_attempts(tmp_path):
    saver = TrajectorySaver(str(tmp_path / "trajectories"))
    model_name = "gemini-2.5-flash_rag_on"
    repository = "org/repo"
    scenario_name = "Register with valid credentials"

    saver.save_attempt(
        model_name=model_name,
        repository=repository,
        scenario_name=scenario_name,
        language="nodejs",
        attempt=1,
        phase="correcao",
        code="Given('ok', function () {});\n",
        file_extension=".js",
        metadata={"foo": "bar"},
    )
    saver.save_error_log(
        model_name=model_name,
        repository=repository,
        scenario_name=scenario_name,
        attempt=1,
        error_log="boom",
    )
    saver.save_final_result(
        model_name=model_name,
        repository=repository,
        scenario_name=scenario_name,
        result={"success": False, "attempts": 1},
    )
    tool_trace_path = saver.save_tool_trace(
        model_name=model_name,
        repository=repository,
        scenario_name=scenario_name,
        tool_trace={"attempts": [{"attempt": 1, "tool_sequence": ["read_file"]}]},
    )

    manifest = saver.build_replay_manifest(
        model_name=model_name,
        repository=repository,
        scenario_name=scenario_name,
        attempt=1,
        phase="correcao",
        file_extension=".js",
    )

    assert manifest["trajectory_dir"].endswith(
        "gemini-2.5-flash_rag_on/org_repo/Register_with_valid_credentials"
    )
    assert manifest["code_path"].endswith("attempt_01_correcao.js")
    assert manifest["attempt_metadata_path"].endswith("attempt_01_correcao_meta.json")
    assert manifest["error_log_path"].endswith("attempt_01_error.log")
    assert manifest["metadata_path"].endswith("metadata.json")
    assert manifest["tool_trace_path"].endswith("tool_trace.json")
    assert json.loads(tool_trace_path.read_text(encoding="utf-8"))["tool_trace"]["attempts"][0]["tool_sequence"] == ["read_file"]

    attempts = saver.list_attempts(
        model_name=model_name,
        repository=repository,
        scenario_name=scenario_name,
    )
    assert len(attempts) == 1
    assert attempts[0]["has_error_log"] is True
    assert attempts[0]["file"].endswith("attempt_01_correcao.js")


def test_eval_reporter_serializes_replay_manifest_in_trial_payload():
    reporter = EvalReporter(verbose=False)
    transcript = Transcript(
        pipeline_result={
            "success": True,
            "attempts": 2,
            "run_id": "eval-20260411-01",
            "model_name": "gemini-2.5-flash",
            "provider": "google",
            "planning_prompt_artifacts": [
                {
                    "artifact_id": "plan-1",
                    "role": "planning",
                    "system_prompt": "plan system",
                    "user_prompt": "plan user",
                    "response_text": "{\"ok\":true}",
                    "response_chars": 11,
                }
            ],
            "planning_stage": {
                "llm_trace": [
                    {
                        "artifact_id": "plan-1",
                        "prompt": {"system": "plan system", "user": "plan user", "prefill": ""},
                        "response": {"text": "{\"ok\":true}", "chars": 11, "metadata": {}},
                    }
                ]
            },
            "attempts_log": [
                {
                    "attempt": 1,
                    "phase": "geração",
                    "llm_trace": [
                        {
                            "artifact_id": "gen-1",
                            "prompt": {"system": "gen system", "user": "gen user", "prefill": ""},
                            "response": {"text": "Given('ok')", "chars": 11, "metadata": {}},
                        }
                    ],
                }
            ],
            "trace": {
                "planning": {
                    "llm_trace": [
                        {
                            "artifact_id": "plan-1",
                            "prompt": {"system": "plan system", "user": "plan user", "prefill": ""},
                            "response": {"text": "{\"ok\":true}", "chars": 11, "metadata": {}},
                        }
                    ]
                },
                "trajectory": [
                    {
                        "attempt": 1,
                        "phase": "geração",
                        "llm_trace": [
                            {
                                "artifact_id": "gen-1",
                                "prompt": {"system": "gen system", "user": "gen user", "prefill": ""},
                                "response": {"text": "Given('ok')", "chars": 11, "metadata": {}},
                            }
                        ],
                    }
                ],
            },
            "replay": {
                "trajectory_dir": "/tmp/output/trajectories/model/repo/scenario",
                "metadata_path": "/tmp/output/trajectories/model/repo/scenario/metadata.json",
            },
            "cucumber_metrics": {"steps": {"passed": 3, "total": 3}},
        }
    )
    trial = Trial(task_id="repo::scenario", trial_num=1, transcript=transcript)

    payload = reporter._trial_to_dict(trial)

    assert payload["run_id"] == "eval-20260411-01"
    assert payload["model_name"] == "gemini-2.5-flash"
    assert payload["provider"] == "google"
    assert payload["replay"]["trajectory_dir"].endswith("/model/repo/scenario")
    assert payload["replay"]["metadata_path"].endswith("/metadata.json")
    assert payload["planning_prompt_artifacts"][0]["user_prompt"] == "plan user"
    assert payload["attempts_log"][0]["llm_trace"][0]["response"]["text"] == "Given('ok')"
    assert payload["trace"]["planning"]["llm_trace"][0]["prompt"]["system"] == "plan system"
