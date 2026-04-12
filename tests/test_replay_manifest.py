from src.core.trajectory_saver import TrajectorySaver
from src.eval.reporter import EvalReporter
from src.eval.task import Transcript, Trial


def test_trajectory_saver_builds_replay_manifest_and_lists_python_attempts(tmp_path):
    saver = TrajectorySaver(str(tmp_path / "trajectories"))
    model_name = "gemini-2.5-flash_rag_on"
    repository = "org/repo"
    scenario_name = "Register with valid credentials"

    saver.save_attempt(
        model_name=model_name,
        repository=repository,
        scenario_name=scenario_name,
        language="python",
        attempt=1,
        phase="correcao",
        code="print('ok')\n",
        file_extension=".py",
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

    manifest = saver.build_replay_manifest(
        model_name=model_name,
        repository=repository,
        scenario_name=scenario_name,
        attempt=1,
        phase="correcao",
        file_extension=".py",
    )

    assert manifest["trajectory_dir"].endswith(
        "gemini-2.5-flash_rag_on/org_repo/Register_with_valid_credentials"
    )
    assert manifest["code_path"].endswith("attempt_01_correcao.py")
    assert manifest["attempt_metadata_path"].endswith("attempt_01_correcao_meta.json")
    assert manifest["error_log_path"].endswith("attempt_01_error.log")
    assert manifest["metadata_path"].endswith("metadata.json")

    attempts = saver.list_attempts(
        model_name=model_name,
        repository=repository,
        scenario_name=scenario_name,
    )
    assert len(attempts) == 1
    assert attempts[0]["has_error_log"] is True
    assert attempts[0]["file"].endswith("attempt_01_correcao.py")


def test_eval_reporter_serializes_replay_manifest_in_trial_payload():
    reporter = EvalReporter(verbose=False)
    transcript = Transcript(
        pipeline_result={
            "success": True,
            "attempts": 2,
            "run_id": "eval-20260411-01",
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
    assert payload["replay"]["trajectory_dir"].endswith("/model/repo/scenario")
    assert payload["replay"]["metadata_path"].endswith("/metadata.json")
