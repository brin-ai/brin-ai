from types import SimpleNamespace

from src.agents.planning_agent import ExecutionPlan
from src.core.error_analysis import AttemptRecord, ErrorAnalysis
from src.core.pipeline import Pipeline
from src.core.project_analyzer import ProjectKnowledge
from src.core.project_info import ProjectInfo


class _FailPlanner:
    def plan(self, _snapshot):
        raise ValueError("planning boom")


def _result_seed():
    return {
        "repository": "repo",
        "language": "nodejs",
        "snapshot_path": "/tmp/snapshot",
        "scenario_name": "scenario",
        "success": False,
        "attempts": 0,
        "attempts_log": [],
        "final_code": None,
        "cucumber_metrics": None,
        "effectiveness": None,
        "run_id": None,
        "model_name": None,
        "provider": None,
        "rag_enabled": False,
        "rag_mode": "rag_off",
        "correction_mode": "baseline_json_diff",
        "all_steps_passed": False,
        "has_undefined_steps": False,
        "has_failed_steps": False,
        "scenarios_passed": 0,
        "scenarios_total": 0,
        "steps_passed": 0,
        "steps_total": 0,
        "started_at": "now",
        "finished_at": None,
        "error": None,
        "planning_agent_tools": None,
    }


def _pipeline(planner=None):
    return Pipeline(
        planning_agent=planner or SimpleNamespace(plan=lambda snapshot: snapshot),
        steps_agent=SimpleNamespace(),
        correction_agent=SimpleNamespace(),
        llm=SimpleNamespace(),
        use_rag=False,
    )


def _plan(snapshot_path="/tmp/snapshot"):
    return ExecutionPlan(
        repository="repo",
        language="nodejs",
        snapshot_path=snapshot_path,
        target_file=f"{snapshot_path}/features/steps/demo.steps.ts",
        file_extension=".ts",
        feature_content="Feature: Demo\n  Scenario: scenario\n    Given a valid request",
        scenario_name="scenario",
        project_info=ProjectInfo("nodejs", snapshot_path),
        steps_to_implement=["Given a valid request"],
        lang_context="Node.js TypeScript",
        deps_context="axios, chai",
        system_code_summary="_Nenhum arquivo de sistema_",
        build_file_summary="package.json",
        strategy="Implement the request step.",
        warnings=[],
        docker_commands=["npm test"],
        project_knowledge=ProjectKnowledge(
            repository="repo",
            language="nodejs",
            http_client="axios",
            assertion_library="chai",
        ),
    )


def test_pipeline_exposes_langgraph_workflow_summary():
    pipeline = _pipeline()

    summary = pipeline.get_workflow_runtime_summary()

    assert summary["backend"] == "langgraph"
    assert summary["graph_class"] == "CompiledStateGraph"
    assert summary["state_schema"] == "PipelineState"
    assert summary["nodes"] == ["plan", "run_attempt", "finish"]
    assert summary["checkpointer_enabled"] is True
    assert summary["store_backend"] == "InMemoryStore"
    assert summary["thread_id"] is None


def test_pipeline_plan_node_routes_to_finish_on_planning_failure():
    pipeline = _pipeline(planner=_FailPlanner())
    snapshot = {
        "repository": "repo",
        "language": "nodejs",
        "snapshot_path": "/tmp/snapshot",
        "scenario_name": "scenario",
    }

    command = pipeline._graph_plan_node(
        pipeline._build_initial_state(snapshot, _result_seed(), "thread-1"),
        SimpleNamespace(store=pipeline.workflow_store),
    )

    assert command.goto == "finish"
    assert "PlanningAgent falhou" in command.update["result"]["error"]
    assert command.update["status"] == "planning_failed"


def test_pipeline_plan_node_loads_repo_memory_into_plan():
    pipeline = _pipeline(planner=SimpleNamespace(plan=lambda snapshot: _plan(snapshot["snapshot_path"])))
    snapshot = {
        "repository": "repo",
        "language": "nodejs",
        "snapshot_path": "/tmp/snapshot",
        "scenario_name": "scenario",
    }
    pipeline._remember_repo_failure(
        pipeline.workflow_store,
        repo="repo",
        lang="nodejs",
        scenario_name="older scenario",
        record=AttemptRecord(
            attempt=1,
            phase="correction",
            code="const noop = true;",
            error_log="Cannot find module 'left-pad'",
            analysis=ErrorAnalysis("Cannot find module 'left-pad'"),
        ),
    )

    command = pipeline._graph_plan_node(
        pipeline._build_initial_state(snapshot, _result_seed(), "thread-2"),
        SimpleNamespace(store=pipeline.workflow_store),
    )

    assert command.goto == "run_attempt"
    assert command.update["repo_history_payload"]
    assert "left-pad" in command.update["plan_payload"]["memory_context"]


def test_pipeline_plan_roundtrip_keeps_memory_context():
    pipeline = _pipeline()
    plan = _plan()
    plan.memory_context = "Known repo memory"

    restored = pipeline._deserialize_plan(pipeline._serialize_plan(plan))

    assert restored.memory_context == "Known repo memory"
    assert restored.project_knowledge is not None
    assert restored.project_knowledge.http_client == "axios"
