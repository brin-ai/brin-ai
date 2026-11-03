from types import SimpleNamespace

from src.core.llm_costs import (
    aggregate_pipeline_costs,
    extract_llm_usage_metadata,
    merge_usage_metadata,
    summarize_pipeline_cost,
    summarize_prompt_artifact_costs,
)


def test_extracts_openrouter_usage_cost_from_response_metadata():
    response = SimpleNamespace(
        content="ok",
        response_metadata={
            "id": "gen-123",
            "model": "openai/gpt-5-mini",
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 30,
                "total_tokens": 150,
                "cost": "0.0015",
                "cost_details": {"upstream_inference_cost": 0.0012},
            },
        },
    )

    usage = extract_llm_usage_metadata(
        response,
        provider="openrouter",
        model_name="openai/gpt-5-mini",
    )

    assert usage["generation_id"] == "gen-123"
    assert usage["model"] == "openai/gpt-5-mini"
    assert usage["prompt_tokens"] == 120
    assert usage["completion_tokens"] == 30
    assert usage["total_tokens"] == 150
    assert usage["cost_usd"] == 0.0015
    assert usage["cost_available"] is True
    assert usage["cost_details"]["upstream_inference_cost"] == 0.0012


def test_extracts_langchain_usage_metadata_tokens():
    response = SimpleNamespace(
        content="ok",
        usage_metadata={
            "input_tokens": 11,
            "output_tokens": 5,
            "total_tokens": 16,
            "input_token_details": {"cache_read": 3},
            "output_token_details": {"reasoning": 2},
        },
        response_metadata={"model_name": "openai/gpt-5-mini"},
    )

    usage = extract_llm_usage_metadata(response, provider="openrouter")

    assert usage["prompt_tokens"] == 11
    assert usage["completion_tokens"] == 5
    assert usage["input_tokens"] == 11
    assert usage["output_tokens"] == 5
    assert usage["cached_tokens"] == 3
    assert usage["cached_input_tokens"] == 3
    assert usage["reasoning_tokens"] == 2
    assert usage["reasoning_output_tokens"] == 2
    assert usage["input_cost_usd"] == 0.000002
    assert usage["cached_input_cost_usd"] == 0.000000075
    assert usage["output_cost_usd"] == 0.00001
    assert usage["cost_available"] is True
    assert usage["cost_estimated"] is True
    assert usage["cost_source"] == "price_table_estimate"


def test_openrouter_generation_lookup_replaces_estimated_cost_and_dashboard_tokens():
    local = {
        "provider": "openrouter",
        "model": "openai/gpt-5-mini",
        "generation_id": "gen-1",
        "prompt_tokens": 4666,
        "completion_tokens": 966,
        "total_tokens": 5632,
        "input_tokens": 4666,
        "output_tokens": 966,
        "cost_usd": 0.002,
        "cost_available": True,
        "cost_estimated": True,
        "cost_source": "price_table_estimate",
    }
    provider = {
        "provider": "openrouter",
        "model": "openai/gpt-5-mini-2025-08-07",
        "generation_id": "gen-1",
        "prompt_tokens": 4893,
        "completion_tokens": 996,
        "total_tokens": 5889,
        "input_tokens": 4893,
        "output_tokens": 996,
        "cost_usd": 0.0023209,
        "cost_available": True,
        "cost_estimated": False,
        "cost_source": "top_level.total_cost",
        "generation_lookup": {"attempted": True, "success": True},
    }

    merged = merge_usage_metadata(local, provider)

    assert merged["prompt_tokens"] == 4893
    assert merged["completion_tokens"] == 996
    assert merged["total_tokens"] == 5889
    assert merged["input_tokens"] == 4893
    assert merged["output_tokens"] == 996
    assert merged["cost_usd"] == 0.0023209
    assert merged["cost_estimated"] is False
    assert merged["cost_source"] == "top_level.total_cost"


def test_summarizes_prompt_artifact_costs_by_transaction_and_model():
    artifacts = [
        {
            "artifact_id": "plan-1",
            "timestamp": "2026-06-16T10:00:00",
            "role": "planning",
            "agent_name": "PlanningAgent",
            "kind": "planning",
            "llm_usage": {
                "provider": "openrouter",
                "model": "openai/gpt-5-mini",
                "generation_id": "gen-plan",
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "cached_tokens": 0,
                "reasoning_tokens": 0,
                "cost_usd": 0.0012,
                "cost_currency": "USD",
                "cost_available": True,
                "cost_source": "response_metadata.usage.cost",
            },
        },
        {
            "artifact_id": "gen-1",
            "timestamp": "2026-06-16T10:01:00",
            "role": "generation",
            "agent_name": "UnifiedStepsAgent",
            "kind": "generation",
            "llm_usage": {
                "provider": "openrouter",
                "model": "openai/gpt-5-mini",
                "generation_id": "gen-code",
                "prompt_tokens": 200,
                "completion_tokens": 80,
                "total_tokens": 280,
                "cached_tokens": 10,
                "reasoning_tokens": 3,
                "cost_usd": 0.0038,
                "cost_currency": "USD",
                "cost_available": True,
                "cost_source": "response_metadata.usage.cost",
            },
        },
    ]

    summary = summarize_prompt_artifact_costs(artifacts)

    assert summary["transactions"] == 2
    assert summary["transactions_with_cost"] == 2
    assert summary["missing_cost_transactions"] == 0
    assert summary["prompt_tokens"] == 300
    assert summary["completion_tokens"] == 100
    assert summary["total_tokens"] == 400
    assert summary["cached_tokens"] == 10
    assert summary["reasoning_tokens"] == 3
    assert summary["cost_usd"] == 0.005
    assert summary["input_cost_usd"] == 0.0000725
    assert summary["cached_input_cost_usd"] == 0.00000025
    assert summary["total_input_cost_usd"] == 0.00007275
    assert summary["output_cost_usd"] == 0.0002
    assert summary["by_model"]["openai/gpt-5-mini"]["cost_usd"] == 0.005
    assert summary["by_agent"]["PlanningAgent"]["input_tokens"] == 100
    assert summary["by_agent"]["PlanningAgent"]["output_tokens"] == 20
    assert summary["by_agent"]["PlanningAgent"]["input_cost_usd"] == 0.000025
    assert summary["by_agent"]["PlanningAgent"]["output_cost_usd"] == 0.00004
    assert summary["by_agent"]["UnifiedStepsAgent"]["cached_input_cost_usd"] == 0.00000025
    assert summary["transactions_detail"][0]["artifact_id"] == "plan-1"
    assert summary["transactions_detail"][1]["input_cost_usd"] == 0.0000475
    assert summary["transactions_detail"][1]["output_cost_usd"] == 0.00016


def test_summarizes_dashboard_tokens_from_native_provider_tokens():
    artifacts = [
        {
            "artifact_id": "gen-1",
            "role": "generation",
            "agent_name": "UnifiedStepsAgent",
            "llm_usage": {
                "provider": "openrouter",
                "model": "openai/gpt-5-mini",
                "input_tokens": 100,
                "output_tokens": 20,
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "native_input_tokens": 130,
                "native_output_tokens": 35,
                "cost_usd": 0.001,
                "cost_available": True,
            },
        }
    ]

    summary = summarize_prompt_artifact_costs(artifacts)

    assert summary["input_tokens"] == 130
    assert summary["output_tokens"] == 35
    assert summary["total_tokens"] == 165
    assert summary["visible_input_tokens"] == 100
    assert summary["visible_output_tokens"] == 20
    assert summary["visible_total_tokens"] == 120
    assert summary["prompt_tokens"] == 100
    assert summary["completion_tokens"] == 20
    assert summary["by_agent"]["UnifiedStepsAgent"]["input_tokens"] == 130
    assert summary["transactions_detail"][0]["output_tokens"] == 35
    assert summary["transactions_detail"][0]["visible_output_tokens"] == 20


def test_summarizes_pipeline_cost_and_run_total():
    result = {
        "provider": "openrouter",
        "model_name": "openai/gpt-5-mini",
        "planning_prompt_artifacts": [
            {
                "artifact_id": "plan-1",
                "role": "planning",
                "agent_name": "PlanningAgent",
                "kind": "planning",
                "llm_usage": {
                    "model": "openai/gpt-5-mini",
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "cost_usd": 0.00015,
                    "cost_available": True,
                },
            }
        ],
        "attempts_log": [
            {
                "attempt": 1,
                "phase": "geracao",
                "correction_strategy": "generation",
                "prompt_artifacts": [
                    {
                        "artifact_id": "gen-1",
                        "role": "generation",
                        "agent_name": "UnifiedStepsAgent",
                        "kind": "generation",
                        "llm_usage": {
                            "model": "openai/gpt-5-mini",
                            "prompt_tokens": 20,
                            "completion_tokens": 10,
                            "total_tokens": 30,
                            "cost_usd": 0.0003,
                            "cost_available": True,
                        },
                    }
                ],
            }
        ],
    }

    trajectory = summarize_pipeline_cost(result)
    run_total = aggregate_pipeline_costs([result])

    assert trajectory["planning"]["total_tokens"] == 15
    assert trajectory["attempts"][0]["summary"]["total_tokens"] == 30
    assert trajectory["total"]["total_tokens"] == 45
    assert trajectory["total"]["cost_usd"] == 0.00045
    assert run_total["cost_usd"] == 0.00045
