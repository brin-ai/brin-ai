from langchain_core.messages import AIMessage

from src.eval.graders.quality import CodeQualityGrader
from src.eval.task import Transcript, Trial


class _LLM:
    _brin_provider = "openrouter"
    _brin_model_name = "openai/gpt-5-mini"

    def invoke(self, _messages):
        return AIMessage(
            content="""{
              "step_completeness": {"score": 10, "justification": "ok"},
              "code_correctness": {"score": 9, "justification": "ok"},
              "idiomatic_style": {"score": 8, "justification": "ok"},
              "parameter_handling": {"score": 7, "justification": "ok"},
              "robustness": {"score": 6, "justification": "ok"}
            }""",
            response_metadata={
                "model_name": "openai/gpt-5-mini",
                "token_usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                    "cost": 0.001,
                },
            },
        )


def test_code_quality_grader_records_direct_llm_usage(monkeypatch):
    monkeypatch.setenv("BRIN_OPENROUTER_GENERATION_LOOKUP", "0")
    trial = Trial(
        task_id="t",
        trial_num=1,
        transcript=Transcript(
            {
                "success": True,
                "final_code": "Given('a') do\nend\n",
                "feature_content": "Scenario: x\n  Given a",
                "language": "ruby",
                "repository": "repo",
                "attempts": 1,
            }
        ),
    )

    result = CodeQualityGrader(_LLM()).grade(trial)

    assert result.error is None
    assert result.details["llm_usage"]["input_tokens"] == 100
    assert result.details["llm_usage"]["output_tokens"] == 20
    assert result.details["llm_usage"]["cost_usd"] == 0.001
    assert result.details["llm_cost"]["amount_usd"] == 0.001
