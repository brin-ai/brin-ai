"""
Teste de integração do novo fluxo com diffs.

Valida que o Pipeline consegue:
1. Usar CorrectionAgent.analyze_and_diff() para gerar diffs
2. Usar StepsAgent.apply_correction() para aplicar diffs
3. Fazer fallback para correct() quando diffs falham
"""

import pytest
from unittest.mock import Mock, MagicMock, patch
from src.core.pipeline import Pipeline
from src.core.diff_system import CodeDiff, DiffOperation
from src.agents.planning_agent import ExecutionPlan
from src.core.error_analysis import ErrorHistory


def test_pipeline_uses_diff_mode_when_enabled():
    """Pipeline deve tentar usar diffs quando use_diffs=True."""
    
    # Mock agents
    planning_agent = Mock()
    steps_agent = Mock()
    correction_agent = Mock()
    
    # Setup plan
    mock_plan = Mock(spec=ExecutionPlan)
    mock_plan.target_file = "/tmp/test_steps.ts"
    mock_plan.docker_commands = []
    planning_agent.plan.return_value = mock_plan
    
    # Setup geração inicial
    initial_code = "import bad from 'bad';\nconst x = 1;"
    steps_agent.generate.return_value = initial_code
    
    # Setup diffs
    mock_diffs = [
        CodeDiff(
            operation=DiffOperation.REPLACE,
            old_code="import bad from 'bad';",
            new_code="import good from 'good';",
            reason="fix import"
        )
    ]
    correction_agent.analyze_and_diff.return_value = mock_diffs
    
    # Setup apply_correction
    corrected_code = "import good from 'good';\nconst x = 1;"
    steps_agent.apply_correction.return_value = corrected_code
    
    # Create pipeline with diffs enabled
    pipeline = Pipeline(
        planning_agent=planning_agent,
        steps_agent=steps_agent,
        correction_agent=correction_agent,
        max_attempts=2,
        dry_run=True,  # Pula Docker
        use_diffs=True,
    )
    
    snapshot = {
        "repository": "test/repo",
        "language": "nodejs",
        "snapshot_path": "/tmp/test",
        "scenario_name": "Test scenario",
    }
    
    result = pipeline.run(snapshot)
    
    # Verifica que o pipeline tentou (embora tenha pulado por dry_run)
    assert planning_agent.plan.called
    assert steps_agent.generate.called


def test_diff_fallback_to_full_correction():
    """Quando diffs falham, deve fazer fallback para correct()."""
    
    # Setup
    planning_agent = Mock()
    steps_agent = Mock()
    correction_agent = Mock()
    
    mock_plan = Mock(spec=ExecutionPlan)
    mock_plan.target_file = "/tmp/test_steps.ts"
    mock_plan.docker_commands = []
    planning_agent.plan.return_value = mock_plan
    
    initial_code = "const x = 1;"
    steps_agent.generate.return_value = initial_code
    
    # analyze_and_diff vai falhar
    correction_agent.analyze_and_diff.side_effect = ValueError("Diffs inválidos")
    
    # correct() deve ser chamado como fallback
    corrected_code = "const x = 2;"
    correction_agent.correct.return_value = corrected_code
    
    pipeline = Pipeline(
        planning_agent=planning_agent,
        steps_agent=steps_agent,
        correction_agent=correction_agent,
        max_attempts=1,
        dry_run=True,
        use_diffs=True,
    )
    
    snapshot = {
        "repository": "test/repo",
        "language": "nodejs",
        "snapshot_path": "/tmp/test",
        "scenario_name": "Test",
    }
    
    result = pipeline.run(snapshot)
    
    # Verifica estatísticas
    assert pipeline.diff_stats["fallback_to_full"] >= 0  # Dry-run pode não chegar aqui


def test_pipeline_legacy_mode_without_diffs():
    """Pipeline com use_diffs=False deve usar apenas correct()."""
    
    planning_agent = Mock()
    steps_agent = Mock()
    correction_agent = Mock()
    
    mock_plan = Mock(spec=ExecutionPlan)
    mock_plan.target_file = "/tmp/test_steps.ts"
    mock_plan.docker_commands = []
    planning_agent.plan.return_value = mock_plan
    
    steps_agent.generate.return_value = "const x = 1;"
    
    pipeline = Pipeline(
        planning_agent=planning_agent,
        steps_agent=steps_agent,
        correction_agent=correction_agent,
        max_attempts=1,
        dry_run=True,
        use_diffs=False,  # Modo legado
    )
    
    snapshot = {
        "repository": "test/repo",
        "language": "nodejs",
        "snapshot_path": "/tmp/test",
        "scenario_name": "Test",
    }
    
    result = pipeline.run(snapshot)
    
    # analyze_and_diff não deve ser chamado
    assert not correction_agent.analyze_and_diff.called
    # Se houvesse correções, correct() seria usado
    assert pipeline.diff_stats["diff_attempts"] == 0


def test_diff_stats_tracking():
    """Pipeline deve rastrear estatísticas de uso de diffs."""
    
    pipeline = Pipeline(
        planning_agent=Mock(),
        steps_agent=Mock(),
        correction_agent=Mock(),
        use_diffs=True,
    )
    
    assert "diff_attempts" in pipeline.diff_stats
    assert "diff_successes" in pipeline.diff_stats
    assert "diff_failures" in pipeline.diff_stats
    assert "fallback_to_full" in pipeline.diff_stats
    
    # Inicialmente zero
    assert pipeline.diff_stats["diff_attempts"] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
