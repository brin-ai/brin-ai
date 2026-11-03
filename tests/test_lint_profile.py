import textwrap

from src.core.lint_profile import infer_lint_profile


def test_infer_ruby_lint_profile_reads_rubocop_line_length(tmp_path):
    (tmp_path / "Gemfile").write_text("gem 'rubocop'\n", encoding="utf-8")
    (tmp_path / ".rubocop.yml").write_text(
        textwrap.dedent(
            """
            Layout/LineLength:
              Max: 80
            Style/FrozenStringLiteralComment:
              Enabled: true
            Metrics/MethodLength:
              Max: 12
            Metrics/BlockLength:
              Max: 25
            """
        ).strip(),
        encoding="utf-8",
    )
    target = tmp_path / "features" / "step_definitions" / "login_steps.rb"
    target.parent.mkdir(parents=True)
    target.write_text("# frozen_string_literal: true\n\n", encoding="utf-8")

    profile = infer_lint_profile(str(tmp_path), "ruby", target_file=str(target))

    assert profile.has_lint is True
    assert "rubocop" in profile.tools
    assert profile.rules["Layout/LineLength.Max"] == 80
    assert profile.rules["Metrics/BlockLength.Max"] == 25
    assert profile.rules["Style/FrozenStringLiteralComment.Enabled"] is True
    assert "LineLength" in profile.to_prompt_block()
    assert "Metrics/BlockLength" in profile.to_prompt_block()
    assert "step block <= 25" in profile.to_prompt_block()
    assert "<= 80" in profile.to_prompt_block()
    assert "Lint/UselessAssignment" in profile.to_prompt_block()


def test_infer_node_lint_profile_reads_prettier_print_width(tmp_path):
    (tmp_path / "package.json").write_text(
        '{"scripts":{"lint":"eslint ."},"devDependencies":{"eslint":"1.0.0","prettier":"1.0.0"}}',
        encoding="utf-8",
    )
    (tmp_path / ".prettierrc").write_text('{"printWidth": 100}', encoding="utf-8")

    profile = infer_lint_profile(str(tmp_path), "typescript")

    assert "eslint" in profile.tools
    assert "prettier" in profile.tools
    assert profile.rules["printWidth"] == 100


def test_ruby_lint_profile_assumes_conservative_default_when_no_rubocop_config(tmp_path):
    # rubocop presente (Gemfile) mas SEM .rubocop.yml → ainda entrega um limite CONCRETO
    # (default conservador 80), pra orientar geração/correção com/sem config.
    (tmp_path / "Gemfile").write_text("gem 'rubocop'\n", encoding="utf-8")

    profile = infer_lint_profile(str(tmp_path), "ruby")

    assert "rubocop" in profile.tools
    assert profile.rules["Layout/LineLength.Max"] == 80
    assert profile.rules["Metrics/BlockLength.Max"] == 25
    block = profile.to_prompt_block()
    assert "<= 80" in block
    assert "step block <= 25" in block
    assert "HARD LIMIT" in block
    # A dica de heredoc para JS longo (sinergia com a máscara de contaminação) está presente.
    assert "heredoc" in block.lower()
    assert "<<~JS" in block
    assert "rescue StandardError" in block
    assert "Lint/UselessAssignment" in block
