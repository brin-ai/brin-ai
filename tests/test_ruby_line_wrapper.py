from src.core.ruby_line_wrapper import wrap_long_ruby_lines


def _all_within(code, limit):
    return all(len(l) <= limit for l in code.splitlines())


def test_wraps_method_call_with_args_over_limit():
    # O caso real do log: have_css(seletor, wait: ...) estourando 80.
    line = "  expect(page).to have_css('input.new-todo', wait: Capybara.default_max_wait_time)"
    assert len(line) > 80
    out, n = wrap_long_ruby_lines(line + "\n", max_len=80)

    assert n == 1
    assert _all_within(out, 80)                     # tratativa GARANTIDA: tudo <= 80
    assert "have_css('input.new-todo'," in out      # quebrou na vírgula de topo
    assert "wait: Capybara.default_max_wait_time)" in out


def test_does_not_wrap_single_long_string_outside_execute_script():
    # String literal única longa fora de execute_script não tem reescrita
    # comportamentalmente óbvia, então fica intacta.
    line = (
        "  message = "
        "'arguments[0].dispatchEvent(new Event(\"input\", { bubbles: true })); extra'"
    )
    assert len(line) > 80
    out, n = wrap_long_ruby_lines(line + "\n", max_len=80)

    assert n == 0
    assert out == line + "\n"                        # inalterado


def test_wraps_long_execute_script_string_argument_as_heredoc():
    code = (
        "When('removing focus saves the item') do\n"
        "  page.execute_script(\n"
        "    'arguments[0].focus(); arguments[0].value = arguments[1]; arguments[0].dispatchEvent(new Event(\"input\", { bubbles: true }));',\n"
        "    find('#item')\n"
        "  )\n"
        "end\n"
    )
    out, n = wrap_long_ruby_lines(code, max_len=80)

    assert n == 1
    assert _all_within(out, 80)
    assert "<<~'JS'," in out
    assert "arguments[0].focus();" in out
    assert "arguments[0].value = arguments[1];" in out
    assert 'arguments[0].dispatchEvent(new Event("input", { bubbles: true }));' in out
    assert "    JS\n    find('#item')" in out


def test_wraps_long_execute_script_inline_if_string_as_multiline_heredoc():
    code = (
        "When 'I click on the page footer' do\n"
        "  page.execute_script(\n"
        "    'if (document.activeElement && document.activeElement.blur) { document.activeElement.blur(); }'\n"
        "  )\n"
        "end\n"
    )
    out, n = wrap_long_ruby_lines(code, max_len=80)

    assert n == 1
    assert _all_within(out, 80)
    assert "<<~'JS'" in out
    assert "if (document.activeElement && document.activeElement.blur) {" in out
    assert "document.activeElement.blur();" in out
    assert "    JS\n  )" in out


def test_wraps_inline_execute_script_if_string_as_multiline_heredoc():
    line = (
        "  page.execute_script('if (document.activeElement && document.activeElement.blur) "
        "{ document.activeElement.blur(); }')"
    )
    out, n = wrap_long_ruby_lines(line + "\n", max_len=80)

    assert n == 1
    assert _all_within(out, 80)
    assert "  page.execute_script(<<~'JS')\n" in out
    assert "    if (document.activeElement && document.activeElement.blur) {\n" in out
    assert "      document.activeElement.blur();\n" in out
    assert "  JS\n" in out


def test_wraps_inline_execute_script_with_ruby_interpolation():
    line = (
        '    page.execute_script("var el = document.querySelector('
        "'ul.todo-list > li.editing input.edit'); if (el) { el.focus(); "
        "el.value = #{text.inspect}; el.dispatchEvent(new Event('input', "
        '{ bubbles: true })); }")'
    )
    assert len(line) > 80
    out, n = wrap_long_ruby_lines(line + "\n", max_len=80)

    assert n == 1
    assert _all_within(out, 80)
    assert "    page.execute_script(<<~JS)\n" in out
    assert "      el.value = #{text.inspect};\n" in out
    assert "      el.dispatchEvent(new Event('input', { bubbles: true }));\n" in out
    assert "    JS\n" in out


def test_wraps_multiline_execute_script_arg_with_ruby_interpolation():
    code = (
        "When('I enter text in the edit form') do\n"
        "  page.execute_script(\n"
        '    "var el = document.querySelector('
        "'ul.todo-list > li.editing input.edit'); if (el) { el.focus(); "
        "el.value = #{text.inspect}; el.dispatchEvent(new Event('input', "
        '{ bubbles: true })); }"\n'
        "  )\n"
        "end\n"
    )
    out, n = wrap_long_ruby_lines(code, max_len=80)

    assert n == 1
    assert _all_within(out, 80)
    assert "    <<~JS\n" in out
    assert "      el.value = #{text.inspect};\n" in out
    assert "    JS\n  )" in out


def test_wraps_long_command_ternary_argument():
    line = (
        "  visit ENV['TODOMVC_TEST_APP_URL'].to_s.strip.empty? ? '/' : "
        "ENV['TODOMVC_TEST_APP_URL']"
    )
    assert len(line) == 89
    out, n = wrap_long_ruby_lines(line + "\n", max_len=80)

    assert n == 1
    assert _all_within(out, 80)
    assert "  visit(\n" in out
    assert "    if ENV['TODOMVC_TEST_APP_URL'].to_s.strip.empty?\n" in out
    assert "      '/'\n" in out
    assert "    else\n" in out
    assert "      ENV['TODOMVC_TEST_APP_URL']\n" in out
    assert "    end\n" in out
    assert "  )\n" in out


def test_never_touches_heredoc_body_even_if_long():
    # JS dentro de heredoc tem vírgulas/parênteses; quebrar como Ruby corromperia.
    body = "    document.querySelectorAll('.todo-item').forEach(function (el) { el.parentNode.removeChild(el); });"
    assert len(body) > 80
    code = "  page.execute_script(<<~JS)\n" + body + "\n  JS\nend\n"
    out, n = wrap_long_ruby_lines(code, max_len=80)

    assert n == 0
    assert body in out                               # corpo do heredoc intacto
    assert out == code


def test_commas_inside_strings_are_not_break_points():
    # A vírgula real é só depois de :field; as vírgulas dentro da string são ignoradas.
    line = "  page.fill_in(:field, with: 'a, b, c value')"
    if len(line) <= 80:
        line = "  page.fill_in(:the_field_name, with: 'alpha, beta, gamma, delta value here!')"
    out, n = wrap_long_ruby_lines(line + "\n", max_len=80)
    # Se quebrou, foi só na vírgula de topo e tudo cabe.
    if n == 1:
        assert _all_within(out, 80)
        assert "with: 'a, b, c value')" in out or "gamma, delta value here!')" in out


def test_short_lines_unchanged():
    code = "Given('x') do\n  visit('/')\nend\n"
    out, n = wrap_long_ruby_lines(code, max_len=80)
    assert n == 0
    assert out == code


def test_wraps_long_full_line_comment():
    # Os casos reais do log: comentários que o agente narrou passando de 80.
    line = "    # try a real user-like clear (select-all + backspace) to trigger native events"
    assert len(line) > 80
    out, n = wrap_long_ruby_lines(line + "\n", max_len=80)

    assert n == 1
    assert _all_within(out, 80)
    # continua tudo comentário e NENHUMA palavra some (texto reconstruído == original)
    assert all(l.strip().startswith("#") for l in out.splitlines() if l.strip())
    rejoined = " ".join(l.strip().lstrip("#").strip() for l in out.splitlines() if l.strip())
    assert rejoined == "try a real user-like clear (select-all + backspace) to trigger native events"


def test_does_not_wrap_rubocop_directive_comment():
    line = "# rubocop:disable Metrics/MethodLength, Metrics/AbcSize, Layout/LineLength, Style/Xyz"
    assert len(line) > 80
    out, n = wrap_long_ruby_lines(line + "\n", max_len=80)
    assert n == 0
    assert out == line + "\n"                        # diretiva precisa ficar em 1 linha


def test_does_not_touch_hash_line_inside_heredoc():
    # Linha começando com '#' DENTRO de um heredoc NÃO é comentário Ruby — não tocar.
    body = "# this heredoc content line starts with a hash and is intentionally over eighty cols!!"
    assert len(body) > 80
    code = "  x = <<~TXT\n" + body + "\n  TXT\nend\n"
    out, n = wrap_long_ruby_lines(code, max_len=80)
    assert n == 0
    assert body in out                               # conteúdo do heredoc intacto


def test_does_not_wrap_comment_with_unbreakable_long_word():
    line = "  # see https://example.com/a/really/long/url/that/cannot/be/split/across/lines/xxxxx"
    assert len(line) > 80
    out, n = wrap_long_ruby_lines(line + "\n", max_len=80)
    assert n == 0                                    # sem ponto de quebra seguro → intacto


def test_already_wrapped_output_is_stable():
    line = "  expect(page).to have_css('input.new-todo', wait: Capybara.default_max_wait_time)\n"
    once, _ = wrap_long_ruby_lines(line, max_len=80)
    twice, n2 = wrap_long_ruby_lines(once, max_len=80)
    assert n2 == 0                                   # idempotente após caber
    assert twice == once
