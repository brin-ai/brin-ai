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


def test_does_not_wrap_single_long_string_argument():
    # String literal única longa (execute_script) NÃO pode ser quebrada sem mudar
    # comportamento → deixa intacta (fica para o padrão heredoc/prompt).
    line = (
        "  page.execute_script("
        "'arguments[0].dispatchEvent(new Event(\"input\", { bubbles: true }));', edit)"
    )
    assert len(line) > 80
    out, n = wrap_long_ruby_lines(line + "\n", max_len=80)

    assert n == 0
    assert out == line + "\n"                        # inalterado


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
