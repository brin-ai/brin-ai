from src.core.prompt_context import (
    feature_uses_http,
    format_repo_semantic_block,
    system_code_families,
    system_code_matches_target,
)


def test_system_code_families_uses_real_extension():
    files = [{"path": "a.js"}, {"path": "b.rb"}, {"path": "c.html"}]
    # .html não mapeia para família; .js -> nodejs, .rb -> ruby
    assert system_code_families(files) == {"nodejs", "ruby"}


def test_system_code_matches_target_false_for_js_sut_under_ruby():
    # SUT web (JS/HTML) sob teste Ruby: NÃO listar símbolos de API JS como chamáveis.
    sut = [
        {"path": "src/store.js", "content": "export const add = () => {}"},
        {"path": "index.html", "content": "<x>"},
    ]
    assert system_code_matches_target(sut, "ruby") is False


def test_system_code_matches_target_true_for_same_family():
    assert system_code_matches_target([{"path": "a.ts"}], "javascript") is True
    assert system_code_matches_target([{"path": "a.js"}], "typescript") is True
    assert system_code_matches_target([{"path": "a.rb"}], "ruby") is True
    assert system_code_matches_target([{"path": "A.java"}], "java") is True


def test_system_code_matches_target_true_when_no_family_inferable():
    # Só HTML/CSS ou lista vazia → família não inferível → não bloqueia (True).
    assert system_code_matches_target([{"path": "index.html"}], "ruby") is True
    assert system_code_matches_target([], "ruby") is True


def test_feature_uses_http_true_for_api_feature():
    assert feature_uses_http("Then the response status code should be 200") is True
    assert feature_uses_http('When I send a "POST" request to "/todos"') is True


def test_feature_uses_http_false_for_ui_feature():
    ui = (
        "Feature: Todo\n Scenario: dbl click\n"
        "  When I double click on the item\n  Then I should see \"buy milk\""
    )
    assert feature_uses_http(ui) is False


def test_format_repo_semantic_block_labels_authoritative_and_fences_real_ext():
    results = [
        {"file": "features/support/world.rb", "start": 1, "end": 10, "score": 0.71,
         "snippet": "def visit_page\n  visit('/')\nend"},
        {"file": "src/store.js", "start": 5, "end": 8, "score": 0.66,
         "snippet": "export const addTodo = () => {}"},
    ]
    block = format_repo_semantic_block(results)
    assert "AUTORITATIVA" in block
    assert "features/support/world.rb:1-10" in block
    assert "```rb" in block   # cerca pela extensão REAL do arquivo
    assert "```js" in block


def test_format_repo_semantic_block_empty_when_no_results():
    assert format_repo_semantic_block([]) == ""
    assert format_repo_semantic_block(None) == ""


def test_format_repo_semantic_block_respects_max_chars():
    results = [
        {"file": f"f{i}.rb", "start": 1, "end": 2, "score": 0.6, "snippet": "x" * 500}
        for i in range(10)
    ]
    block = format_repo_semantic_block(results, max_chars=1200)
    # inclui ao menos 1, mas para bem antes de despejar os 10
    assert "AUTORITATIVA" in block
    assert 0 < block.count("## f") < 10
