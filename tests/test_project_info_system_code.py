from src.core.project_info import read_system_code_files


def test_read_system_code_files_includes_paths_and_surface_signals():
    summary = read_system_code_files(
        [
            {
                "name": "ApiApp.ts",
                "path": "src/apps/apiApp/ApiApp.ts",
                "content": "\n".join(
                    [
                        "import { Server } from './server';",
                        "",
                        "export class ApiApp {",
                        "  async start(host: string, port: number) {",
                        "    return this.server.listen();",
                        "  }",
                        "",
                        "  get httpServer() {",
                        "    return this.server?.httpServer;",
                        "  }",
                        "}",
                        "",
                        "router.get('/books', booksController.listBooks);",
                    ]
                ),
            }
        ],
        ".ts",
        max_chars_per_file=240,
    )

    assert "### src/apps/apiApp/ApiApp.ts" in summary
    assert "Key surface:" in summary
    assert "src/apps/apiApp/ApiApp.ts :: export class ApiApp {" in summary
    assert "src/apps/apiApp/ApiApp.ts :: async start(host: string, port: number) {" in summary
    assert "src/apps/apiApp/ApiApp.ts :: get httpServer() {" in summary
    assert "src/apps/apiApp/ApiApp.ts :: router.get('/books', booksController.listBooks);" in summary


def test_read_system_code_files_fences_each_file_in_its_own_language():
    # Alvo Ruby (file_extension='.rb'), mas o SUT é JS/HTML: cada arquivo deve ser
    # cercado na SUA linguagem real, nunca rotulado como Ruby — rotular JS como ```ruby
    # induzia contaminação de linguagem no prompt (const/let/arrow "de topo").
    summary = read_system_code_files(
        [
            {"path": "src/store.js", "content": "export const add = () => {};"},
            {"path": "public/index.html", "content": "<input class='new-todo'>"},
            {"path": "features/support/env.rb", "content": "World(Module.new)"},
        ],
        ".rb",
        max_chars_per_file=4000,
    )

    assert "```javascript\nexport const add" in summary
    assert "```html\n<input" in summary
    assert "```ruby\nWorld(" in summary
    # Regressão: o JS NÃO pode aparecer cercado como ruby.
    assert "```ruby\nexport const" not in summary
