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
