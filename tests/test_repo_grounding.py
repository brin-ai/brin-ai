"""Testes do repo grounding + guard de contaminação (repo_navigation/symbols/semantic).

Regra de ouro: SOMENTE o arquivo-alvo (ground truth) é ocultado. Outras step
definitions do repo permanecem acessíveis (contexto legítimo). O guard é
enforced pelo contexto INJETADO pelo pipeline — nunca por argumentos do LLM —
e é fail-closed (sem contexto → recusa).
"""

import json

import pytest

from src.agents import project_tools as pt


def _call(tool, **kwargs):
    """Invoca uma @tool da LangChain de forma robusta a variações de API."""
    if hasattr(tool, "invoke"):
        try:
            return tool.invoke(kwargs)
        except Exception:
            pass
    func = getattr(tool, "func", None) or getattr(tool, "_run", None)
    return func(**kwargs)


@pytest.fixture
def repo(tmp_path):
    """Cria um repo-alvo mínimo: código de sistema + step defs (alvo e irmã)."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "userService.ts").write_text(
        "export class UserService {\n"
        "  async login(user, pass) { return authenticateToken(user); }\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "routes.ts").write_text(
        "router.post('/login', loginHandler);\n"
        "router.get('/users', listUsers);\n",
        encoding="utf-8",
    )
    sd = tmp_path / "features" / "step_definitions"
    sd.mkdir(parents=True)
    # ALVO (ground truth) — deve ficar oculto
    target = sd / "login.steps.ts"
    target.write_text(
        "export class GroundTruthAnswer {}\n"
        "Given('the secret answer', () => { doNotLeak(); });\n",
        encoding="utf-8",
    )
    # step def IRMÃ — deve permanecer acessível (metodologia)
    (sd / "other.steps.ts").write_text(
        "Given('another scenario', () => { helperFromProject(); });\n",
        encoding="utf-8",
    )
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "junk.js").write_text("noise", encoding="utf-8")
    return tmp_path, target


@pytest.fixture(autouse=True)
def _clean_context():
    pt.clear_active_repo_context()
    yield
    pt.clear_active_repo_context()


def test_fail_closed_without_context(repo):
    # Sem contexto injetado, a navegação recusa (nunca fail-open).
    out = json.loads(_call(pt.repo_navigation_tool, action="list_dir", path=""))
    assert "error" in out


def test_target_file_is_denied(repo):
    root, target = repo
    pt.set_active_repo_context(repo_root=str(root), target_file=str(target))
    out = json.loads(_call(
        pt.repo_navigation_tool, action="read_file",
        path="features/step_definitions/login.steps.ts",
    ))
    assert "error" in out
    assert "ground truth" in out["error"]


def test_relative_target_file_is_denied(repo):
    # target_file relativo (resolvido contra a raiz do repo) também é ocultado.
    root, target = repo
    rel_target = "features/step_definitions/login.steps.ts"
    pt.set_active_repo_context(repo_root=str(root), target_file=rel_target)
    out = json.loads(_call(pt.repo_navigation_tool, action="read_file", path=rel_target))
    assert "error" in out
    assert "ground truth" in out["error"]


def test_system_file_is_readable(repo):
    root, target = repo
    pt.set_active_repo_context(repo_root=str(root), target_file=str(target))
    out = json.loads(_call(pt.repo_navigation_tool, action="read_file", path="src/userService.ts"))
    assert "content" in out
    assert "UserService" in out["content"]


def test_sibling_step_definition_is_readable(repo):
    # Metodologia: outras step defs podem ajudar — só o ALVO é proibido.
    root, target = repo
    pt.set_active_repo_context(repo_root=str(root), target_file=str(target))
    out = json.loads(_call(
        pt.repo_navigation_tool, action="read_file",
        path="features/step_definitions/other.steps.ts",
    ))
    assert "content" in out
    assert "another scenario" in out["content"]


def test_path_traversal_is_denied(repo):
    root, target = repo
    pt.set_active_repo_context(repo_root=str(root), target_file=str(target))
    out = json.loads(_call(pt.repo_navigation_tool, action="read_file", path="../../../etc/passwd"))
    assert "error" in out


def test_listing_hides_skip_dirs(repo):
    root, target = repo
    pt.set_active_repo_context(repo_root=str(root), target_file=str(target))
    out = json.loads(_call(pt.repo_navigation_tool, action="list_dir", path=""))
    names = [e["name"] for e in out.get("entries", [])]
    assert "node_modules/" not in names


def test_grep_finds_system_code_not_target(repo):
    root, target = repo
    pt.set_active_repo_context(repo_root=str(root), target_file=str(target))
    out = json.loads(_call(pt.repo_navigation_tool, action="grep", pattern="router\\.(get|post)"))
    files = {m["file"] for m in out.get("matches", [])}
    assert any("routes.ts" in f for f in files)
    assert not any("login.steps.ts" in f for f in files)  # alvo nunca aparece


def test_symbols_finds_defs_and_routes(repo):
    root, target = repo
    pt.set_active_repo_context(repo_root=str(root), target_file=str(target))
    out = json.loads(_call(pt.repo_symbols_tool, query="", kind=""))
    names = {s["name"] for s in out.get("symbols", [])}
    kinds = {s["kind"] for s in out.get("symbols", [])}
    assert "UserService" in names
    assert "route" in kinds


def test_symbols_excludes_ground_truth(repo):
    root, target = repo
    pt.set_active_repo_context(repo_root=str(root), target_file=str(target))
    out = json.loads(_call(pt.repo_symbols_tool, query="GroundTruthAnswer", kind=""))
    names = {s["name"] for s in out.get("symbols", [])}
    files = {s["file"] for s in out.get("symbols", [])}
    assert "GroundTruthAnswer" not in names
    assert not any("login.steps.ts" in f for f in files)


def test_skip_dir_in_ancestor_path_does_not_block_repo(tmp_path):
    # Regressão: repo_root cujo ANCESTRAL se chama 'build'/'target' (comum em
    # CI/Java) NÃO pode negar o repo inteiro — o guard checa partes RELATIVAS.
    root = tmp_path / "build" / "proj"
    (root / "src").mkdir(parents=True)
    (root / "src" / "svc.ts").write_text("export class Svc {}\n", encoding="utf-8")
    target = root / "features" / "step_definitions" / "x.steps.ts"
    target.parent.mkdir(parents=True)
    target.write_text("export class Ans {}\n", encoding="utf-8")
    pt.set_active_repo_context(repo_root=str(root), target_file=str(target))
    out = json.loads(_call(pt.repo_navigation_tool, action="read_file", path="src/svc.ts"))
    assert "content" in out and "Svc" in out["content"]
    # mas um dir 'build' DENTRO do repo continua oculto (parte relativa)
    (root / "build").mkdir()
    (root / "build" / "art.ts").write_text("x", encoding="utf-8")
    out2 = json.loads(_call(pt.repo_navigation_tool, action="read_file", path="build/art.ts"))
    assert "error" in out2
    pt.clear_active_repo_context()


def test_semantic_search_is_graceful(repo):
    # Com sentence-transformers → results; sem → erro amigável. Nunca crasha.
    root, target = repo
    pt.set_active_repo_context(repo_root=str(root), target_file=str(target))
    out = json.loads(_call(pt.repo_semantic_search_tool, query="where user login is authenticated", top_k=3))
    assert ("results" in out) or ("error" in out) or ("note" in out)
