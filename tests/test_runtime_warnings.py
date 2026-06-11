import os
import subprocess
import sys
from pathlib import Path


def test_base_agent_import_suppresses_known_langgraph_warning():
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(repo_root) if not existing else f"{repo_root}{os.pathsep}{existing}"
    )

    proc = subprocess.run(
        [sys.executable, "-Wdefault", "-c", "import src.agents.base_agent"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert "allowed_objects" not in proc.stderr
