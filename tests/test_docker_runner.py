import shlex
import sys

from src.core.docker_runner import run_docker
from src.utils.cucumber_parser import tests_passed as cucumber_tests_passed


def test_run_docker_propagates_exit_code_one_without_cucumber_summary(tmp_path):
    script = "import sys; print('custom runner stopped'); sys.exit(1)"
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}"

    result = run_docker([command], cwd=str(tmp_path), timeout=5)

    assert result["returncode"] == 1
    assert "custom runner stopped" in result["full_log"]
    assert cucumber_tests_passed(result) is False
