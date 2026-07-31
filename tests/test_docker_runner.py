import shlex
import subprocess
import sys

from src.core.docker_runner import RAG_REDIS_CONTAINER_NAME, docker_snapshot_cleanup, run_docker
from src.utils.cucumber_parser import tests_passed as cucumber_tests_passed


def test_run_docker_propagates_exit_code_one_without_cucumber_summary(tmp_path):
    script = "import sys; print('custom runner stopped'); sys.exit(1)"
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}"

    result = run_docker([command], cwd=str(tmp_path), timeout=5)

    assert result["returncode"] == 1
    assert "custom runner stopped" in result["full_log"]
    assert cucumber_tests_passed(result) is False


def test_docker_snapshot_cleanup_removes_non_preserved_containers(monkeypatch):
    monkeypatch.delenv("PRESERVE_DOCKER_CONTAINERS", raising=False)
    calls = []

    def fake_run(command, capture_output, text, check):
        calls.append(command)
        if command[:3] == ["docker", "ps", "-a"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout=(
                    f"redis_id\t{RAG_REDIS_CONTAINER_NAME}\trunning\n"
                    "app_id\tsnapshot-app\trunning\n"
                    "db_id\tsnapshot-db\texited\n"
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = docker_snapshot_cleanup()

    assert result["success"] is True
    assert result["preserved_containers"] == [RAG_REDIS_CONTAINER_NAME]
    assert result["removed_containers"] == ["snapshot-app (running)", "snapshot-db (exited)"]
    assert ["docker", "rm", "-f", "redis_id"] not in calls
    assert ["docker", "rm", "-f", "app_id"] in calls
    assert ["docker", "rm", "-f", "db_id"] in calls
    assert ["docker", "network", "prune", "-f"] in calls
    assert ["docker", "image", "prune", "-f", "-a"] in calls
    assert ["docker", "volume", "prune", "-f"] in calls
    assert ["docker", "builder", "prune", "-f"] in calls


def test_docker_snapshot_cleanup_surfaces_container_removal_failure(monkeypatch):
    monkeypatch.delenv("PRESERVE_DOCKER_CONTAINERS", raising=False)

    def fake_run(command, capture_output, text, check):
        if command[:3] == ["docker", "ps", "-a"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout=f"redis_id\t{RAG_REDIS_CONTAINER_NAME}\trunning\nbad_id\tbroken-app\trunning\n",
                stderr="",
            )
        if command == ["docker", "rm", "-f", "bad_id"]:
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="cannot remove")
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = docker_snapshot_cleanup()

    assert result["success"] is False
    assert result["return_code"] == 1
    assert result["removed_containers"] == []
    assert "cannot remove" in result["stderr_tail"]
