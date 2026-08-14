import shlex
import subprocess
import sys

from src.core import docker_runner
from src.core.docker_runner import RAG_REDIS_CONTAINER_NAME, docker_snapshot_cleanup, run_docker
from src.utils.cucumber_parser import tests_passed as cucumber_tests_passed


def test_run_docker_propagates_exit_code_one_without_cucumber_summary(tmp_path):
    script = "import sys; print('custom runner stopped'); sys.exit(1)"
    command = f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}"

    result = run_docker([command], cwd=str(tmp_path), timeout=5)

    assert result["returncode"] == 1
    assert "custom runner stopped" in result["full_log"]
    assert cucumber_tests_passed(result) is False


def test_run_docker_waits_and_retries_docker_hub_pull_rate_limit(monkeypatch, tmp_path):
    calls = []
    sleeps = []
    rate_limit_error = """
Error response from daemon: toomanyrequests: You have reached your unauthenticated pull rate limit. https://www.docker.com/increase-rate-limit
ratelimit-limit: 100;w=21600
ratelimit-remaining: 0;w=21600
"""

    def fake_run(cmd, shell, cwd, capture_output, text, timeout, env):
        calls.append(cmd)
        if len(calls) == 1:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=rate_limit_error)
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="1 scenario (1 passed)\n1 step (1 passed)\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(docker_runner.time, "sleep", lambda seconds: sleeps.append(seconds))

    result = run_docker(["docker compose up"], cwd=str(tmp_path), timeout=5)

    assert calls == ["docker compose up", "docker compose up"]
    assert sleeps == [21600]
    assert result["returncode"] == 0
    assert "1 scenario (1 passed)" in result["full_log"]


def test_run_docker_uses_retry_after_for_docker_hub_pull_rate_limit(monkeypatch, tmp_path):
    calls = []
    sleeps = []
    rate_limit_error = """
Error response from daemon: toomanyrequests: You have reached your pull rate limit. You may increase the limit by authenticating and upgrading: https://www.docker.com/increase-rate-limits
Retry-After: 42
"""

    def fake_run(cmd, shell, cwd, capture_output, text, timeout, env):
        calls.append(cmd)
        if len(calls) == 1:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=rate_limit_error)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(docker_runner.time, "sleep", lambda seconds: sleeps.append(seconds))

    result = run_docker(["docker pull node:22"], cwd=str(tmp_path), timeout=5)

    assert calls == ["docker pull node:22", "docker pull node:22"]
    assert sleeps == [42]
    assert result["returncode"] == 0


def test_run_docker_does_not_wait_for_generic_too_many_requests(monkeypatch, tmp_path):
    calls = []

    def fake_run(cmd, shell, cwd, capture_output, text, timeout, env):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="429 Too Many Requests")

    def fail_sleep(seconds):
        raise AssertionError(f"sleep inesperado: {seconds}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(docker_runner.time, "sleep", fail_sleep)

    result = run_docker(["docker compose up"], cwd=str(tmp_path), timeout=5)

    assert calls == ["docker compose up"]
    assert result["returncode"] == 1
    assert "429 Too Many Requests" in result["full_log"]


def test_tests_passed_trusts_green_cucumber_summary_over_aux_container_shutdown():
    log = """
tests-1 | 1 scenario (1 passed, 0 failed)
tests-1 | 8 steps (8 passed, 0 failed)
web-1   | worker process 54 exited with code 0
selenium-1 exited with code 143
"""

    assert cucumber_tests_passed({"returncode": 0, "full_log": log}) is True


def test_tests_passed_trusts_green_cucumber_summary_over_compose_abort_rc():
    log = """
teswiz-api-tests | 1 Scenarios (1 passed)
teswiz-api-tests | 5 Steps (5 passed)
teswiz-api-tests | 0m1.269s
teswiz-api-tests |  INFO [main] (Runner.java:80) - Execution status: 0
teswiz-api-tests | BUILD SUCCESSFUL in 1m 31s
teswiz-api-tests exited with code 0
Aborting on container exit...
"""

    assert cucumber_tests_passed({"returncode": 1, "full_log": log}) is True


def test_tests_passed_rejects_positive_failed_or_undefined_counts():
    failed_log = "tests-1 | 1 scenario (0 passed, 1 failed)\ntests-1 | 2 steps (1 passed, 1 failed)"
    undefined_log = "tests-1 | 1 scenario (0 passed, 1 undefined)\ntests-1 | 2 steps (1 passed, 1 undefined)"

    assert cucumber_tests_passed({"returncode": 0, "full_log": failed_log}) is False
    assert cucumber_tests_passed({"returncode": 0, "full_log": undefined_log}) is False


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
