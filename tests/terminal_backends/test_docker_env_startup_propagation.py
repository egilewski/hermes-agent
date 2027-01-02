"""Docker ``docker_env`` values stay out of failed startup diagnostics."""

import json
import logging
import subprocess

import pytest

from terminal_backends import docker as docker_env
from tools.terminal_tool import terminal_tool


ENV_NAME = "HERMES_SYNTHETIC_DOCKER_ENV"
ENV_VALUE = "synthetic-docker-env-value-57371"


def _called_process_error(cmd):
    return subprocess.CalledProcessError(125, cmd, stderr="synthetic daemon failure")


def _timeout_expired(cmd):
    return subprocess.TimeoutExpired(cmd, 120)


@pytest.fixture
def failed_docker_start(monkeypatch, tmp_path, caplog, failure_factory):
    """Record the Docker client call and fail only the fresh container start."""
    monkeypatch.setattr(docker_env, "_cgroup_limits_ok", True)
    docker_runs = []
    failures = []

    def run(cmd, **kwargs):
        argv = list(cmd)
        if len(argv) >= 2 and argv[1] == "run":
            docker_runs.append((argv, kwargs))
            error = failure_factory(cmd)
            failures.append(error)
            raise error
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_DOCKER_ENV", json.dumps({ENV_NAME: ENV_VALUE}))
    monkeypatch.setenv("TERMINAL_DOCKER_FORWARD_ENV", "[]")
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", "[]")
    monkeypatch.setenv("TERMINAL_DOCKER_EXTRA_ARGS", "[]")
    monkeypatch.setenv("TERMINAL_DOCKER_PERSIST_ACROSS_PROCESSES", "false")
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setattr(docker_env.subprocess, "run", run)
    caplog.set_level(logging.DEBUG)
    return docker_runs, failures


@pytest.mark.parametrize(
    "failure_factory",
    [_called_process_error, _timeout_expired],
    ids=["called-process-error", "timeout-expired"],
)
def test_docker_env_failed_start_propagates_name_only_command(
    failed_docker_start, caplog, failure_factory,
):
    docker_runs, failures = failed_docker_start

    tool_output = terminal_tool("true", task_id="docker-env-startup-propagation")
    result = json.loads(tool_output)

    assert result["status"] == "error"
    assert "traceback" in result
    assert failures, "the synthetic Docker startup failure should propagate"

    assert len(docker_runs) == 1
    start_cmd, start_kwargs = docker_runs[0]
    assert isinstance(start_cmd, list)
    assert any(start_cmd[index:index + 2] == ["-e", ENV_NAME] for index in range(len(start_cmd) - 1))
    assert all(ENV_VALUE not in arg for arg in start_cmd)

    client_env = start_kwargs.get("env")
    assert client_env[ENV_NAME] == ENV_VALUE

    failure = failures[0]
    assert isinstance(failure.cmd, list)
    assert failure.cmd == start_cmd
    assert ENV_VALUE not in str(failure)
    assert ENV_VALUE not in caplog.text
    assert ENV_VALUE not in tool_output
    assert repr(start_cmd) in result["traceback"]
    assert type(failure).__name__ in result["traceback"]
    assert ENV_NAME in result["error"] and ENV_NAME in result["traceback"]
