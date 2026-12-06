"""run_project_command and run_recon accept only allowlisted arguments."""
import subprocess

import pytest

from osiris import config, tools


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ALLOWED_DIRS", [tmp_path])
    (tmp_path / "proj" / "tests").mkdir(parents=True)
    return tmp_path / "proj"


@pytest.fixture
def ran(monkeypatch):
    calls = []
    monkeypatch.setattr(tools.subprocess, "run",
                        lambda argv, **kw: (calls.append(argv), subprocess.CompletedProcess(argv, 0, "ok", ""))[1])
    return calls


@pytest.mark.parametrize("args", [
    ["--junitxml=/home/user/.bashrc"],        # overwrites any file
    ["--basetemp=/home/user/Documents"],      # deleted by pytest
    ["-p", "evil_plugin"],                    # loads a module
    ["-c", "/etc/hosts"],
    ["../../outside"],
    ["-k"],                                   # flag without its value
])
def test_dangerous_pytest_arguments_are_refused(project, ran, args):
    out = tools._run_project_command("proj", "pytest", args)
    assert out.startswith("error:") and ran == []


@pytest.mark.parametrize("command,args", [
    ("ruff", ["--output-file=/home/user/.bashrc"]),
    ("mypy", ["--install-types"]),
    ("npm-test", ["--", "anything"]),
])
def test_other_commands_refuse_flags(project, ran, command, args):
    assert tools._run_project_command("proj", command, args).startswith("error:") and ran == []


@pytest.mark.parametrize("args", [
    [], ["-q"], ["-x", "-k", "test_auth"], ["--maxfail=2"], ["tests/test_api.py::test_login", "-v"], ["-m", "slow"],
])
def test_normal_pytest_arguments_still_work(project, ran, args):
    out = tools._run_project_command("proj", "pytest", args)
    assert not out.startswith("error:"), out
    assert ran == [["pytest", *args]]


def test_recon_refuses_extra_targets_smuggled_in_flags(monkeypatch, ran):
    monkeypatch.setattr(config, "AUTHORIZED_TARGETS", "")
    for tool, flags in (("nmap", ["-sV", "scanme.nmap.org"]), ("curl", ["-s", "example.com"]),
                        ("ping", ["8.8.8.8"]), ("nmap", ["-p", "scanme.nmap.org"]), ("dig", ["evil.example"])):
        assert tools._run_recon(tool, "127.0.0.1", flags).startswith("error:"), (tool, flags)
    assert ran == []


def test_recon_values_after_value_flags_still_work(monkeypatch, ran):
    monkeypatch.setattr(config, "AUTHORIZED_TARGETS", "")
    for tool, flags in (("nmap", ["-sV", "-p", "22,80,443"]), ("nmap", ["--top-ports", "100"]),
                        ("ping", ["-c", "4"]), ("dig", ["MX", "+short"])):
        assert not tools._run_recon(tool, "127.0.0.1", flags).startswith("error:"), (tool, flags)
    assert ran[0] == ["nmap", "-sV", "-p", "22,80,443", "127.0.0.1"]
