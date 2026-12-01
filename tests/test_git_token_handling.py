"""The gh token must not end up in .git/config or in a command line."""
import subprocess

import pytest

from osiris import config, tools

TOKEN = "gho_FAKEtoken1234567890"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ALLOWED_DIRS", [tmp_path])
    r = tmp_path / "proj"
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    return r


def _git(r, *args):
    return subprocess.run(["git", "-C", str(r), *args], capture_output=True, text=True, check=True).stdout.strip()


def test_tokens_left_by_older_versions_are_scrubbed(repo):
    _git(repo, "remote", "add", "origin", f"https://{TOKEN}@github.com/me/proj.git")
    _git(repo, "config", "branch.main.remote", f"https://{TOKEN}@github.com/me/proj.git")
    tools._scrub_token_urls(repo)
    assert TOKEN not in (repo / ".git" / "config").read_text()
    assert _git(repo, "remote", "get-url", "origin") == "https://github.com/me/proj.git"
    assert _git(repo, "config", "branch.main.remote") == "origin"


def test_auth_header_is_visible_to_git_but_never_written(repo):
    env = tools._github_auth_env(TOKEN)
    header = subprocess.run(["git", "-C", str(repo), "config", "--get", "http.https://github.com/.extraheader"],
                            capture_output=True, text=True, env=env).stdout
    assert header.startswith("AUTHORIZATION: basic ")
    assert "extraheader" not in (repo / ".git" / "config").read_text()


def test_push_passes_the_token_only_through_the_environment(repo, monkeypatch):
    _git(repo, "remote", "add", "origin", "https://github.com/me/proj.git")
    calls = []
    real_run = subprocess.run

    def fake_run(argv, **kw):
        calls.append((argv, kw.get("env")))
        if argv[:2] == ["gh", "auth"]:
            return subprocess.CompletedProcess(argv, 0, TOKEN + "\n", "")
        if "push" in argv:
            return subprocess.CompletedProcess(argv, 0, "", "")
        return real_run(argv, **kw)

    monkeypatch.setattr(tools.subprocess, "run", fake_run)
    tools._git_push("proj")
    push_argv, push_env = next((a, e) for a, e in calls if "push" in a)
    assert push_argv[-3:] == ["-u", "origin", push_argv[-1]]
    assert all(TOKEN not in " ".join(a) for a, _ in calls)
    assert any(k.startswith("GIT_CONFIG_VALUE_") for k in push_env)
