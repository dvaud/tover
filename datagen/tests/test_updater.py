"""The GUI's one-click update: check and pull against a local stand-in for GitHub."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from gui import updater

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _run(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def _commit(repo: Path, name: str, text: str) -> None:
    (repo / name).write_text(text)
    _run(repo, "add", name)
    _run(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", f"edit {name}")


@pytest.fixture
def clones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A bare 'GitHub' repo, the user's clone (used by the updater) and a second clone that publishes changes."""
    remote = tmp_path / "remote.git"
    _run(tmp_path, "init", "-q", "--bare", "-b", "main", str(remote))
    publisher = tmp_path / "publisher"
    _run(tmp_path, "clone", "-q", str(remote), str(publisher))
    _run(publisher, "checkout", "-q", "-b", "main")
    _commit(publisher, "app.txt", "v1\n")
    _run(publisher, "push", "-q", "-u", "origin", "main")
    user = tmp_path / "user"
    _run(tmp_path, "clone", "-q", str(remote), str(user))
    monkeypatch.setattr(updater, "PROJECT_ROOT", user)
    return user, publisher


def test_up_to_date(clones: tuple[Path, Path]) -> None:
    status = updater.check()
    assert status.state == "up_to_date"
    assert status.current


def test_behind_then_apply(clones: tuple[Path, Path]) -> None:
    user, publisher = clones
    _commit(publisher, "app.txt", "v2\n")
    _commit(publisher, "other.txt", "x\n")
    _run(publisher, "push", "-q")

    status = updater.check()
    assert status.state == "behind"
    assert status.behind == 2

    ok, message = updater.apply()
    assert ok, message
    assert message.endswith("Restarting…")
    assert (user / "app.txt").read_text() == "v2\n"
    assert updater.check().state == "up_to_date"


def test_local_edits_block_update_with_friendly_message(clones: tuple[Path, Path]) -> None:
    user, publisher = clones
    _commit(publisher, "app.txt", "v2\n")
    _run(publisher, "push", "-q")
    (user / "app.txt").write_text("my own edit\n")

    assert updater.check().state == "behind"
    ok, message = updater.apply()
    assert not ok
    assert "edited files" in message
    assert (user / "app.txt").read_text() == "my own edit\n"  # nothing lost


def test_not_a_git_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(updater, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert updater.check().state == "no_git"
    assert updater.current_version() == ""
