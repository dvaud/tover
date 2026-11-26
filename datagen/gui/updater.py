"""Self-update for the GUI: pull the latest version from GitHub and restart the app.

Works when this folder is a git clone (``gh repo clone``, ``git clone`` or GitHub Desktop). A copy downloaded as a
ZIP has no git history, so it cannot update itself; the GUI says so and explains what to do instead.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Files whose change means the installed packages must be refreshed too.
DEPENDENCY_FILES = ("datagen/pyproject.toml", "datagen/uv.lock", "pyproject.toml", "uv.lock")
SYNC_ARGS = ["sync", "--extra", "ml", "--extra", "gui"]


@dataclass
class Status:
    """What the update check found. ``state`` is one of: up_to_date, behind, no_git, error."""

    state: str
    message: str = ""
    behind: int = 0
    current: str = ""


def _git(*args: str, timeout: float = 30) -> subprocess.CompletedProcess[str]:
    # Never sit waiting for a password prompt nobody can see: fail instead and say why.
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(
        ["git", *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env=env,
    )


def _short_error(proc: subprocess.CompletedProcess[str]) -> str:
    text = (proc.stderr or proc.stdout or "").strip()
    return text.splitlines()[-1] if text else f"git exited with code {proc.returncode}"


def current_version() -> str:
    """A short description of the installed version, e.g. ``a1b2c3d · 2026-11-26``, or "" without git."""
    if shutil.which("git") is None:
        return ""
    try:
        proc = _git("log", "-1", "--format=%h · %cs", timeout=5)
    except (OSError, subprocess.SubprocessError):
        return ""
    return proc.stdout.strip() if proc.returncode == 0 else ""


def check() -> Status:
    """Fetch from GitHub and report how many new changes are waiting. Never raises."""
    if shutil.which("git") is None:
        return Status("no_git", "Git is not installed, so this copy cannot update itself.")
    try:
        inside = _git("rev-parse", "--is-inside-work-tree", timeout=5)
        if inside.returncode != 0:
            return Status(
                "no_git", "This copy was not downloaded with git (for example, it came from a ZIP)."
            )
        upstream = _git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}", timeout=5)
        if upstream.returncode != 0:
            return Status(
                "error", "This branch does not follow a branch on GitHub, so there is nothing to pull."
            )
        fetch = _git("fetch", "--quiet", timeout=60)
        if fetch.returncode != 0:
            return Status("error", f"Could not reach GitHub: {_short_error(fetch)}")
        count = _git("rev-list", "--count", "HEAD..@{u}", timeout=5)
        behind = int(count.stdout.strip() or 0) if count.returncode == 0 else 0
    except subprocess.TimeoutExpired:
        return Status(
            "error", "GitHub took too long to answer. Check your internet connection and try again."
        )
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return Status("error", f"Could not check for updates: {exc}")
    version = current_version()
    if behind:
        return Status(
            "behind", f"{behind} new change{'s' if behind != 1 else ''} available.", behind, version
        )
    return Status("up_to_date", "You have the latest version.", 0, version)


def _find_uv() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    home = Path.home()
    for candidate in (home / ".local/bin/uv", home / ".cargo/bin/uv", home / ".local/bin/uv.exe"):
        if candidate.exists():
            return str(candidate)
    return None


def apply() -> tuple[bool, str]:
    """Pull the latest version and refresh packages if needed. Returns ``(ok, message)``. Never raises."""
    try:
        before = _git("rev-parse", "HEAD", timeout=5).stdout.strip()
        pull = _git("pull", "--ff-only", "--quiet", timeout=120)
        if pull.returncode != 0:
            err = _short_error(pull)
            full = f"{pull.stderr}\n{pull.stdout}"
            if "local changes" in full or "overwritten" in full:
                return False, (
                    "You have edited files that the update would change. Save your work under a new name "
                    f"(or ask for help), then try again. Git said: {err}"
                )
            if "Not possible to fast-forward" in full or "diverg" in full:
                return (
                    False,
                    f"Your copy has its own commits that GitHub does not have, so it cannot update automatically. Git said: {err}",
                )
            return False, f"The update failed: {err}"
        changed = _git("diff", "--name-only", before, "HEAD", timeout=10).stdout.split()
    except subprocess.TimeoutExpired:
        return False, "GitHub took too long to answer. Check your internet connection and try again."
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"The update failed: {exc}"

    if any(path in DEPENDENCY_FILES for path in changed):
        uv = _find_uv()
        if uv is None:
            return (
                True,
                "Updated. New packages are needed: close this window and start the app again with the start file.",
            )
        try:
            sync = subprocess.run(
                [uv, *SYNC_ARGS], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=600, check=False
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return (
                True,
                f"Updated, but installing new packages failed ({exc}). Start the app again with the start file.",
            )
        if sync.returncode != 0:
            return True, (
                "Updated, but installing new packages failed. Close the app and start it again with the start file. "
                f"uv said: {_short_error(sync)}"
            )
    return True, "Updated to the latest version. Restarting…"


def restart_soon(delay: float = 1.5) -> None:
    """Restart this Streamlit server in place, after the current page has had time to show its message.

    The browser tab reconnects by itself once the new server is up.
    """

    try:
        from streamlit import config

        port = str(config.get_option("server.port"))
    except Exception:  # noqa: BLE001 - fall back to Streamlit's default port
        port = "8501"
    app = str(PROJECT_ROOT / "gui" / "app.py")
    # Headless: the browser tab is already open and reconnects on its own, so don't open a second one.
    argv = [sys.executable, "-m", "streamlit", "run", app, "--server.port", port, "--server.headless", "true"]

    def _restart() -> None:
        os.chdir(PROJECT_ROOT)
        os.execv(sys.executable, argv)

    timer = threading.Timer(delay, _restart)
    timer.daemon = True
    timer.start()
