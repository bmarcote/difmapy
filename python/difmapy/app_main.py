"""Support for difmapy.app, the macOS application: the ``difmapy`` command it offers to install for the Terminal.

The app itself is a SwiftUI program (``packaging/macos/app/``) whose Python side is `difmapy.macapp`. If the ``difmapy`` command is not there when it is opened, it asks (`command_offer_pending`, `answer_command_offer`) whether to install it: a link in ``/usr/local/bin`` to ``Contents/Resources/bin/difmapy`` inside the app, which starts the usual IPython session with the app's own Python. Told no, that app does not ask again; its Settings window (or ``difmapy.app_main.install_command()``) does it later.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path

__all__ = ["install_command", "command_installed", "command_target", "command_problem", "command_replaces",
           "command_offer_pending", "answer_command_offer", "COMMAND_LINK"]

#: Where the Terminal command is linked: on the default PATH of every macOS shell.
COMMAND_LINK = Path("/usr/local/bin/difmapy")


def _bundle():
    """The .app the code runs from, or None outside one."""
    app = os.environ.get("DIFMAPY_APP_BUNDLE")
    return Path(app) if app else None


def _settings_path() -> Path:
    return Path.home() / "Library" / "Application Support" / "difmapy" / "app.json"


def _settings() -> dict:
    try:
        return json.loads(_settings_path().read_text())
    except (OSError, ValueError):
        return {}


def _save_settings(data):
    path = _settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))


def command_target(bundle=None) -> Path | None:
    """The command script inside the app bundle that the Terminal link points to."""
    bundle = bundle or _bundle()
    return None if bundle is None else Path(bundle) / "Contents" / "Resources" / "bin" / "difmapy"


def command_problem(bundle=None) -> str | None:
    """Why the command cannot be installed by this app, or None if it can. An app opened from its disk image, or that macOS runs from a temporary copy because it is still where it was downloaded to, is on a read-only volume that goes away: a link into it would be left pointing nowhere."""
    target = command_target(bundle)
    if target is None or not target.exists():
        return "this is not running from difmapy.app"
    if os.statvfs(target).f_flag & os.ST_RDONLY:
        return "the app is running from its disk image or from a temporary copy; move it to the Applications folder first"
    return None


def command_installed(bundle=None) -> bool:
    """True if `COMMAND_LINK` already points into this app."""
    target = command_target(bundle)
    try:
        return target is not None and COMMAND_LINK.resolve() == target.resolve()
    except OSError:
        return False


def command_replaces(bundle=None) -> str | None:
    """What `COMMAND_LINK` runs now if that is something else than this app, which installing the command would replace: another copy of the app, or a difmapy installed with pip. None if there is nothing (or a link to nothing)."""
    if command_installed(bundle) or not COMMAND_LINK.exists():
        return None
    return str(COMMAND_LINK.resolve())


def install_command(bundle=None) -> tuple[bool, str]:
    """Link ``/usr/local/bin/difmapy`` to the app's command, in place of whatever is there, asking for an administrator password if the folder needs one.

    Returns
    -------
    (bool, str)
        Whether it worked, and a message saying what happened.
    """
    problem = command_problem(bundle)
    if problem:
        return False, problem
    target, link = command_target(bundle), COMMAND_LINK
    try:
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target)
        return True, f"installed: {link} -> {target}"
    except OSError:
        pass
    # /usr/local/bin is root's on a fresh Mac: ask macOS for the password.
    cmd = (f"mkdir -p {shlex.quote(str(link.parent))} && "
           f"ln -sfn {shlex.quote(str(target))} {shlex.quote(str(link))}")
    quoted = cmd.replace("\\", "\\\\").replace('"', '\\"')
    script = f'do shell script "{quoted}" with administrator privileges'
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    if r.returncode == 0:
        return True, f"installed: {link} -> {target}"
    return False, (r.stderr.strip() or "cancelled")


def command_offer_pending(bundle=None) -> bool:
    """True when the app should ask whether to install the Terminal command: it can, the command is not there yet, and this app was never told no."""
    return (command_problem(bundle) is None and not command_installed(bundle)
            and str(bundle or _bundle()) not in _settings().get("command_declined", []))


def answer_command_offer(install: bool, bundle=None) -> tuple[bool, str]:
    """Take the answer to the question of the first launch: install the command, or note that it is not wanted, so that this app does not ask again. An installation that did not work out (the password was not given) is asked about again at the next launch.

    Returns
    -------
    (bool, str)
        Whether the command was installed, and a message saying what happened.
    """
    if install:
        return install_command(bundle)
    settings = _settings()
    app = str(bundle or _bundle())
    settings["command_declined"] = sorted({*settings.get("command_declined", []), app})
    _save_settings(settings)
    return False, "not installed; the app's Settings do it later"
