"""difmapy.app's Python side: the Terminal command it installs on first open, and the window glass."""

import os
import re
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from difmapy import app_main


@pytest.fixture()
def bundle(tmp_path, monkeypatch):
    """A fake difmapy.app with its command script, and a link location we may write to."""
    app = tmp_path / "difmapy.app"
    cmd = app / "Contents" / "Resources" / "bin" / "difmapy"
    cmd.parent.mkdir(parents=True)
    cmd.write_text("#!/bin/sh\n")
    monkeypatch.setenv("DIFMAPY_APP_BUNDLE", str(app))
    monkeypatch.setattr(app_main, "COMMAND_LINK", tmp_path / "bin" / "difmapy")
    monkeypatch.setattr(app_main, "_settings_path", lambda: tmp_path / "settings" / "app.json")
    return app, cmd


def test_install_command_links_into_the_app(bundle):
    app, cmd = bundle
    assert not app_main.command_installed()
    ok, msg = app_main.install_command()
    assert ok, msg
    assert app_main.COMMAND_LINK.resolve() == cmd.resolve()
    assert app_main.command_installed()
    # Again (a moved app, an old link): replaced, not refused.
    ok, _ = app_main.install_command()
    assert ok


def test_install_command_outside_the_app(monkeypatch):
    monkeypatch.delenv("DIFMAPY_APP_BUNDLE", raising=False)
    ok, msg = app_main.install_command()
    assert not ok and "not running from difmapy.app" in msg


def test_a_no_is_not_asked_again(bundle, tmp_path):
    """The first launch asks (the app shows the question); told no, that app does not ask again - another one does."""
    app, cmd = bundle
    assert app_main.command_offer_pending()
    ok, msg = app_main.answer_command_offer(False)
    assert not ok and "Settings" in msg
    assert not app_main.command_offer_pending()
    assert not app_main.command_installed()
    other = tmp_path / "Applications" / "difmapy.app"
    (other / "Contents" / "Resources" / "bin").mkdir(parents=True)
    (other / "Contents" / "Resources" / "bin" / "difmapy").write_text("#!/bin/sh\n")
    assert app_main.command_offer_pending(other)


def test_an_installation_that_failed_is_asked_about_again(bundle, tmp_path, monkeypatch):
    """/usr/local/bin is root's: macOS asks for the password, through osascript, with the paths quoted for both of its languages. Given, the command is there; not given, the next launch asks again."""
    import shutil
    import subprocess

    app, cmd = bundle
    odd = tmp_path / 'my "own" apps' / "difmapy.app"
    shutil.copytree(app, odd)
    monkeypatch.setenv("DIFMAPY_APP_BUNDLE", str(odd))
    monkeypatch.setattr(app_main.Path, "symlink_to", lambda *_: (_ for _ in ()).throw(PermissionError()))
    scripts = []

    def osascript(cmd, **_kw):
        scripts.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, code, "", "User canceled." if code else "")

    monkeypatch.setattr(app_main.subprocess, "run", osascript)
    code = 1
    assert app_main.answer_command_offer(True) == (False, "User canceled.")
    assert app_main.command_offer_pending()
    code = 0
    assert app_main.answer_command_offer(True)[0]
    # What AppleScript hands to the shell, undone as it does it, makes the link.
    quoted = scripts[-1].partition('"')[2].rpartition('" with administrator privileges')[0]
    monkeypatch.undo()
    subprocess.run(["sh", "-c", quoted.replace('\\"', '"').replace("\\\\", "\\")], check=True)
    link = tmp_path / "bin" / "difmapy"
    assert link.resolve() == (odd / "Contents" / "Resources" / "bin" / "difmapy").resolve()


def test_no_link_into_a_disk_image(bundle, monkeypatch):
    """Opened from its disk image (or run from the copy macOS makes of a downloaded app) the app does not ask, nor link to what is about to go away; from Applications it asks."""
    import types

    monkeypatch.setattr(app_main.os, "statvfs", lambda _p: types.SimpleNamespace(f_flag=os.ST_RDONLY))
    assert not app_main.command_offer_pending()
    ok, msg = app_main.answer_command_offer(True)
    assert not ok and "Applications folder" in msg and not app_main.COMMAND_LINK.is_symlink()
    monkeypatch.undo()
    monkeypatch.setenv("DIFMAPY_APP_BUNDLE", str(bundle[0]))
    assert app_main.command_problem() is None


def test_what_the_command_would_replace(bundle, tmp_path):
    link = app_main.COMMAND_LINK
    assert app_main.command_replaces() is None
    link.parent.mkdir()
    link.symlink_to(tmp_path / "gone" / "difmapy")       # an app that was moved or deleted: nothing is lost
    assert app_main.command_replaces() is None and app_main.command_offer_pending()
    link.unlink()
    link.write_text("#!/bin/sh\n")                       # from pip
    assert app_main.command_replaces() == str(link.resolve()) and app_main.command_offer_pending()
    assert app_main.install_command()[0]
    assert app_main.command_replaces() is None and app_main.command_installed()


def test_the_command_of_a_bundle_runs(tmp_path):
    """The script in the app, started through the link: with the Python inside the app, or - in the development build, which has none - with the one that built it."""
    import subprocess

    import difmapy

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "packaging", "macos"))
    try:
        build_app = pytest.importorskip("build_app")
    finally:
        sys.path.pop(0)
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(difmapy.__file__)))
    for name, python in (("a b.app", None), ("dev.app", sys.executable)):
        script = build_app.write_command(tmp_path / name / "Contents", python=python)
        if python is None:
            inside = tmp_path / name / "Contents" / "Resources" / "python" / "bin" / "python3"
            inside.parent.mkdir(parents=True)
            inside.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
            inside.chmod(0o755)
        link = tmp_path / f"{name}.link"
        link.symlink_to(script)
        r = subprocess.run([str(link), "--version"], env=env, capture_output=True, text=True, timeout=60)
        assert difmapy.__version__ in r.stdout, r.stderr


def test_answering_yes_installs(bundle):
    app, cmd = bundle
    ok, msg = app_main.answer_command_offer(True)
    assert ok, msg
    assert app_main.command_installed() and not app_main.command_offer_pending()


def test_no_question_outside_the_app(monkeypatch):
    monkeypatch.delenv("DIFMAPY_APP_BUNDLE", raising=False)
    assert not app_main.command_offer_pending()


def test_glass_is_off_where_it_cannot_work(monkeypatch):
    from difmapy.plots import macglass

    monkeypatch.delenv("DIFMAPY_GLASS", raising=False)
    assert not macglass.available()                   # off unless asked for
    monkeypatch.setenv("DIFMAPY_GLASS", "0")
    assert not macglass.available()
    monkeypatch.setenv("DIFMAPY_GLASS", "1")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    assert not macglass.available()                   # nothing to draw on
    if sys.platform != "darwin":
        monkeypatch.delenv("QT_QPA_PLATFORM")
        assert not macglass.available()


def test_drawn_controls_everywhere_but_in_the_mac_app(monkeypatch):
    """The terminal and GNU/Linux get the style sheet's controls; only the
    macOS app keeps the native ones. $DIFMAPY_STYLE overrides."""
    from difmapy.plots import style

    monkeypatch.delenv("DIFMAPY_STYLE", raising=False)
    monkeypatch.delenv("DIFMAPY_APP_BUNDLE", raising=False)
    assert not style.native_controls()
    monkeypatch.setenv("DIFMAPY_APP_BUNDLE", "/Applications/difmapy.app")
    assert style.native_controls() == (sys.platform == "darwin")
    monkeypatch.setenv("DIFMAPY_STYLE", "web")
    assert not style.native_controls()
    monkeypatch.setenv("DIFMAPY_STYLE", "native")
    assert style.native_controls()


def test_style_sheet(monkeypatch):
    """Fields, buttons, switches and tabs are drawn by the sheet, in a
    chosen typeface; explanations are lighter than the text."""
    from difmapy.plots import style
    from difmapy.plots.base import ensure_app

    ensure_app()
    web = style.stylesheet(dark=False, native=False)
    for rule in ("QLineEdit#rowField", "QPushButton#primary", "QCheckBox#switch::indicator:checked",
                 "QTabBar::tab:selected", "font-family"):
        assert rule in web
    assert "QLabel#hint" in web
    for url in re.findall(r'url\("([^"]+)"\)', web):
        assert os.path.exists(url)
    assert style.palette(False)["muted"] != style.palette(False)["text"]
    native = style.stylesheet(dark=False, native=True)
    for control in ("QPushButton", "QLineEdit", "QTabBar", "QTabWidget", "QScroll", "QCheckBox", "QComboBox"):
        assert control not in native
    assert "QLabel#footer" in native
    monkeypatch.setenv("DIFMAPY_APPEARANCE", "dark")
    assert style.is_dark()
    monkeypatch.setenv("DIFMAPY_APPEARANCE", "light")
    assert not style.is_dark()
