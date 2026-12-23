"""The dashboard's Python tab: an IPython session in a widget, on the names of the session."""

import functools
import os
import signal
import subprocess
import sys
import textwrap
import threading

import numpy as np
import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["QT_QPA_PLATFORMTHEME"] = ""

pytest.importorskip("pyqtgraph")

import difmapy
from difmapy import cli
from difmapy.plots import base
from difmapy.plots.console import Console
from difmapy.plots.dashboard import Dashboard
from pyqtgraph.Qt import QtCore, QtTest, QtWidgets

base.ensure_app()
Key, Ctrl, Shift = QtCore.Qt.Key, QtCore.Qt.KeyboardModifier.ControlModifier, QtCore.Qt.KeyboardModifier.ShiftModifier
Interrupt = QtCore.Qt.KeyboardModifier.MetaModifier if sys.platform == "darwin" else Ctrl


@pytest.fixture()
def console(tmp_path, monkeypatch):
    monkeypatch.setenv("IPYTHONDIR", str(tmp_path))      # not the user's history
    c = Console({"np": np}, "hello")
    c.show()
    yield c
    c.shell.close()
    c.close()


def press(widget, *keys):
    """Type: a string as it is, or a key, or a (key, modifiers) pair."""
    for key in keys:
        if isinstance(key, str):
            QtTest.QTest.keyClicks(widget, key)
        else:
            QtTest.QTest.keyClick(widget, *(key if isinstance(key, tuple) else (key,)))


def text(console):
    return console.toPlainText()


def test_what_is_typed_runs_and_shows_its_result(console):
    assert text(console) == "hello\n\nIn [1]: "
    press(console, "x = 3", Key.Key_Return, "x + 4", Key.Key_Return)
    assert text(console).endswith("In [1]: x = 3\n\nIn [2]: x + 4\nOut[2]: 7\n\nIn [3]: ")
    assert console.shell.namespace["x"] == 3 and console.source() == ""
    press(console, "1 / 0", Key.Key_Return)
    assert "ZeroDivisionError" in text(console) and "\x1b" not in text(console)
    press(console, "x?", Key.Key_Return)                # printed, not paged
    assert "Type:        int" in text(console)
    press(console, "exit", Key.Key_Return)
    assert "close the window to leave" in text(console) and console.isVisible()


def test_blocks_go_on_until_they_are_finished(console):
    press(console, "for i in range(2):", Key.Key_Return)
    assert console.source() == "for i in range(2):\n    "
    press(console, "print('n', i)", Key.Key_Return)
    assert console.source().endswith("\n    ")
    press(console, Key.Key_Return)
    assert "n 0\nn 1\n" in text(console) and console.source() == ""
    # Shift+Enter: another line, although this one could run.
    press(console, "a = 1", (Key.Key_Return, Shift), "b = a + 1", Key.Key_Return)
    assert console.shell.namespace["b"] == 2


def test_the_transcript_cannot_be_edited(console):
    press(console, "y = 5", Key.Key_Return, "y")
    before = text(console)
    cursor = console.textCursor()
    cursor.setPosition(3)
    console.setTextCursor(cursor)
    press(console, "1")                                 # goes to the end, where it belongs
    assert text(console) == before + "1"
    press(console, Key.Key_Backspace, Key.Key_Backspace, Key.Key_Backspace, (Key.Key_Backspace, Ctrl))
    assert text(console) == before[:-1]                 # up to the prompt, and no further
    press(console, "ab cd", Key.Key_Home, "x")
    assert console.source() == "xab cd"
    console.selectAll()
    press(console, Key.Key_Delete, (Key.Key_X, Ctrl))
    assert text(console).startswith("hello") and "y = 5" in text(console)
    press(console, (Key.Key_Z, Ctrl), (Key.Key_Z, Ctrl), (Key.Key_Z, Ctrl), (Key.Key_Z, Ctrl), (Key.Key_Z, Ctrl))
    assert "y = 5" in text(console)                     # undo stops at the prompt too


def test_pasting_several_lines(console):
    data = QtCore.QMimeData()
    data.setText("def f(a):\r\n    return a * 2\n")
    console.insertFromMimeData(data)
    assert console.source() == "def f(a):\n    return a * 2\n"
    press(console, Key.Key_Return, "f(21)", Key.Key_Return)
    assert "Out[2]: 42" in text(console)


def test_history(console):
    for line in ("alpha = 1", "beta = 2", "alpha = 3"):
        press(console, line, Key.Key_Return)
    press(console, "new", Key.Key_Up)                   # nothing starts like that
    assert console.source() == "new"
    press(console, (Key.Key_C, Interrupt))              # gives the line up
    assert console.source() == ""
    press(console, Key.Key_Up)
    assert console.source() == "alpha = 3"
    press(console, Key.Key_Up, Key.Key_Up)
    assert console.source() == "alpha = 1"
    press(console, Key.Key_Down)
    assert console.source() == "beta = 2"
    press(console, Key.Key_Down, Key.Key_Down)
    assert console.source() == ""                       # what had been typed
    press(console, "be", Key.Key_Up)
    assert console.source() == "beta = 2"
    # A new session goes on from there.
    other = Console({})
    assert other.shell.history()[-1] == "alpha = 3"
    threads = threading.active_count()
    other.shell.close()
    assert threading.active_count() == threads - 1


def test_completion(console):
    press(console, "np.linsp", Key.Key_Tab)
    assert console.source() == "np.linspace"
    console.set_source("")
    press(console, "np.arra", Key.Key_Tab)
    popup = console._completer.popup()
    words = [console._completer.completionModel().index(i, 0).data() for i in range(console._completer.completionCount())]
    assert popup.isVisible() and {"array", "array_equal"} <= set(words)
    console._completer.activated[str].emit("array_equal")
    popup.hide()
    assert console.source() == "np.array_equal"
    console.set_source("if 1:\n")
    press(console, Key.Key_Tab, "pass")                 # nothing to complete: an indentation
    assert console.source() == "if 1:\n    pass"


def test_ctrl_c_stops_a_cell_at_the_next_print(console):
    """The window goes on drawing while a cell prints, takes nothing but the interrupt, and all of it is as before afterwards."""
    pressed = []

    def later():
        pressed.append(console.running)
        press(console, "typed meanwhile", (Key.Key_C, Interrupt))

    QtCore.QTimer.singleShot(150, later)
    press(console, "import time", Key.Key_Return)
    console.execute("for i in range(100):\n    time.sleep(0.05)\n    print('step', i)\n")
    assert pressed == [True] and not console.running
    assert "KeyboardInterrupt" in text(console) and "step 99" not in text(console)
    assert "typed meanwhile" not in text(console) and console.source() == ""
    assert QtWidgets.QApplication.overrideCursor() is None
    press(console, "2 * 3", Key.Key_Return)
    assert "Out[3]: 6" in text(console)


def when_asked(console, *steps):
    """Take each of `steps` (a function) once the cell waits for something to be typed."""
    def look(steps):
        if console.reading:
            steps[0]()
            steps = steps[1:]
        if steps:
            QtCore.QTimer.singleShot(10, lambda: look(steps))

    look(steps)


def answer(console, *lines):
    """Type each of `lines` (as `press` takes them) once the cell waits for it."""
    when_asked(console, *(functools.partial(press, console, *line) for line in lines))


def test_a_cell_can_ask_for_something_to_be_typed(console):
    answer(console, ("4", Key.Key_Tab, Key.Key_Up, "3x", Key.Key_Backspace, Key.Key_Return))
    console.execute("n = int(input('how many? ')) - 1; n")
    assert text(console).endswith("how many? 43\nOut[1]: 42\n\nIn [2]: ")
    assert console.shell.namespace["n"] == 42 and not console.running and console.reading is None
    assert QtWidgets.QApplication.overrideCursor() is None
    # Ctrl+D ends the input, Ctrl+C stops the cell.
    answer(console, ((Key.Key_D, Interrupt),))
    console.execute("input('a')")
    assert "EOFError" in text(console)
    answer(console, ("half a line", (Key.Key_C, Interrupt)))
    console.execute("input('b'); print('went', 'on')")
    assert "KeyboardInterrupt" in text(console) and "went on" not in text(console)
    # What others print meanwhile comes after the line being typed.
    when_asked(console, lambda: console.write("from elsewhere\n"), lambda: press(console, "ab", Key.Key_Return))
    console.execute("input('c: ')")
    assert "c: ab\nfrom elsewhere\nOut[" in text(console)
    # Several lines pasted are one answer.
    data = QtCore.QMimeData()
    data.setText("x\ny")
    when_asked(console, lambda: console.insertFromMimeData(data), lambda: press(console, Key.Key_Return))
    console.execute("z = input()")
    assert console.shell.namespace["z"] == "x y"
    # Not from a thread, which the window does not wait for.
    refused = []
    console.shell.namespace["refused"] = refused
    console.execute(textwrap.dedent("""
        import threading
        def ask():
            try:
                input()
            except RuntimeError as exc:
                refused.append(str(exc))
        t = threading.Thread(target=ask); t.start(); t.join()"""))
    assert refused and "not in a thread it starts" in refused[0]


def test_a_closed_console_goes_at_once(tmp_path, monkeypatch):
    """Not when Python next collects cycles, which may be in another thread - and crashes there."""
    import weakref

    monkeypatch.setenv("IPYTHONDIR", str(tmp_path))
    c = Console({})
    c.execute("1 + 1; print('x')")
    gone = weakref.ref(c)
    c.shell.close()
    c.close()
    del c
    assert gone() is None


def test_help_and_the_debugger(console, monkeypatch):
    """help() asks what about; help(x) is printed, whatever the terminal the program was started from can do."""
    import pydoc

    monkeypatch.setattr(pydoc, "pager", lambda *_: pytest.fail("paged"))
    answer(console, ("len", Key.Key_Return), ("q", Key.Key_Return))
    console.execute("help()")
    shown = text(console)
    assert "Traceback" not in shown and "help> len\nHelp on built-in function len" in shown
    assert "You are now leaving help" in shown and shown.endswith("In [2]: ")
    console.execute("help(sorted)")
    assert "Help on built-in function sorted" in text(console) and "\b" not in text(console)
    console.execute("def f(a): return a / 0")
    console.execute("f(12)")
    answer(console, ("p a + 1", Key.Key_Return), ("q", Key.Key_Return))
    console.execute("%debug")
    assert "ipdb> p a + 1\n13\n" in text(console)


def test_output_from_a_thread_and_a_progress_bar(console):
    console.shell.namespace["threading"] = threading
    console.execute("t = threading.Thread(target=print, args=('from a thread',)); t.start(); t.join()")
    QtWidgets.QApplication.processEvents()
    assert "from a thread" in text(console)
    console.execute("print('10%', end='\\r'); print('55%', end='\\r'); print('done')")
    assert "\ndone\n" in text(console) and "55%" not in text(console).split("print(")[-1].partition("\n")[2]


def test_clear_keeps_the_line_being_typed(console):
    press(console, "z = 1", Key.Key_Return, "z +", (Key.Key_L, Interrupt))
    assert text(console) == "In [2]: z +"
    press(console, " 1", Key.Key_Return)
    assert "Out[2]: 2" in text(console)


# ---- in the dashboard -----------------------------------------------------

@pytest.fixture()
def dash(uvfits_file, tmp_path, monkeypatch):
    monkeypatch.setenv("IPYTHONDIR", str(tmp_path))
    obs = difmapy.load(uvfits_file)
    obs.mapsize(256, 0.25)
    d = Dashboard(obs)
    yield d
    d.close()


def test_commands_typed_in_the_python_tab_move_every_plot(dash):
    assert dash.console is None                         # the session starts when the tab is opened
    dash.tabs.setCurrentWidget(dash.python_page)
    c, obs = dash.console, dash.obs
    radplot, mapplot = dash.uv_panel.current_plot(), dash.map_panel.current_plot()
    assert c.shell.namespace["obs"] is obs
    revs = radplot._revision, mapplot._revision
    c.execute("x = obs.nif")                            # changes nothing: nothing is drawn again
    assert (radplot._revision, mapplot._revision) == revs
    c.execute("addcmp(2.5, 4.0, -2.5)")
    assert radplot.has_model() and mapplot._revision > revs[1]
    revs = radplot._revision, mapplot._revision
    c.execute("mapsize(512, 0.2); add_window(-1, 1, -1, 1)")
    assert radplot._revision == revs[0] and mapplot._revision > revs[1] and len(mapplot._rois) == 1
    assert (dash.field_edits["npix"].text(), dash.field_edits["cell"].text()) == ("512", "0.2")
    # Printed there, and in the output tab as everything is.
    c.execute("selfcal()")
    assert "selfcal: phase" in c.toPlainText() and "selfcal: phase" in dash.output.toPlainText()
    print("elsewhere")
    assert "elsewhere" not in c.toPlainText() and "elsewhere" in dash.output.toPlainText()


def test_another_observation_in_the_python_tab_is_the_dashboards(dash, scanned_uvfits_file):
    seen = []
    dash.on_load = seen.append
    dash.tabs.setCurrentWidget(dash.python_page)
    c = dash.console
    c.execute(f"load({scanned_uvfits_file[0]!r});")
    new = c.shell.namespace["obs"]
    assert dash.obs is new and seen == [new] and all(p.obs is new for p in dash.plots())
    c.execute("obs = obs.uvaver(60)")
    assert dash.obs is c.shell.namespace["obs"] is not new
    assert c.shell.namespace["clean"].__self__ is dash.obs
    # And the other way round.
    again = dash.load(scanned_uvfits_file[0])
    assert c.shell.namespace["obs"] is again


def test_the_window_is_live_while_a_cell_waits(dash):
    """The buttons work and the plots follow while help() or input() waits; closing the window stops the cell first."""
    dash.show()
    dash.tabs.setCurrentWidget(dash.python_page)
    c, radplot = dash.console, dash.uv_panel.current_plot()
    seen = []

    def meanwhile():
        dash.obs.addcmp(2.5, 4.0, -2.5)
        dash.follow()
        seen.append(radplot.has_model() and dash.selfcal_button.isEnabled())
        dash.selfcal_button.click()
        seen.append("selfcal: phase" in dash.output.toPlainText())
        dash.close()
        seen.append(dash.isVisible())

    when_asked(c, meanwhile)
    c.execute("input('waits ')")
    assert seen == [True, True, True] and "KeyboardInterrupt" in c.toPlainText()
    QtWidgets.QApplication.processEvents()
    assert not dash.isVisible()


def test_a_plot_asked_for_in_the_python_tab_does_not_block_it(dash, monkeypatch):
    """The event loop runs already: entering another would keep the cell from ending until the plot is closed."""
    entered = []
    monkeypatch.setattr(base.pg, "exec", lambda: entered.append(True))
    monkeypatch.setattr(base, "get_mode", lambda: "window")
    dash.tabs.setCurrentWidget(dash.python_page)
    loop = QtCore.QEventLoop()
    QtCore.QTimer.singleShot(0, lambda: (dash.console.execute("p = radplot()"), loop.quit()))
    loop.exec()
    plot = dash.console.shell.namespace["p"]
    assert not entered and plot.isVisible() and plot.isWindow()
    plot.close()


def test_the_prompts_changes_are_followed(uvfits_file, scanned_uvfits_file):
    """dashboard() at the difmapy prompt shares its names: what is done there shows by itself."""
    ns = cli.make_namespace(difmapy.load(uvfits_file))
    ns["obs"].mapsize(256, 0.25)
    d = ns["dashboard"](block=False)
    radplot = d.uv_panel.current_plot()
    ns["addcmp"](2.5, 4.0, -2.5)
    assert not radplot.has_model()
    d._timer.timeout.emit()
    assert radplot.has_model()
    new = ns["load"](scanned_uvfits_file[0])
    d._timer.timeout.emit()
    assert d.obs is new
    d.close()


SCRIPT = """
import sys
from IPython import get_ipython
import difmapy
from difmapy.plots.dashboard import Dashboard
d = Dashboard()
d.tabs.setCurrentWidget(d.python_page)
assert get_ipython() is None and "astropy" not in sys.modules
d.console.execute(f"load({sys.argv[1]!r}); from IPython import get_ipython as g; mine = g() is not None")
print("LOADED", d.obs is not None and len(d.plots()), d.namespace.get("mine"), get_ipython())
d.console.execute("import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; n = len(plt.plot([1, 2]))")
print("PLOTTED", d.namespace.get("n"), "Traceback" in d.console.toPlainText())
print("MAIN", sys.modules["__main__"].__dict__.get("d") is d)
d.close()
"""


def test_the_python_tab_in_a_program_without_ipython(tmp_path, uvfits_file):
    """A script, or the macOS app: what is imported for the first time in a cell takes itself to be in IPython, and has to find it (astropy failed to import)."""
    script = tmp_path / "s.py"
    script.write_text(SCRIPT)
    env = dict(os.environ, IPYTHONDIR=str(tmp_path), PYTHONPATH=os.path.dirname(os.path.dirname(difmapy.__file__)))
    r = subprocess.run([sys.executable, str(script), str(uvfits_file)], env=env, capture_output=True, text=True, timeout=120)
    assert "LOADED 3 True None" in r.stdout, r.stdout[-3000:] + r.stderr[-2000:]
    assert "MAIN True" in r.stdout
    pytest.importorskip("matplotlib")
    assert "PLOTTED 1 False" in r.stdout, r.stdout[-3000:]


SESSION = """
import os, signal, sys, threading, time
from difmapy import cli
from pyqtgraph.Qt import QtCore

def drive():
    d = ns["d"]
    d.tabs.setCurrentWidget(d.python_page)
    ip = get_ipython()
    c = d.console
    print("SHARED", c.shell.ip is ip, c.shell.namespace is ns, type(ip).__name__)
    c.execute("fromtab = 41 + 1")
    # No print: only the terminal can stop it.
    threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGINT)).start()
    t = time.time()
    c.execute("while True: pass")
    print("STOPPED", time.time() - t < 5, "KeyboardInterrupt" in c.toPlainText())
    print("PROMPT", ns["fromtab"])
    ip.ask_exit()
    ip.pt_app.app.exit()

ns = cli.make_namespace()
ns["ns"], ns["drive"], ns["QtCore"] = ns, drive, QtCore
import IPython
orig = IPython.start_ipython
def start(**kw):
    kw["config"].InteractiveShellApp.exec_lines = [
        "from difmapy.plots.base import set_mode; set_mode('window'); d = dashboard(); QtCore.QTimer.singleShot(300, drive);"]
    return orig(**kw)
IPython.start_ipython = start
cli._start_shell(ns, None)
"""


@pytest.mark.skipif(not sys.platform.startswith(("linux", "darwin")), reason="needs a pseudo-terminal")
def test_the_python_tab_at_the_prompt_is_the_same_session(tmp_path):
    """Run in a terminal of its own: the tab uses the running IPython, and Ctrl+C there stops a cell of the tab even if the prompt is waiting."""
    import pty

    script = tmp_path / "s.py"
    script.write_text("def get_ipython():\n    from IPython import get_ipython as g\n    return g()\n" + textwrap.dedent(SESSION))
    env = dict(os.environ, IPYTHONDIR=str(tmp_path), TERM="xterm", QT_QPA_PLATFORM="offscreen",
               PYTHONPATH=os.path.dirname(os.path.dirname(difmapy.__file__)))
    master, slave = pty.openpty()
    p = subprocess.Popen([sys.executable, str(script)], stdin=slave, stdout=slave, stderr=slave, env=env,
                         start_new_session=True)
    os.close(slave)
    out = b""
    killer = threading.Timer(60, lambda: p.send_signal(signal.SIGKILL))
    killer.start()
    try:
        while True:
            try:
                chunk = os.read(master, 4096)
            except OSError:
                break
            if not chunk:
                break
            out += chunk
            if b"\x1b[6n" in chunk:                       # "where is the cursor?"
                os.write(master, b"\x1b[1;1R")
        p.wait()
    finally:
        killer.cancel()
        os.close(master)
    out = out.decode(errors="replace")
    assert "SHARED True True TerminalInteractiveShell" in out, out[-3000:]
    assert "STOPPED True True" in out, out[-3000:]
    assert "PROMPT 42" in out
