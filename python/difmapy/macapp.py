"""The Python side of difmapy.app, the macOS application.

The app is a SwiftUI program (``packaging/macos/app/``): its window, toolbar, menus, inspector of controls, output console, file panels and settings are native. It embeds this Python through ``pybridge.c`` and hosts the interactive plots - the ordinary pyqtgraph plot windows, which keep their keys, flagging, CLEAN windows and status lines - in its panes, and an interactive Python session (`difmapy.plots.console`) beside the output.

Qt runs there as a guest (`difmapy.plots.base.ensure_app` with ``plugin=True``, i.e. ``Qt.AA_PluginApplication``): it leaves the menu bar, the application delegate and the Dock icon to the app, and its events are delivered by the app's own run loop, with no ``exec()``. Each pane is a dashboard plot panel (`difmapy.plots.dashboard._PlotPanel`) with its tab bar hidden - the pane's segmented control picks the plot - or the Python session. The panel stays a top-level Qt window, and the app puts its ``NSView`` (`Session.attach` hands it over) into an ``NSView`` of the SwiftUI window: Qt's *embedded* mode, in which the plot follows that view's size and takes the keys typed into it. The panel carries ``Qt.SubWindow``, a top level that Qt does not give an ``NSWindow``: from Qt 6.12 on, any other top level's view is put back into a window of its own on every ``show()``. It is not parented to a foreign ``QWindow`` (``QWindow.fromWinId``): Qt's Cocoa plugin sends every key to the top of a widget window's ``QWindow`` parents, which would then be that foreign window - and the keys would go nowhere.

The app calls `dispatch` with a command name and its arguments in JSON and gets JSON back: ``{"ok": result}`` or ``{"error": message}``. The commands in `WORKER_COMMANDS` compute (load, calibrate, save: those of `difmapy.commands`) and the app runs them on a worker thread, so that its window stays live; they must not touch Qt. The app brackets each with `Session.begin` (the plots stop taking input) and `Session.finish` (the plots catch up, take input again, and the new state comes back), both on the main thread, where every other command runs. This module talks back through `emit`: ``output`` (what the session prints, for the Output tab) and ``changed`` (a plot or the Python session changed the data, the model or the imaging).
"""

from __future__ import annotations

import ctypes
import functools
import gc
import json
import os
import sys
import threading
import traceback

from difmapy import commands
from difmapy.commands import SAVERS, Tee, UserError

__all__ = ["connect", "dispatch", "emit", "Session", "SESSION", "WORKER_COMMANDS"]

#: Commands on the observation, by what they are called with: the functions of `difmapy.commands`.
OBS_COMMANDS = {name: getattr(commands, name) for name in (
    "smartflag", "selfcal", "gscale", "uvrange", "uvtaper", "mapsize", "save")}
#: Commands that compute, run by the app on a worker thread: they must not touch Qt.
WORKER_COMMANDS = frozenset({"load", "install_command", "answer_command_offer", *OBS_COMMANDS})

_NOTIFY = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_char_p)
_notify = None


def connect(address: int):
    """Called by ``pybridge.c`` once this module is imported: `address` is the app's C callback for `emit`. Everything printed from here on also goes to the app's Output tab."""
    global _notify
    _notify = _NOTIFY(address) if address else None
    for name in ("stdout", "stderr"):
        if not isinstance(getattr(sys, name), Tee):
            setattr(sys, name, Tee(getattr(sys, name), _emit_output))


def emit(kind: str, payload=None):
    """Send `kind` and a JSON-able `payload` to the app (delivered on its main thread, whichever thread calls)."""
    if _notify is not None:
        _notify(kind.encode(), json.dumps(payload, default=_jsonable).encode())


def _emit_output(text):
    try:
        emit("output", {"text": text})
    except Exception:  # printing never fails what prints
        pass


def _jsonable(value):
    """`json.dumps` default: numpy scalars and arrays as numbers and lists, anything else as text."""
    for attr in ("tolist", "item"):
        if hasattr(value, attr):
            try:
                return getattr(value, attr)()
            except Exception:
                pass
    return str(value)


class Session:
    """The app's session: the observation, and the plot panels hosted in the SwiftUI panes. It stands in for the dashboard window towards `_PlotPanel` (`obs`, `_changed_in`)."""

    def __init__(self):
        self.obs = None
        #: An observation loaded on the worker thread, taken over by `finish` on the main thread.
        self._loaded = None
        #: pane ("time", "uv", "map") -> its _PlotPanel
        self.panels = {}
        #: The Python session of the "python" pane, once that has been shown, and the names it works on.
        self.console = None
        self.namespace = {}
        #: panes that are in the app's window
        self.hosts = set()
        #: pane -> index of the plot shown
        self.selection = {}
        #: What frees plots that are no longer used, on the main thread only (`start`).
        self._collector = None

    # ---- the Qt guest and the panes (main thread) -----------------------

    def start(self):
        """Start Qt as a guest of the app, and return the state."""
        from difmapy.plots.base import ensure_app, set_mode

        ensure_app(plugin=True)
        set_mode("window")
        if self._collector is None:
            # Plots are thrown away in cycles of references, for Python's collector to find - on the worker thread as well, where it would destroy what belongs to Qt's thread: a crash. So it runs on this one, on a timer.
            from pyqtgraph.util.garbage_collector import GarbageCollector

            self._collector = GarbageCollector()
        return self.state()

    def _stop_collector(self):
        """Leave the collector to Python again."""
        if self._collector is not None:
            self._collector.timer.stop()
            self._collector = None
            gc.enable()

    def _panel(self, pane):
        """The widget of `pane`, made when first asked for: a panel of plots, or the Python session."""
        panel = self.console if pane == "python" else self.panels.get(pane)
        if panel is not None:
            return panel
        self.start()
        if pane == "python":
            panel = self.console = self._make_console()
        else:
            from difmapy.plots.dashboard import _PlotPanel, _plot_factories

            panel = self.panels[pane] = _PlotPanel(self, _plot_factories()[pane])
            # The SwiftUI pane's segmented control picks the plot.
            panel.tabBar().hide()
            panel.setDocumentMode(True)
            panel.blockSignals(True)
            panel.setCurrentIndex(self.selection.get(pane, 0))
            panel.blockSignals(False)
            panel.sync()
        from pyqtgraph.Qt import QtCore

        # Before its native view exists: a sub-window is a top level without an NSWindow of its own. Qt 6.12
        # puts any other top level's view back into an NSWindow it makes for it on every show(), which took
        # each plot out of its pane into a window of its own. Qt Widgets turns a parentless Qt.SubWindow into
        # SubWindow | Window, so the panel is still a top-level widget with no QWindow parent, and the keys
        # typed into it still reach it.
        panel.setWindowFlags(QtCore.Qt.WindowType.SubWindow)
        return panel

    def _make_console(self):
        from difmapy import cli
        from difmapy.plots.console import Console

        self.namespace = cli.make_namespace(self.obs)
        del self.namespace["dashboard"]  # this window
        console = Console(self.namespace, cli.CONSOLE_BANNER)
        console.ran.connect(self._ran_python)
        return console

    def _ran_python(self):
        """A cell of the Python session ended: take over its `obs` if that is another observation, and let the plots and the app catch up."""
        from difmapy.observation import Observation

        obs = self.namespace.get("obs")
        if isinstance(obs, Observation) and obs is not self.obs:
            self._show_observation(obs)
        self.sync()
        emit("changed", {})

    def _show_observation(self, obs):
        self.obs = obs
        if self.namespace:
            from difmapy import cli

            cli.rebind(self.namespace, obs)
        for panel in self.panels.values():
            panel.rebuild()

    def attach(self, pane):
        """The native view of `pane` - the address of the ``NSView`` of its plots, or of the Python session (``"python"``) - for the app to put into the pane's view; `show` then shows it. The panel is a ``Qt.SubWindow``, so Qt makes no ``NSWindow`` for that view: it is shown only inside the pane."""
        return int(self._panel(pane).winId())

    def show(self, pane, width=0, height=0):
        """Show what is in `pane`, whose view the app has just put into the pane (at `width` x `height` points); from then on it follows that view's size."""
        panel = self._panel(pane)
        if width > 0 and height > 0:
            panel.setGeometry(0, 0, int(width), int(height))
        if pane in self.panels:
            panel.pause(False)
        panel.show()
        if pane == "python":
            panel.setFocus()
        self.hosts.add(pane)
        return True

    def detach(self, pane):
        """Hide what is in `pane`, before the app takes its view out of the pane's (and lets go of that). Its plots catch up with the data when they are shown again."""
        if pane not in self.hosts:
            return False
        self.hosts.discard(pane)
        panel = self._panel(pane)
        panel.hide()
        if pane in self.panels:
            panel.pause(True)
        return True

    def select(self, pane, index):
        """Show plot `index` of `pane` (built the first time, reloaded if it went stale while hidden)."""
        index = int(index)
        self.selection[pane] = index
        panel = self.panels.get(pane)
        if panel is not None and panel.currentIndex() != index:
            panel.setCurrentIndex(index)
        return True

    def _set_enabled(self, on):
        for panel in (*self.panels.values(), self.console):
            if panel is not None:
                panel.setEnabled(on)

    def begin(self, label=""):
        """A worker command starts: the plots and the Python session stop taking input until `finish`."""
        self._set_enabled(False)
        return True

    def finish(self, command=""):
        """A worker command ended: take over a newly loaded observation (every plot rebuilt for it) or bring the plots up to date, let them take input again, and return the state."""
        try:
            if self._loaded is not None:
                obs, self._loaded = self._loaded, None
                self._show_observation(obs)
            else:
                self.sync()
        finally:
            self._set_enabled(True)
        return self.state()

    def reload(self):
        """Reload every plot (the app's Reload All)."""
        self.sync(force=True)
        return self.state()

    def shutdown(self):
        """The app quits (after taking the plots' views out of its window): close the plots, before AppKit tears the views down."""
        for pane in list(self.hosts):
            self.detach(pane)
        from difmapy.plots.base import close_all_windows

        if self.console is not None:
            self.console.shell.close()
            self.console.close()
            self.console.deleteLater()  # along with the plot windows
            self.console = None
        close_all_windows()
        self._stop_collector()
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
        return True

    # ---- what _PlotPanel expects of its dashboard ------------------------

    def _changed_in(self, _plot):
        """An embedded plot changed the data or the model: the other plots catch up, and the app reads the state again."""
        self.sync()
        emit("changed", {})

    def sync(self, force=False):
        for panel in self.panels.values():
            panel.sync(force)

    # ---- the state the app shows ---------------------------------------

    def state(self):
        """What the app shows: the version, the panes and their plots, what can be saved, and - once data are loaded - the file, a summary, the model and the fields of the imaging setup."""
        import difmapy
        from difmapy.plots.dashboard import _plot_factories

        s = {
            "version": difmapy.__version__,
            "panes": {pane: [label for label, _ in specs] for pane, specs in _plot_factories().items()},
            "savers": [[kind, label, title] for kind, (label, title, *_rest) in SAVERS.items()],
            "loaded": self.obs is not None,
        }
        obs = self.obs
        if obs is None:
            return s
        path = os.fspath(obs.path) if obs.path else None
        s.update(
            filename=obs.filename,
            path=path,
            directory=os.path.dirname(os.path.normpath(path)) if path else None,
            summary=commands.summary(obs),
            ncomp=len(obs.model),
            fields=commands.fields(obs),
            save_names={kind: commands.default_name(obs, kind) for kind in SAVERS},
        )
        return s

    # ---- commands that compute (worker thread: no Qt) -------------------

    def load(self, path="", timeavg="", freqavg=""):
        """Load a file as `difmapy.commands.load` does; `finish` then shows it."""
        self._loaded = commands.load(path, timeavg, freqavg)
        return {"filename": self._loaded.filename}

    def run(self, name, **args):
        """One of `OBS_COMMANDS` on the observation. What it reports has been printed; the app only hears that it worked."""
        out = OBS_COMMANDS[name](self.obs, **args)
        return out if name == "save" else None

    # ---- the Terminal command --------------------------------------------

    def command_status(self):
        """Whether to offer the Terminal command, whether it is installed, where, what is there in its place, and why it cannot be installed if it cannot."""
        from difmapy import app_main

        return {"offer": app_main.command_offer_pending(), "installed": app_main.command_installed(),
                "link": str(app_main.COMMAND_LINK), "replaces": app_main.command_replaces(),
                "problem": app_main.command_problem()}

    def answer_command_offer(self, install=False):
        """The question whether to install the command was answered."""
        from difmapy import app_main

        ok, msg = app_main.answer_command_offer(bool(install))
        if install:
            print(f"difmapy: {msg}")
        return {"installed": ok, "message": msg}

    def install_command(self):
        """Link the Terminal command now (the Settings window's button)."""
        from difmapy import app_main

        ok, msg = app_main.install_command()
        print(f"difmapy: {msg}")
        if not ok:
            raise UserError(f"The command was not installed: {msg}")
        return {"installed": ok, "message": msg}

    def selftest(self):
        """The line the build script's self-test prints: what the app found."""
        import difmapy
        from pyqtgraph.Qt import QtCore, QtWidgets

        from difmapy import app_main
        from difmapy.plots import style

        app = QtWidgets.QApplication.instance()
        guest = QtCore.QCoreApplication.testAttribute(QtCore.Qt.ApplicationAttribute.AA_PluginApplication)
        qt = f"Qt {QtCore.qVersion()} on {app.platformName()}" if app is not None else "Qt not started"
        line = (f"difmapy {difmapy.__version__} app self-test: python {sys.version.split()[0]} at {sys.prefix}; "
                f"stdout {getattr(sys.__stdout__, 'encoding', None)} (± λ); bundle {app_main._bundle()}; "
                f"{qt}, guest {guest}; native controls {style.native_controls()}; "
                f"command {app_main.command_target()}")
        print(line)
        return line


#: The one session of the app.
SESSION = Session()

_COMMANDS = {name: getattr(SESSION, name) for name in (
    "start", "state", "attach", "show", "detach", "select", "begin", "finish", "reload", "shutdown",
    "load", "command_status", "answer_command_offer", "install_command", "selftest")}
_COMMANDS.update({name: functools.partial(SESSION.run, name) for name in OBS_COMMANDS})


def dispatch(name: str, args_json: str = "{}") -> str:
    """Run command `name` with the keyword arguments in `args_json`; returns ``{"ok": result}`` or ``{"error": message}`` as JSON. A refusal or failure is also printed (it shows in the Output tab). Commands outside `WORKER_COMMANDS` touch Qt and are refused off the main thread."""
    try:
        fn = _COMMANDS.get(name)
        if fn is None:
            raise UserError(f"unknown command {name!r}")
        if name not in WORKER_COMMANDS and threading.current_thread() is not threading.main_thread():
            raise RuntimeError(f"{name} must run on the main thread")
        args = json.loads(args_json or "{}")
        return json.dumps({"ok": fn(**args)}, default=_jsonable)
    except UserError as exc:
        print(exc)
        return json.dumps({"error": str(exc)})
    except Exception as exc:
        traceback.print_exc()
        return json.dumps({"error": f"{name}: {type(exc).__name__}: {exc}"})
