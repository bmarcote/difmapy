"""The dashboard: every view of a session in one window, kept in step.

It is laid out as the window of the macOS app is (``packaging/macos/app``). Four panels: the time and frequency views of the visibilities (vplot, tplot, possm) top left, the uv-distance views and the gain corrections (radplot, projplot, corplot) top right, the map (mapplot) bottom left, and bottom right what the session prints or an interactive Python session on the observation shown (`difmapy.plots.console`). The button at the right of a panel's tabs gives it the whole window, and gives the window back. All the commands and their options are in a sidebar at the right: loading a file, the calibration, the smart flagger, the UV range, the taper and the map size. The bar at the top opens a file and saves the products of the session.

The plots are the ordinary plot windows, embedded: they keep their keys, flagging and status lines. Whatever changes the data, the model or the imaging - a flag edit, a CLEAN, the controls, a command typed in the Python tab or at the prompt - reloads the plots it leaves out of date, as ``r`` would; one in a tab that is not shown is reloaded when it next is.
"""

from __future__ import annotations

import functools
import os
import sys

from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from difmapy import commands
from difmapy.commands import BAYES_MODELS, SAVERS, Tee, UserError
from difmapy.plots import macglass, style
from difmapy.plots.base import PlotWindow, run_if_needed
from difmapy.plots.sidebar import Sidebar, heading

__all__ = ["Dashboard", "dashboard"]


def _plot_factories():
    """(tab label, constructor taking the observation) of every embedded plot, by panel."""
    from difmapy.plots.diagnostics import CorPlot, PossmPlot, TPlot
    from difmapy.plots.mapplot import MapPlot
    from difmapy.plots.points import RadPlot, VPlot

    return {
        "time": (("vplot", lambda o: VPlot(o)),
                 ("tplot", lambda o: TPlot(o)),
                 ("possm", lambda o: PossmPlot(o))),
        "uv": (("radplot", lambda o: RadPlot(o)),
               ("projplot", lambda o: RadPlot(o, projection_deg=0.0)),
               ("corplot", lambda o: CorPlot(o))),
        # The UV range and taper are set in the sidebar, so the map goes without its own copy of those fields.
        "map": (("mapplot", lambda o: MapPlot(o, uv_controls=False)),),
    }


class _PlotPanel(QtWidgets.QTabWidget):
    """One panel of the dashboard: a tab per plot, each built the first time it is shown. `empty` makes what is there without data (a widget)."""

    def __init__(self, dash, specs, empty=None):
        super().__init__()
        self.dash = dash
        self.specs = list(specs)
        self.empty = empty or (lambda: heading("No data", "empty"))
        #: tab index -> the embedded plot, once built
        self.plots: dict[int, PlotWindow] = {}
        #: tab index -> the data for which its plot could not be built
        self._failed: dict = {}
        #: Out of sight (another panel has the window): it catches up when it is back.
        self.paused = False
        for label, _ in self.specs:
            page = QtWidgets.QWidget()
            lay = QtWidgets.QVBoxLayout(page)
            lay.setContentsMargins(0, 0, 0, 0)
            self.addTab(page, label)
        self.currentChanged.connect(lambda _index: self.sync())

    def _put(self, index, widget=None):
        """`widget` as the only thing in the page of tab `index`."""
        lay = self.widget(index).layout()
        while lay.count():
            old = lay.takeAt(0).widget()
            if old is not None:
                old.deleteLater()
        if widget is not None:
            lay.addWidget(widget)

    def _data(self):
        """The observation and the state it is in; None without one."""
        obs = self.dash.obs
        return None if obs is None else (id(obs), obs._core.revision)

    def _note(self, index, note):
        """Put `note` in tab `index` where there is no plot, and leave it at that until the data change."""
        if isinstance(note, QtWidgets.QLabel):
            note.setWordWrap(True)
            note.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._put(index, note)
        self._failed[index] = self._data()

    def _build(self, index):
        """Build the plot of tab `index` for the dashboard's observation (or a note asking for one)."""
        if self.dash.obs is None:
            self._note(index, self.empty())
            return
        label, make = self.specs[index]
        try:
            plot = make(self.dash.obs)
        except Exception as exc:  # e.g. corplot before any calibration
            print(f"dashboard: {label} could not be drawn: {exc}")
            self._note(index, heading(f"{label}: {exc}", "empty"))
            return
        plot.embedded = True
        plot.on_change = self.dash._changed_in
        plot.setWindowFlags(QtCore.Qt.WindowType.Widget)
        self._put(index, plot)
        plot.show()
        self.plots[index] = plot

    def current_plot(self):
        return self.plots.get(self.currentIndex())

    def sync(self, force=False):
        """Bring the plot on show up to date if anything it draws has changed (or with `force`, anyway); build it if it is not there. Those in hidden tabs wait until they are shown."""
        index = self.currentIndex()
        if self.paused or index < 0:
            return
        plot = self.plots.get(index)
        if plot is None:
            if index not in self._failed or self._failed[index] != self._data():
                self._build(index)
        elif force or plot.outdated():
            try:
                plot.reload()
            except Exception as exc:
                print(f"dashboard: could not reload {plot.windowTitle()}: {exc}")

    def pause(self, on):
        """Stop following the data while out of sight, or catch up."""
        self.paused = bool(on)
        self.sync()

    def rebuild(self):
        """Throw every plot away and build the one on show again (a new observation)."""
        for plot in self.plots.values():
            plot.on_change = None
        self.plots.clear()
        self._failed.clear()
        for index in range(self.count()):
            self._put(index)
        self.sync()


class Dashboard(PlotWindow):
    """Every view of a session in one window, kept in step (see the module docstring).

    `obs` may be None: the plots then wait for a file to be loaded, from the window or in its Python tab. `on_load` is called with each observation loaded. `namespace` is the dict of names the Python tab works on - the ``difmapy`` prompt gives its own - or None for one of its own: `obs` and difmap's commands, bound to it.
    """

    DEFAULT_SIZE = (1850, 1150)

    #: What the session prints, for the output tab; delivered in the GUI thread whichever thread printed.
    printed = QtCore.Signal(str)

    def __init__(self, obs=None, on_load=None, namespace=None):
        super().__init__("difmapy dashboard")
        self.obs = obs
        self.on_load = on_load
        self.namespace = namespace
        #: The session in the Python tab, once that has been opened.
        self.console = None
        factories = _plot_factories()
        self.time_panel = _PlotPanel(self, factories["time"])
        self.uv_panel = _PlotPanel(self, factories["uv"])
        self.map_panel = _PlotPanel(self, factories["map"], empty=self._welcome)
        self.panels = (self.time_panel, self.uv_panel, self.map_panel)
        self.output = QtWidgets.QPlainTextEdit()
        self.output.setObjectName("output")
        self.output.setReadOnly(True)
        self.output.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.output.document().setDocumentMargin(10)
        self.output.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.python_page = QtWidgets.QWidget()
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self.output, "Output")
        self.tabs.addTab(self.python_page, "Python")
        self.tabs.currentChanged.connect(lambda _index: self._tab_shown())
        self.sidebar = self._make_sidebar()

        def split(orientation, *widgets):
            splitter = QtWidgets.QSplitter(getattr(QtCore.Qt.Orientation, orientation))
            splitter.setChildrenCollapsible(False)
            for widget in widgets:
                splitter.addWidget(widget)
            return splitter

        top = split("Horizontal", self.time_panel, self.uv_panel)
        bottom = split("Horizontal", self.map_panel, self.tabs)
        rows = split("Vertical", top, bottom)
        self._splitters = (rows, top, bottom)
        window = split("Horizontal", rows, self.sidebar)
        window.setStretchFactor(0, 1)
        self.sidebar.setMinimumWidth(300)
        self.sidebar.setMaximumWidth(500)
        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._make_toolbar())
        lay.addWidget(window, 1)
        self.setCentralWidget(central)
        window.setSizes([self.width() - 360, 360])
        for splitter in self._splitters:
            splitter.setSizes([10000, 10000])

        #: The panel that has the whole window, or None, and what to go back to: the sizes, and the sidebar or not.
        self.expanded = None
        self._before = None
        self.expand_buttons = {}
        self.clear_button = _tool_button("clear", "clear the output", self.output.clear)
        for tabs in (*self.panels, self.tabs):
            button = _tool_button("expand", "give this panel the whole window, or go back to all four "
                                            "(F11; Esc goes back)")
            button.setCheckable(True)
            button.clicked.connect(lambda _on, t=tabs: self.expand(None if self.expanded is t else t))
            self.expand_buttons[tabs] = button
            corner = QtWidgets.QWidget()
            lay = QtWidgets.QHBoxLayout(corner)
            lay.setContentsMargins(0, 0, 8, 7)
            lay.setSpacing(4)
            if tabs is self.tabs:
                lay.addWidget(self.clear_button)
            lay.addWidget(button)
            tabs.setCornerWidget(corner)
        for keys, slot in (("Ctrl+O", self._open), ("Ctrl+R", self.reload),
                           *((f"Ctrl+Alt+{i + 1}", functools.partial(self._toggle, tabs))
                             for i, tabs in enumerate(self.expand_buttons))):
            QtGui.QShortcut(QtGui.QKeySequence(keys), self, slot)
        self.setAcceptDrops(True)
        self.apply_style()

        # Everything the session prints also goes to the output tab -
        # commands typed at the prompt as well as the dashboard's own.
        # Whatever replaces sys.stdout later (a test harness, %capture)
        # would cut the tab off, so it is seen to again before every
        # action and every half second. That is also when the dashboard
        # catches up with what was done at the prompt.
        self.printed.connect(self._append_output)
        self._listener = self.printed.emit
        self._listen()
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._listen)
        self._timer.timeout.connect(self.follow)
        self._timer.start(500)
        self.destroyed.connect(functools.partial(_stop_listening, self._listener))

        self._set_title()
        self._sync_controls()
        self.sync()
        self.statusBar().showMessage(
            "the panels follow each other: flag, clean or fit in one and the rest reload | "
            "F11: one panel in the whole window | r: reload all")

    # ---- the controls -------------------------------------------------

    def _make_toolbar(self):
        """The bar at the top: open a file, what is open, save its products, and the sidebar's button."""
        bar = QtWidgets.QFrame()
        bar.setObjectName("toolbar")
        lay = QtWidgets.QHBoxLayout(bar)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(6)
        self.open_button = _tool_button("open", "open a UVFITS file or a Measurement Set (Ctrl+O)", self._open, "Open")
        lay.addWidget(self.open_button)
        names = QtWidgets.QVBoxLayout()
        names.setContentsMargins(10, 0, 0, 0)
        names.setSpacing(0)
        names.addWidget(heading("difmapy", "windowTitle"))
        self.subtitle = heading("", "hint")
        names.addWidget(self.subtitle)
        lay.addLayout(names)
        lay.addStretch(1)
        self.reload_button = _tool_button("reload", "read the data again in every panel (Ctrl+R)", self.reload)
        lay.addWidget(self.reload_button)
        self.save_button = _tool_button("save", "save a product of the session", text="Save")
        self.save_menu = QtWidgets.QMenu(self.save_button)
        for kind, (label, *_) in SAVERS.items():
            self.save_menu.addAction(f"{label}\u2026", functools.partial(self.save_file, kind))
        self.save_button.setMenu(self.save_menu)
        self.save_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        lay.addWidget(self.save_button)
        self.sidebar_button = _tool_button("sidebar", "show or hide the commands")
        self.sidebar_button.setCheckable(True)
        self.sidebar_button.setChecked(True)
        self.sidebar_button.toggled.connect(self.sidebar.setVisible)
        lay.addWidget(self.sidebar_button)
        return bar

    def _make_sidebar(self):
        """The commands and their options, in the groups, the order and the words of the macOS app's inspector."""
        bar = Sidebar("Commands")

        data = bar.group("Data")
        choose = QtWidgets.QPushButton("Choose\u2026")
        choose.setToolTip("choose a UVFITS file, or a Measurement Set (a folder ending in .ms)")
        choose.setAutoDefault(False)
        choose.clicked.connect(lambda: self._browse())
        self.file_edit = data.field("File", "None", "a UVFITS file or a Measurement Set", self.load, choose)
        self.file_edit.textChanged.connect(lambda text: self.load_button.setEnabled(bool(text.strip())))
        self.timeavg_edit = data.field("Time average", "none (10s, 2min)", "average in time while loading", self.load)
        self.freqavg_edit = data.field("Frequency average", "none (channels, all)",
                                       'average so many channels while loading, or "all" of each IF', self.load)
        self.load_button = data.button("Load", self.load)
        self.about = {"observation": data.value("Observation"), "model": data.value("Model")}
        if self.obs is not None and self.obs.path:
            self.file_edit.setText(os.fspath(self.obs.path))
        self.load_button.setEnabled(bool(self.file_edit.text()))

        cal = self.selfcal_group = bar.group("Self-calibration",
                                             "Needs a model: CLEAN (c) or fit (m, f) one in the map.")
        self.phase_check = cal.switch("Phase", True)
        self.amp_check = cal.switch("Amplitude")
        # selfcal(converge=True): alternate with modelfit until the fit
        # stops improving. It needs a model with free parameters; with
        # CLEAN components alone, one selfcal round is run instead.
        self.converge_check = cal.switch(
            "Converge with modelfit", True,
            "alternate selfcal and modelfit until the model-data fit stops improving "
            "(needs fitted components; a CLEAN-only model gets one selfcal round)")
        self.solint_edit = cal.field("Solution interval", "per integration (30s, scan)")
        self.selfcal_button = cal.button("Selfcal", self.run_selfcal)

        scale = bar.group("Gain scale", "With Bayes, the source models the Bayesian gscale compares.")
        # Off by default, as gscale's own default (difmap's): with a model made from these data, a floating
        # scale lets any flux the model misses pull the data down.
        self.float_check = scale.switch(
            "Float scale", False,
            "let the flux scale float onto the model's instead of keeping the data's "
            "(only for a model whose flux density you trust more than the a-priori calibration)")
        self.bayes_check = scale.switch(
            "Bayes", False,
            "Bayesian gscale (gscale(bayes=True)): each station left out of the source model in turn, the source "
            "models chosen below compared, and the corrections shrunk towards the a-priori calibration")
        self.model_checks = {name: scale.switch(label, on, indent=14) for name, label, on in BAYES_MODELS}
        for box in self.model_checks.values():
            box.parentWidget().setEnabled(False)
            self.bayes_check.toggled.connect(box.parentWidget().setEnabled)
        self.gscale_button = scale.button("Gscale", self.run_gscale)

        flags = bar.group("Flagging", "All the data. Shift+S and a box in vplot or radplot flags a selection.")
        self.smart_phase_check = flags.switch(
            "Test phases", True, "test the phases as well as the amplitudes (off: amplitudes only)")
        self.smart_sigma_edit = flags.field(
            "Antenna sigma", "5", "threshold of an antenna's combined statistic, in Gaussian sigmas", self.run_smartflag)
        self.smartflag_button = flags.button(
            "Smart Flag", self.run_smartflag,
            "smartflag: find the antennas (and baselines) whose data depart from the rest, in all the data, "
            "and flag them over the time of the fault")

        # The imaging setup; the button, or Enter in a field, applies.
        self.field_edits = {}
        # Fields typed into but not applied yet: the periodic sync must not overwrite them.
        self._typed = set()

        def field(group, key, label, placeholder, tip, apply):
            edit = self.field_edits[key] = group.field(label, placeholder, tip, apply)
            edit.textEdited.connect(lambda _text: self._typed.add(key))

        imaging = bar.group("Imaging", "M\u03bb, or with a unit: 500k, 2e7 lambda.")
        field(imaging, "uvmin", "UV min", "0", "shortest UV radius imaged", self.run_uvrange)
        field(imaging, "uvmax", "UV max", "no limit", "longest UV radius imaged", self.run_uvrange)
        self.uvrange_button = imaging.button("Apply UV Range", self.run_uvrange)
        field(imaging, "value", "Taper value", "none", "the taper at the radius, between 0 and 1; empty for no taper",
              self.run_uvtaper)
        field(imaging, "radius", "Taper radius", "", "the UV radius where the taper falls to the value",
              self.run_uvtaper)
        self.uvtaper_button = imaging.button("Apply Taper", self.run_uvtaper)

        size = bar.group("Map size", "An empty field is chosen from the data.")
        field(size, "npix", "Pixels", "automatic", "pixels a side, a multiple of 4 (powers of 2 are fastest); "
                                                   "or width x height: 2048x1024", self.run_mapsize)
        field(size, "cell", "Cell size (mas)", "automatic",
              "the size of a pixel: a few of them should fit across the beam", self.run_mapsize)
        self.mapsize_button = size.button("Apply Map Size", self.run_mapsize)
        #: What the controls show of the data (`_PlotPanel._data`).
        self._shown = ()
        return bar

    def _sync_controls(self):
        """Show the observation in the controls: a line on the data and on the model, what can be done with them, and its UV range, taper and map size, so that a change made in the map panel or in Python shows here too. A field typed into is left alone until it is applied (`_typed`), not only while it has the focus: moving to the next field, or to the button, must not wipe what was typed."""
        obs = self.obs
        shown = self.map_panel._data()
        if shown != self._shown:
            self._shown = shown
            about = commands.summary(obs) if obs is not None else {}
            for key, label in self.about.items():
                label.setText(about.get(key, ""))
                label.parentWidget().setVisible(bool(about))
            has_model = obs is not None and bool(obs.model)
            self.selfcal_group.footer.setVisible(obs is not None and not has_model)
            for button in (self.selfcal_button, self.gscale_button):
                button.setEnabled(has_model)
            for button in (self.smartflag_button, self.uvrange_button, self.uvtaper_button, self.mapsize_button,
                           self.save_button):
                button.setEnabled(obs is not None)
        if obs is None:
            return
        for key, text in commands.fields(obs).items():
            e = self.field_edits[key]
            if key not in self._typed and not e.hasFocus() and e.text() != text:
                e.setText(text)

    def _welcome(self):
        """What the map panel shows before there are data."""
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(10)
        button = QtWidgets.QPushButton("Open\u2026")
        button.setObjectName("primary")
        button.clicked.connect(lambda: self._open())
        center = QtCore.Qt.AlignmentFlag.AlignHCenter
        lay.addStretch(1)
        lay.addWidget(heading("No Data", "emptyTitle"), 0, center)
        lay.addWidget(heading("Open a UVFITS file or a Measurement Set, or drop one here.", "hint"), 0, center)
        lay.addWidget(button, 0, center)
        lay.addStretch(1)
        return page

    def _tab_shown(self):
        """The Python tab starts its session when it is first opened."""
        self.clear_button.setVisible(self.tabs.currentWidget() is self.output)
        if self.tabs.currentWidget() is not self.python_page:
            return
        if self.console is None:
            from difmapy import cli
            from difmapy.plots.console import Console

            if self.namespace is None:
                self.namespace = cli.make_namespace(self.obs)
                self.namespace["dashboard"] = lambda: self
            self.console = Console(self.namespace, cli.CONSOLE_BANNER + " Ctrl+C stops.")
            self.console.starts.connect(self._listen)
            self.console.ran.connect(self.follow)
            lay = QtWidgets.QVBoxLayout(self.python_page)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.addWidget(self.console)
        self.console.setFocus()

    def _toggle(self, panel):
        self.expand(None if self.expanded is panel else panel)

    def expand(self, panel=None):
        """Give the whole window to `panel` (one of `panels`, or `tabs`), whichever of its tabs is shown; None shows all four again, as they were. The others are left alone meanwhile, and catch up when they are back. The sidebar steps aside too; its button still brings it."""
        rows, top, bottom = self._splitters
        if self.expanded is None and panel is not None:
            self._before = [s.sizes() for s in self._splitters], self.sidebar_button.isChecked()
            self.sidebar_button.setChecked(False)
        for tabs, button in self.expand_buttons.items():
            tabs.setVisible(panel in (None, tabs))
            button.setChecked(tabs is panel)
        top.setVisible(panel in (None, self.time_panel, self.uv_panel))
        bottom.setVisible(panel in (None, self.map_panel, self.tabs))
        if panel is None and self._before is not None:
            all_sizes, sidebar = self._before
            self._before = None
            self.sidebar_button.setChecked(sidebar)
            self.centralWidget().layout().activate()
            for splitter, sizes in zip(self._splitters, all_sizes):
                splitter.setSizes(sizes)
        self.expanded = panel
        for p in self.panels:
            p.pause(panel not in (None, p))

    def _panel_in_use(self):
        """The panel that has the keyboard, or None."""
        w = self.focusWidget()
        while w is not None and w not in self.expand_buttons:
            w = w.parentWidget()
        return w

    def apply_style(self, glass=None):
        """Style the controls for the platform and the system's light or dark appearance (`difmapy.plots.style`). The window is opaque; on macOS ``$DIFMAPY_GLASS=1`` puts it on a glass background instead (`difmapy.plots.macglass`)."""
        if glass is None:
            glass = macglass.enable(self)
        self.glass = int(glass)
        style.apply(QtWidgets.QApplication.instance(), glass=bool(self.glass))
        return self.glass

    def _listen(self):
        """Have the output tab told what is printed, through whatever ``sys.stdout`` is by now."""
        if not isinstance(sys.stdout, Tee):
            sys.stdout = Tee(sys.stdout)
        if self._listener not in sys.stdout.listeners:
            sys.stdout.listeners.append(self._listener)

    def _append_output(self, text):
        cursor = self.output.textCursor()
        cursor.movePosition(QtGui.QTextCursor.MoveOperation.End)
        cursor.insertText(text)
        self.output.setTextCursor(cursor)
        self.output.ensureCursorVisible()

    def _file_dialog(self, title, save=False, filters=(), suffix=""):
        """A native file dialog, opened asynchronously (`QFileDialog.open`) rather than through the static helpers. Those run the dialog in a nested modal loop, and under IPython's Qt input hook on macOS that loop is ended - and the native panel closed at once - whenever the hook stops for terminal input."""
        dlg = QtWidgets.QFileDialog(self, title)
        dlg.setAcceptMode(QtWidgets.QFileDialog.AcceptMode.AcceptSave if save
                          else QtWidgets.QFileDialog.AcceptMode.AcceptOpen)
        if not save:
            dlg.setFileMode(QtWidgets.QFileDialog.FileMode.ExistingFile)
        if filters:
            dlg.setNameFilters(list(filters))
        if suffix:
            dlg.setDefaultSuffix(suffix.lstrip("."))
        # Kept, so that the dialog is not collected while it is open.
        self._dialog = dlg
        return dlg

    def _open(self):
        """Choose a file and load it."""
        return self._browse(load=True)

    def _browse(self, load=False):
        """Choose the file to load (and with `load`, load it) with the platform's own dialog: a UVFITS file, or a Measurement Set - entering the MS folder accepts it, as does choosing the ``table.dat`` inside it."""
        dlg = self._file_dialog(
            "Open a UVFITS file or a Measurement Set",
            filters=("Visibility data (*.uvf *.uvfits *.fits *.UVF *.UVFITS *.FITS table.dat)",
                     "All files (*)"))
        start = self.file_edit.text().strip()
        if start:
            dlg.setDirectory(os.path.dirname(os.path.normpath(start)) or start)

        def chosen(path):
            if os.path.basename(path) == "table.dat":
                path = os.path.dirname(path)
            self.file_edit.setText(path)
            if load:
                self.load()

        def entered(directory):
            # A Measurement Set is a folder: going into one means it.
            if _is_ms(directory):
                dlg.reject()
                chosen(directory)

        dlg.fileSelected.connect(chosen)
        dlg.directoryEntered.connect(entered)
        dlg.open()
        return dlg

    def _set_title(self):
        name = None if self.obs is None else self.obs.filename
        self.setWindowTitle("difmapy dashboard" + (f" ({name})" if name else ""))
        self.subtitle.setText(name or "")
        self.subtitle.setVisible(bool(name))

    def dragEnterEvent(self, ev):
        if _dropped(ev):
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        """A file, or the folder of a Measurement Set, dropped on the window is loaded - once whatever it was dragged from has been told."""
        ev.acceptProposedAction()
        QtCore.QTimer.singleShot(0, functools.partial(self.load, _dropped(ev)))

    # ---- actions --------------------------------------------------------

    def _run(self, label, fn, *args, applied=(), **kwargs):
        """Run a command of `difmapy.commands` with a busy cursor, report a failure instead of raising it, and bring the panels up to date. The fields named in `applied` show what is in effect again. Returns what the command did, or None on failure."""
        self._listen()
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        self.statusBar().showMessage(f"{label}...")
        QtWidgets.QApplication.processEvents()
        try:
            out = fn(*args, **kwargs)
        except Exception as exc:
            print(exc if isinstance(exc, UserError) else f"{label}: {exc}")
            self.statusBar().showMessage(f"{label} failed: {exc}")
            return None
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.statusBar().showMessage(f"{label}: done")
        self._typed.difference_update(applied)
        self.follow()
        return out

    def load(self, path=None, timeavg=None, freqavg=None):
        """Load a file into the dashboard, as `difmapy.load` does, and rebuild every plot for it. The arguments default to what the sidebar says; `timeavg` and `freqavg` take what `load` takes (a time with a unit, a channel count or "all")."""
        path = path or self.file_edit.text()
        self.file_edit.setText(os.fspath(path))
        obs = self._run("load", commands.load, path,
                        self.timeavg_edit.text() if timeavg is None else timeavg,
                        self.freqavg_edit.text() if freqavg is None else freqavg)
        if obs is not None:
            self.show_observation(obs)
        return obs

    def show_observation(self, obs):
        """Take over another observation: every plot is made anew, and `obs` and the commands of the Python tab and the prompt are of this one."""
        self.obs = obs
        if self.namespace is not None:
            from difmapy import cli

            cli.rebind(self.namespace, obs)
        self._typed.clear()
        self._set_title()
        for panel in self.panels:
            panel.rebuild()
        self._sync_controls()
        if self.on_load is not None:
            self.on_load(obs)

    def _fields(self, *keys):
        return {"applied": keys, **{key: self.field_edits[key].text() for key in keys}}

    def run_uvrange(self):
        """Image only the visibilities between the UV radii typed, and re-image."""
        return self._run("uvrange", commands.uvrange, self.obs, **self._fields("uvmin", "uvmax"))

    def run_uvtaper(self):
        """Taper the gridding weights with the value and radius typed, and re-image."""
        return self._run("uvtaper", commands.uvtaper, self.obs, **self._fields("value", "radius"))

    def run_mapsize(self):
        """Make the maps of the pixels and cell size typed (empty: chosen from the data), and re-image."""
        return self._run("mapsize", commands.mapsize, self.obs, **self._fields("npix", "cell"))

    def run_smartflag(self):
        """Run `smartflag` over all the data, with what its options say."""
        return self._run("smartflag", commands.smartflag, self.obs, use_phases=self.smart_phase_check.isChecked(),
                         antenna_sigma=self.smart_sigma_edit.text())

    def run_selfcal(self):
        """Self-calibrate with what its options say."""
        return self._run("selfcal", commands.selfcal, self.obs, phase=self.phase_check.isChecked(),
                         amp=self.amp_check.isChecked(), converge=self.converge_check.isChecked(),
                         solint=self.solint_edit.text())

    def run_gscale(self):
        """Run `gscale` with what its options say; with "Bayes" on, the Bayesian one over the source models chosen under it."""
        return self._run("gscale", commands.gscale, self.obs, float_scale=self.float_check.isChecked(),
                         bayes=self.bayes_check.isChecked(),
                         models=[name for name, cb in self.model_checks.items() if cb.isChecked()])

    def save_file(self, kind, path=None):
        """Save one product of the session (`kind` is a key of `SAVERS`). Without a `path` the platform's file dialog asks for one, and the file is written once it is chosen (None is returned then). Returns the path written, or None."""
        if self.obs is None:
            print("save: no data loaded")
            return None
        label, title, filt, *_ = SAVERS[kind]
        if path is None:
            dlg = self._file_dialog(title, save=True, filters=(filt,))
            if self.obs.path:
                dlg.setDirectory(os.path.dirname(os.path.normpath(os.fspath(self.obs.path))))
            dlg.selectFile(commands.default_name(self.obs, kind))
            dlg.fileSelected.connect(lambda p: self.save_file(kind, p))
            dlg.open()
            return None
        return self._run(f"save {label.lower()}", commands.save, self.obs, kind, path)

    # ---- keeping the panels in step ------------------------------------

    def _changed_in(self, _plot):
        """An embedded plot changed the data or the model: bring the others, and the controls, up to date."""
        self.sync()
        self._sync_controls()

    def sync(self, force=False):
        """Reload the plots on show that are out of date (with `force`, all of them); those in hidden tabs when next shown."""
        for panel in self.panels:
            panel.sync(force)

    def follow(self):
        """Catch up with whatever was done here, in the Python tab or at the prompt: another `obs`, or changes to the one there is."""
        if self.console is not None and self.console.running and not self.console.reading:
            return
        from difmapy.observation import Observation

        obs = (self.namespace or {}).get("obs")
        if isinstance(obs, Observation) and obs is not self.obs:
            self.show_observation(obs)
        self.sync()
        self._sync_controls()

    def reload(self):
        """Reload every plot (``r``, or the Reload all button)."""
        self.sync(force=True)

    def plots(self) -> list:
        """The embedded plots built so far."""
        return [p for panel in self.panels for p in panel.plots.values()]

    def key_help(self):
        return [("Ctrl+O", "open a file"),
                ("r / Ctrl+R", "reload every panel"),
                ("F11", "give the panel in use the whole window, or go back to all four (Esc)"),
                ("Ctrl+Alt+1 ... 4", "the same for the panel top left, top right, bottom left, bottom right"),
                ("", "click into a plot to use its own keys (h there lists them)")]

    def keyPressEvent(self, ev):
        key = ev.text().lower()
        if key == "r":
            self.reload()
        elif key == "h":
            self.toggle_help()
        elif ev.key() == QtCore.Qt.Key.Key_F11:
            self.expand(None if self.expanded is not None else self._panel_in_use())
        elif ev.key() == QtCore.Qt.Key.Key_Escape and self.expanded is not None:
            self.expand(None)
        # Nothing else: a stray q or z typed on a button must not close
        # the dashboard or move a plot it was not aimed at.

    def closeEvent(self, ev):
        if self.console is not None and self.console.reading:
            # A cell waits for something to be typed: it is stopped first, and the window closes once it has ended.
            self.console.ran.connect(self.close, QtCore.Qt.ConnectionType.QueuedConnection)
            self.console.stop_reading()
            ev.ignore()
            return
        self._timer.stop()
        _stop_listening(self._listener)
        if self.console is not None:
            self.console.shell.close()
        for plot in self.plots():
            plot.on_change = None
        super().closeEvent(ev)


def _is_ms(path) -> bool:
    """True for a Measurement Set: a folder holding a casacore table."""
    return os.path.isdir(path) and os.path.exists(os.path.join(path, "table.dat"))


def _dropped(ev) -> str | None:
    """The file dragged onto the window, or None."""
    return next((url.toLocalFile() for url in ev.mimeData().urls() if url.isLocalFile()), None)


def _tool_button(name, tip, slot=None, text=""):
    """A button of a bar, that runs `slot`. Its picture is in the style sheet, by `name`."""
    button = QtWidgets.QToolButton()
    button.setObjectName(name)
    button.setToolTip(tip)
    button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
    button.setAccessibleName(text or name)
    if text:
        button.setText(text)
        button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    if slot is not None:
        button.clicked.connect(lambda: slot())
    return button


def _stop_listening(listener, *_):
    """Take the output tab's `listener` off ``sys.stdout``, and give that back if nobody else is listening."""
    tee = sys.stdout
    if isinstance(tee, Tee) and listener in tee.listeners:
        tee.listeners.remove(listener)
        if not tee.listeners:
            sys.stdout = tee.original


def dashboard(obs=None, block=None, on_load=None, namespace=None):
    """Open the dashboard: every view of a session in one window, kept in step, with controls to load a file and calibrate it (see the module docstring and `Observation.dashboard`).

    Parameters
    ----------
    obs : Observation | None, default None
        The observation to show; ``None`` opens the dashboard empty, to load a file from it.
    block : bool | None, default None
        Wait until the window is closed. ``None`` blocks only when nothing else runs the Qt event loop: a plain script blocks, an IPython or Jupyter session does not.
    on_load : callable | None, default None
        Called with every observation the dashboard takes over: one loaded in it, or a new `obs` in its Python tab.
    namespace : dict | None, default None
        The names the Python tab works on, `obs` among them (the ``difmapy`` prompt gives its own); ``None``: `obs` and difmap's commands, bound to it.

    Returns
    -------
    Dashboard
        The dashboard window; its `obs` is the observation shown.
    """
    p = Dashboard(obs, on_load=on_load, namespace=namespace)
    run_if_needed(p, block)
    return p
