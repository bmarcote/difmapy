"""The dashboard: every view of a session in one window, kept in step.

Four panels: the time and frequency views of the visibilities (vplot, tplot, possm) top left, the uv-distance views and the gain corrections (radplot, projplot, corplot) top right, the map (mapplot) bottom left, and the controls bottom right - loading a file, the calibration commands and the smart flagger, the UV range, the taper and the map size; an output tab that shows everything the session prints, with buttons to save its products; and a Python tab, an interactive session on the observation shown (`difmapy.plots.console`). The button at the right of a panel's tabs gives it the whole window, and gives the window back.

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
        # The UV range and taper are set in the Main tab, so the map goes without its own copy of those fields.
        "map": (("mapplot", lambda o: MapPlot(o, uv_controls=False)),),
    }


class _PlotPanel(QtWidgets.QTabWidget):
    """One panel of the dashboard: a tab per plot, each built the first time it is shown."""

    def __init__(self, dash, specs):
        super().__init__()
        self.dash = dash
        self.specs = list(specs)
        #: tab index -> the embedded plot, once built
        self.plots: dict[int, PlotWindow] = {}
        #: tab index -> the data for which its plot could not be built
        self._failed: dict = {}
        #: Out of sight (another panel has the window): it catches up when it is back.
        self.paused = False
        # Native tabs (a segmented control) in the macOS app; the flat
        # document-mode bar, which the web style underlines, elsewhere.
        self.setDocumentMode(not style.native_controls())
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

    def _note(self, index, text):
        """Say in tab `index` why there is no plot, and leave it at that until the data change."""
        note = QtWidgets.QLabel(text)
        note.setWordWrap(True)
        note.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._put(index, note)
        self._failed[index] = self._data()

    def _build(self, index):
        """Build the plot of tab `index` for the dashboard's observation (or a note asking for one)."""
        if self.dash.obs is None:
            self._note(index, "No data loaded: choose a file in the Main tab.")
            return
        label, make = self.specs[index]
        try:
            plot = make(self.dash.obs)
        except Exception as exc:  # e.g. corplot before any calibration
            print(f"dashboard: {label} could not be drawn: {exc}")
            self._note(index, f"{label}: {exc}")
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

    `obs` may be None: the plots then wait for a file to be loaded, from the Main or the Python tab. `on_load` is called with each observation loaded. `namespace` is the dict of names the Python tab works on - the ``difmapy`` prompt gives its own - or None for one of its own: `obs` and difmap's commands, bound to it.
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
        self.map_panel = _PlotPanel(self, factories["map"])
        self.panels = (self.time_panel, self.uv_panel, self.map_panel)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setObjectName("dashboardControls")
        self.tabs.setDocumentMode(not style.native_controls())
        self.tabs.addTab(self._make_main(), "Main")
        self.tabs.addTab(self._make_output(), "Output")
        self.python_page = QtWidgets.QWidget()
        self.python_page.setObjectName("controlsPage")
        self.tabs.addTab(self.python_page, "Python")
        self.tabs.currentChanged.connect(lambda _index: self._tab_shown())
        self.apply_style()

        top = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        top.addWidget(self.time_panel)
        top.addWidget(self.uv_panel)
        bottom = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        bottom.addWidget(self.map_panel)
        bottom.addWidget(self.tabs)
        rows = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        rows.addWidget(top)
        rows.addWidget(bottom)
        self._splitters = (rows, top, bottom)
        for s in self._splitters:
            s.setChildrenCollapsible(False)
        self.setCentralWidget(rows)
        w, h = self.width(), self.height()
        top.setSizes([w // 2, w // 2])
        bottom.setSizes([w // 2, w // 2])
        rows.setSizes([h // 2, h // 2])

        #: The panel that has the whole window, or None, and the sizes to give back.
        self.expanded = None
        self._sizes = None
        self.expand_buttons = {}
        for tabs in (*self.panels, self.tabs):
            button = QtWidgets.QToolButton()
            button.setObjectName("expand")  # its picture is in the style sheet
            button.setCheckable(True)
            button.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            button.setToolTip("give this panel the whole window, or go back to all four (F11; Esc goes back)")
            button.clicked.connect(lambda _on, t=tabs: self.expand(None if self.expanded is t else t))
            tabs.setCornerWidget(button)
            self.expand_buttons[tabs] = button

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
        self.sync()
        self.statusBar().showMessage(
            "the panels follow each other: flag, clean or fit in one and the rest reload | "
            "F11: one panel in the whole window | r: reload all")

    # ---- the controls -------------------------------------------------

    def _make_main(self):
        """The Main tab: cards of controls, each action's options under its button."""
        page = QtWidgets.QWidget()
        page.setObjectName("controlsPage")
        scroll = QtWidgets.QScrollArea()
        scroll.setObjectName("controlsScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        body = QtWidgets.QWidget()
        body.setObjectName("controlsBody")
        col = QtWidgets.QVBoxLayout(body)
        col.setContentsMargins(14, 10, 14, 14)
        col.setSpacing(10)

        # -- data --
        col.addWidget(_section("DATA"))
        data, lay = _card()
        row = QtWidgets.QHBoxLayout()
        self.file_button = QtWidgets.QPushButton("File\u2026")
        self.file_button.setObjectName("action")
        self.file_button.setToolTip("choose a UVFITS file, or a Measurement Set (a folder ending in .ms)")
        self.file_button.clicked.connect(lambda: self._browse())
        row.addWidget(self.file_button)
        self.file_edit = QtWidgets.QLineEdit()
        self.file_edit.setPlaceholderText("a UVFITS file or a Measurement Set")
        if self.obs is not None and self.obs.path:
            self.file_edit.setText(os.fspath(self.obs.path))
        row.addWidget(self.file_edit, 1)
        lay.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        self.timeavg_edit = QtWidgets.QLineEdit()
        self.timeavg_edit.setPlaceholderText("none (e.g. 10s, 2min)")
        self.freqavg_edit = QtWidgets.QLineEdit()
        self.freqavg_edit.setPlaceholderText('none (channels, or "all")')
        row.addLayout(_labelled("Time average", self.timeavg_edit), 1)
        row.addLayout(_labelled("Frequency average", self.freqavg_edit), 1)
        self.load_button = QtWidgets.QPushButton("Load")
        self.load_button.setObjectName("primary")
        self.load_button.setDefault(True)
        if style.native_controls():
            self.file_button.setDefault(True)
            self.file_button.setAutoDefault(False)
        self.load_button.clicked.connect(lambda: self.load())
        row.addWidget(self.load_button, 0, QtCore.Qt.AlignmentFlag.AlignBottom)
        lay.addLayout(row)
        col.addWidget(data)

        # -- calibration and flagging: one card per command, its options under it --
        col.addWidget(_section("CALIBRATION AND FLAGGING"))
        cal = QtWidgets.QHBoxLayout()
        cal.setSpacing(10)
        card, lay, self.selfcal_button = _action_card("Selfcal", self.run_selfcal)
        self.phase_check = QtWidgets.QCheckBox("Phase")
        self.phase_check.setChecked(True)
        self.amp_check = QtWidgets.QCheckBox("Amplitude")
        checks = QtWidgets.QHBoxLayout()
        checks.addWidget(self.phase_check)
        checks.addWidget(self.amp_check)
        checks.addStretch(1)
        lay.addLayout(checks)
        # selfcal(converge=True): alternate with modelfit until the fit
        # stops improving. It needs a model with free parameters; with
        # CLEAN components alone, one selfcal round is run instead.
        self.converge_check = QtWidgets.QCheckBox("Converge with modelfit")
        self.converge_check.setChecked(True)
        self.converge_check.setToolTip(
            "alternate selfcal and modelfit until the model-data fit stops improving "
            "(needs fitted components; a CLEAN-only model gets one selfcal round)")
        checks = QtWidgets.QHBoxLayout()
        checks.addWidget(self.converge_check)
        checks.addStretch(1)
        lay.addLayout(checks)
        self.solint_edit = QtWidgets.QLineEdit()
        self.solint_edit.setPlaceholderText('per integration ("30s", "scan")')
        lay.addLayout(_labelled("Solution interval", self.solint_edit))
        lay.addStretch(1)
        cal.addWidget(card, 1)
        # Gscale; with Bayes ticked, the Bayesian gscale over the source models ticked under it.
        card, lay, self.gscale_button = _action_card("Gscale", self.run_gscale)
        # Off by default, as gscale's own default (difmap's): with a model made from these data, a floating
        # scale lets any flux the model misses pull the data down.
        self.float_check = QtWidgets.QCheckBox("Float scale")
        self.float_check.setChecked(False)
        self.float_check.setToolTip("let the flux scale float onto the model's instead of keeping the data's "
                                    "(only for a model whose flux density you trust more than the a-priori calibration)")
        lay.addWidget(self.float_check)
        self.bayes_check = QtWidgets.QCheckBox("Bayes")
        self.bayes_check.setToolTip(
            "Bayesian gscale (gscale(bayes=True)): each station left out of the source model in turn, the source "
            "models ticked below compared, and the corrections shrunk towards the a-priori calibration")
        lay.addWidget(self.bayes_check)
        grid = QtWidgets.QGridLayout()
        grid.setContentsMargins(18, 0, 0, 0)
        self.model_checks = {}
        for i, (name, on) in enumerate(BAYES_MODELS):
            cb = QtWidgets.QCheckBox(name.capitalize().replace("Gauss", "Gauss "))
            cb.setChecked(on)
            cb.setEnabled(False)
            grid.addWidget(cb, i // 2, i % 2)
            self.model_checks[name] = cb
        self.bayes_check.toggled.connect(
            lambda on: [cb.setEnabled(on) for cb in self.model_checks.values()])
        lay.addLayout(grid)
        lay.addStretch(1)
        cal.addWidget(card, 1)

        # Smart flag: all the data (a box in a plot, after Shift+S, does it for a selection).
        card, lay, self.smartflag_button = _action_card("Smart flag", self.run_smartflag)
        self.smartflag_button.setToolTip(
            "smartflag: find the antennas (and baselines) whose data depart from the rest, in all the data, "
            "and flag them over the time of the fault")
        self.smart_phase_check = QtWidgets.QCheckBox("Test phases")
        self.smart_phase_check.setChecked(True)
        self.smart_phase_check.setToolTip("test the phases as well as the amplitudes (untick for amplitudes only)")
        lay.addWidget(self.smart_phase_check)
        self.smart_sigma_edit = QtWidgets.QLineEdit()
        self.smart_sigma_edit.setPlaceholderText("5")
        self.smart_sigma_edit.setToolTip("threshold of an antenna's combined statistic, in Gaussian sigmas")
        self.smart_sigma_edit.returnPressed.connect(lambda: self.run_smartflag())
        lay.addLayout(_labelled("Antenna sigma", self.smart_sigma_edit))
        hint = QtWidgets.QLabel("all the data; Shift+S and a box in vplot or radplot flags a selection")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        lay.addStretch(1)
        cal.addWidget(card, 1)
        col.addLayout(cal)

        # -- imaging: the UV range and the taper (in M-lambda unless a unit is typed, "500k") and the map; the
        # button, or Enter in a field, applies --
        col.addWidget(_section("IMAGING"))
        img = QtWidgets.QHBoxLayout()
        img.setSpacing(10)
        self.field_edits = {}
        # Fields typed into but not applied yet: the periodic sync must not overwrite them.
        self._typed = set()

        def field_card(name, apply, fields, note):
            card, lay, button = _action_card(name, apply)
            row = QtWidgets.QHBoxLayout()
            for key, label, placeholder, tip in fields:
                e = QtWidgets.QLineEdit()
                e.setPlaceholderText(placeholder)
                e.setToolTip(tip)
                e.returnPressed.connect(lambda: apply())
                e.textEdited.connect(lambda _text, k=key: self._typed.add(k))
                self.field_edits[key] = e
                row.addLayout(_labelled(label, e), 1)
            lay.addLayout(row)
            hint = QtWidgets.QLabel(note)
            hint.setObjectName("hint")
            hint.setWordWrap(True)
            lay.addWidget(hint)
            lay.addStretch(1)
            img.addWidget(card, 1)
            return button

        units = "M\u03bb, or with a unit: 500k, 2e7 lambda"
        self.uvrange_button = field_card("UV range", self.run_uvrange, (
            ("uvmin", "Min", "0", "shortest UV radius imaged: M-lambda, or with a unit (500k)"),
            ("uvmax", "Max", "no limit", "longest UV radius imaged; empty for no limit")), units)
        self.uvtaper_button = field_card("Taper", self.run_uvtaper, (
            ("value", "Value", "none", "the taper at the radius, between 0 and 1 (default 0.5); empty for no taper"),
            ("radius", "Radius", "", "UV radius where the taper falls to the value: M-lambda, or with a unit")), units)
        self.mapsize_button = field_card("Map size", self.run_mapsize, (
            ("npix", "Pixels", "automatic", "pixels a side, a multiple of 4 (powers of 2 are fastest); "
                                            "or width x height, 2048x1024"),
            ("cell", "Cell (mas)", "automatic", "size of a pixel in mas: a few of them should fit across the beam")),
            "an empty field is chosen from the data")
        col.addLayout(img)
        self._sync_fields()

        col.addStretch(1)
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        reload_all = QtWidgets.QPushButton("Reload all")
        reload_all.setToolTip("read the data again in every panel")
        reload_all.clicked.connect(lambda: self.reload())
        row.addWidget(reload_all)
        col.addLayout(row)
        scroll.setWidget(body)
        outer = QtWidgets.QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        return page

    def _sync_fields(self):
        """Show the observation's UV range, taper and map size in the Main tab, so that a change made in the map panel or in Python shows here too. A field typed into is left alone until its card is applied (`_typed`), not only while it has the focus: moving to the next field, or to the button, must not wipe what was typed."""
        if self.obs is None:
            return
        for key, text in commands.fields(self.obs).items():
            e = self.field_edits[key]
            if key not in self._typed and not e.hasFocus() and e.text() != text:
                e.setText(text)

    def _make_output(self):
        """The Output tab: what the session prints, and the buttons that save its products."""
        page = QtWidgets.QWidget()
        page.setObjectName("controlsPage")
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(14, 10, 14, 14)
        lay.setSpacing(8)
        self.output = QtWidgets.QPlainTextEdit()
        self.output.setObjectName("output")
        self.output.setReadOnly(True)
        self.output.setFont(QtGui.QFontDatabase.systemFont(
            QtGui.QFontDatabase.SystemFont.FixedFont))
        lay.addWidget(self.output, 1)
        lay.addWidget(_section("SAVE:"))
        card, inner = _card()
        buttons = QtWidgets.QGridLayout()
        buttons.setSpacing(8)
        self.save_buttons = {}
        for i, (kind, (label, *_)) in enumerate(SAVERS.items()):
            b = QtWidgets.QPushButton(label)
            b.clicked.connect(lambda _=False, k=kind: self.save_file(k))
            buttons.addWidget(b, i // 4, i % 4)
            self.save_buttons[kind] = b
        inner.addLayout(buttons)
        lay.addWidget(card)
        return page

    def _tab_shown(self):
        """The Python tab starts its session when it is first opened."""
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
            lay.setContentsMargins(14, 10, 14, 14)
            lay.addWidget(self.console)
        self.console.setFocus()

    def expand(self, panel=None):
        """Give the whole window to `panel` (one of `panels`, or `tabs`), whichever of its tabs is shown; None shows all four again, as they were. The others are left alone meanwhile, and catch up when they are back."""
        rows, top, bottom = self._splitters
        if self.expanded is None and panel is not None:
            self._sizes = [s.sizes() for s in self._splitters]
        for tabs, button in self.expand_buttons.items():
            tabs.setVisible(panel in (None, tabs))
            button.setChecked(tabs is panel)
        top.setVisible(panel in (None, self.time_panel, self.uv_panel))
        bottom.setVisible(panel in (None, self.map_panel, self.tabs))
        if panel is None and self._sizes is not None:
            for splitter, sizes in zip(self._splitters, self._sizes):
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

    def _browse(self):
        """Choose the file to load with the platform's own dialog: a UVFITS file, or a Measurement Set - entering the MS folder accepts it, as does choosing the ``table.dat`` inside it."""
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

        def entered(directory):
            # A Measurement Set is a folder: going into one means it.
            if _is_ms(directory):
                dlg.reject()
                self.file_edit.setText(directory)

        dlg.fileSelected.connect(chosen)
        dlg.directoryEntered.connect(entered)
        dlg.open()
        return dlg

    def _set_title(self):
        name = None if self.obs is None else self.obs.filename
        self.setWindowTitle("difmapy dashboard" + (f" ({name})" if name else ""))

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
        """Load a file into the dashboard, as `difmapy.load` does, and rebuild every plot for it. The arguments default to what the Main tab holds; `timeavg` and `freqavg` take what `load` takes (a time with a unit, a channel count or "all")."""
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
        self._sync_fields()
        if self.on_load is not None:
            self.on_load(obs)

    def _fields(self, *keys):
        return {"applied": keys, **{key: self.field_edits[key].text() for key in keys}}

    def run_uvrange(self):
        """Image only the visibilities between the UV radii of the UV range card, and re-image."""
        return self._run("uvrange", commands.uvrange, self.obs, **self._fields("uvmin", "uvmax"))

    def run_uvtaper(self):
        """Taper the gridding weights with the Taper card's value and radius, and re-image."""
        return self._run("uvtaper", commands.uvtaper, self.obs, **self._fields("value", "radius"))

    def run_mapsize(self):
        """Make the maps of the Map size card's pixels and cell size (empty: chosen from the data), and re-image."""
        return self._run("mapsize", commands.mapsize, self.obs, **self._fields("npix", "cell"))

    def run_smartflag(self):
        """Run `smartflag` over all the data, with what the Smart flag card says."""
        return self._run("smartflag", commands.smartflag, self.obs, use_phases=self.smart_phase_check.isChecked(),
                         antenna_sigma=self.smart_sigma_edit.text())

    def run_selfcal(self):
        """Self-calibrate with what the Selfcal card says."""
        return self._run("selfcal", commands.selfcal, self.obs, phase=self.phase_check.isChecked(),
                         amp=self.amp_check.isChecked(), converge=self.converge_check.isChecked(),
                         solint=self.solint_edit.text())

    def run_gscale(self):
        """Run `gscale` with what the Gscale card says; with "Bayes" ticked, the Bayesian one over the source models ticked under it."""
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
        """An embedded plot changed the data or the model: bring the others up to date."""
        self.sync()

    def sync(self, force=False):
        """Reload the plots on show that are out of date (with `force`, all of them); those in hidden tabs when next shown."""
        for panel in self.panels:
            panel.sync(force)

    def follow(self):
        """Catch up with whatever was done here, in the Python tab or at the prompt: another `obs`, or changes to the one there is."""
        if self.console is not None and self.console.running:
            return
        from difmapy.observation import Observation

        obs = (self.namespace or {}).get("obs")
        if isinstance(obs, Observation) and obs is not self.obs:
            self.show_observation(obs)
        self.sync()
        self._sync_fields()

    def reload(self):
        """Reload every plot (``r``, or the Reload all button)."""
        self.sync(force=True)

    def plots(self) -> list:
        """The embedded plots built so far."""
        return [p for panel in self.panels for p in panel.plots.values()]

    def key_help(self):
        return [("r", "reload every panel"),
                ("F11", "give the panel in use the whole window, or go back to all four (Esc)"),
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


def _section(text):
    """A small capitalised heading over a group of cards."""
    lbl = QtWidgets.QLabel(text)
    lbl.setObjectName("sectionTitle")
    return lbl


def _card():
    """A rounded card, and the layout to fill it with."""
    frame = QtWidgets.QFrame()
    frame.setObjectName("card")
    style.add_shadow(frame)
    lay = QtWidgets.QVBoxLayout(frame)
    lay.setContentsMargins(14, 12, 14, 12)
    lay.setSpacing(8)
    return frame, lay


def _action_card(name, slot):
    """A card headed by the button that runs `slot`; the options go under it. Returns (card, layout, button)."""
    frame, lay = _card()
    button = QtWidgets.QPushButton(name)
    button.setObjectName("action")
    if style.native_controls():
        # macOS draws a default button in the accent colour: the actions
        # stand out as in the web style, without grey bars.
        button.setDefault(True)
        button.setAutoDefault(False)
    button.clicked.connect(lambda: slot())
    lay.addWidget(button)
    return frame, lay, button


def _labelled(text, widget):
    """`widget` with a small caption above it."""
    box = QtWidgets.QVBoxLayout()
    box.setSpacing(3)
    lbl = QtWidgets.QLabel(text)
    lbl.setObjectName("hint")
    box.addWidget(lbl)
    box.addWidget(widget)
    return box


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
        The observation to show; ``None`` opens the dashboard empty, to load a file from its Main tab.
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
