"""The dashboard: its panels, keeping them in step, and its controls."""

import os
import sys

import numpy as np
import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["QT_QPA_PLATFORMTHEME"] = ""

pg = pytest.importorskip("pyqtgraph")

import difmapy
from difmapy.plots.dashboard import Dashboard
from difmapy.plots.diagnostics import PossmPlot, TPlot
from difmapy.plots.mapplot import MapPlot
from difmapy.plots.points import RadPlot, VPlot


@pytest.fixture()
def obs(uvfits_file):
    o = difmapy.load(uvfits_file)
    o.mapsize(256, 0.25)
    return o


@pytest.fixture()
def dash(obs):
    d = Dashboard(obs)
    yield d
    d.close()


def test_panels_hold_the_plots_in_tabs(dash):
    """vplot/tplot/possm top left, radplot/projplot/corplot top right,
    mapplot bottom left, Output/Python bottom right; each plot is built
    when its tab is first shown, and embedded rather than a window."""
    assert [dash.time_panel.tabText(i) for i in range(3)] == ["vplot", "tplot", "possm"]
    assert [dash.uv_panel.tabText(i) for i in range(3)] == ["radplot", "projplot", "corplot"]
    assert [dash.tabs.tabText(i) for i in range(2)] == ["Output", "Python"]
    built = dash.plots()
    assert [type(p) for p in built] == [VPlot, RadPlot, MapPlot]
    for p in built:
        assert p.embedded and p.parent() is not None and not p.isWindow()
    dash.time_panel.setCurrentIndex(1)
    dash.time_panel.setCurrentIndex(2)
    dash.uv_panel.setCurrentIndex(1)
    kinds = {type(p) for p in dash.plots()}
    assert {TPlot, PossmPlot} <= kinds
    assert dash.uv_panel.current_plot().projection == 0.0
    assert "synth" in dash.windowTitle()


def test_defaults_of_the_controls(dash):
    assert dash.phase_check.isChecked() and not dash.amp_check.isChecked()
    assert not dash.float_check.isChecked()      # gscale's own default
    assert not dash.bayes_check.isChecked()
    assert {k: cb.isChecked() for k, cb in dash.model_checks.items()} == {
        "clean": False, "gauss1": True, "gauss2": True, "gauss3": True}


def test_a_flag_edit_reloads_the_other_panels(dash, obs):
    """Flagging in vplot reloads the plots on show elsewhere at once, and
    the ones in hidden tabs when they are next shown."""
    dash.time_panel.setCurrentIndex(1)            # build tplot ...
    dash.time_panel.setCurrentIndex(0)            # ... and hide it again
    vplot = dash.time_panel.current_plot()
    radplot = dash.uv_panel.current_plot()
    mapplot = dash.map_panel.current_plot()
    tplot = dash.time_panel.plots[1]
    revs = {id(p): p._revision for p in (vplot, radplot, mapplot, tplot)}
    good = int((radplot._data["wt"] > 0).sum())
    d = vplot._data
    idx = np.nonzero((d["group"] == 0) & (d["wt"] > 0))[0][:5]
    vplot._edit_points(idx, True)
    assert int((radplot._data["wt"] > 0).sum()) < good
    assert radplot._revision > revs[id(radplot)]
    assert mapplot._revision > revs[id(mapplot)]
    assert tplot._revision == revs[id(tplot)]    # hidden: not yet
    assert tplot.outdated() and not radplot.outdated()
    dash.time_panel.setCurrentIndex(1)
    assert tplot._revision > revs[id(tplot)]


def test_clean_in_the_map_updates_the_model_elsewhere(dash, obs):
    radplot = dash.uv_panel.current_plot()
    assert not radplot.has_model()
    obs.add_window(-10, 10, -10, 10)
    dash.map_panel.current_plot().run_clean()
    assert radplot.has_model()


def test_calibration_buttons(dash, obs):
    """Selfcal and Gscale (Bayes or not) refuse to run without a model (it
    would poison the gains), and run with what the cards say once there is
    one; everything printed shows in the Output tab."""
    dash.run_selfcal()
    assert "no model yet" in dash.output.toPlainText()
    assert not np.asarray(obs._core.gains_used()).any()
    obs.addcmp(2.5, 4.0, -2.5)
    dash.solint_edit.setText("scan")
    res = dash.run_selfcal()
    assert res["nbins"] > 0
    assert "selfcal: phase" in dash.output.toPlainText()
    dash.amp_check.setChecked(False)
    dash.phase_check.setChecked(False)
    assert dash.run_selfcal() is None
    assert "tick phase, amplitude or both" in dash.output.toPlainText()
    res = dash.run_gscale()
    assert set(res["gains"]) == set(obs.antennas)
    # The source models are Bayes options: off with it, on once it is ticked.
    assert not any(cb.isEnabled() for cb in dash.model_checks.values())
    dash.bayes_check.setChecked(True)
    assert all(cb.isEnabled() for cb in dash.model_checks.values())
    for cb in dash.model_checks.values():
        cb.setChecked(False)
    assert dash.run_gscale() is None
    assert "gscale: tick at least one source model for Bayes" in dash.output.toPlainText()


def test_load_rebuilds_every_plot(dash, uvfits_file, scanned_uvfits_file):
    """A file loaded from the sidebar, with averaging, replaces the
    observation and every plot; on_load hears about it."""
    seen = []
    dash.on_load = seen.append
    old = dash.plots()
    dash.timeavg_edit.setText("60s")
    new = dash.load(scanned_uvfits_file[0])
    assert new is dash.obs and seen == [new]
    assert new._aver_time == 60.0
    assert all(p.obs is new for p in dash.plots())
    assert not set(map(id, dash.plots())) & set(map(id, old))
    assert dash.load("/no/such/file.uvf") is None
    assert dash.obs is new


def test_save_buttons_write_files(dash, obs, tmp_path):
    obs.addcmp(2.5, 4.0, -2.5)
    for kind, name in (("clean", "c.fits"), ("dirty", "d.fits"), ("beam", "b.fits"),
                       ("model", "m.mod"), ("uvfits", "v.uvf")):
        path = str(tmp_path / name)
        assert dash.save_file(kind, path) == path
        assert os.path.exists(path)
    dash.save_file("session", str(tmp_path / "sess"))
    assert os.path.exists(tmp_path / "sess.uvf")


def test_empty_dashboard_and_stdout_restored(uvfits_file):
    """With no observation the plots wait for one; closing the dashboard
    gives sys.stdout back."""
    before = sys.stdout
    d = Dashboard(None)
    assert sys.stdout is not before
    assert d.plots() == []
    d.load(uvfits_file)
    assert d.plots()
    d.close()
    assert sys.stdout is before


def test_q_does_not_close_an_embedded_plot(dash):
    from pyqtgraph.Qt import QtCore, QtGui

    p = dash.time_panel.current_plot()
    p.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, 0,
                                    QtCore.Qt.KeyboardModifier.NoModifier, "q"))
    assert p.isVisibleTo(dash)


def test_cli_dashboard_rebinds_the_session(uvfits_file, scanned_uvfits_file):
    """dashboard() at the prompt opens on obs; a file loaded in it becomes
    the session's obs, and the commands act on it."""
    from difmapy import cli

    ns = cli.make_namespace(difmapy.load(uvfits_file))
    d = ns["dashboard"](block=False)
    assert d.obs is ns["obs"]
    new = d.load(scanned_uvfits_file[0])
    assert ns["obs"] is new
    assert ns["clean"].__self__ is new
    d.close()


def test_file_button_opens_a_native_dialog_without_blocking(dash, tmp_path):
    """Choose... opens the platform's dialog asynchronously (the static
    helpers run a nested modal loop, which IPython's input hook on macOS
    ends at once); a table.dat inside a Measurement Set, or entering the
    MS folder, picks the MS. Open, in the toolbar, loads it at once."""
    from pyqtgraph.Qt import QtWidgets

    labels = {b.text() for b in dash.findChildren(QtWidgets.QPushButton)}
    assert "Choose…" in labels
    dlg = dash._browse()
    assert dlg.isVisible() and not dlg.testOption(
        QtWidgets.QFileDialog.Option.DontUseNativeDialog)
    ms = tmp_path / "x.ms"
    ms.mkdir()
    (ms / "table.dat").write_bytes(b"")
    dlg.fileSelected.emit(str(ms / "table.dat"))
    assert dash.file_edit.text() == str(ms)
    dash.file_edit.setText("")
    dlg = dash._browse()
    dlg.directoryEntered.emit(str(ms))
    assert dash.file_edit.text() == str(ms) and not dlg.isVisible()
    loaded = []
    dash.load = lambda path=None: loaded.append(path or dash.file_edit.text())
    dash.open_button.click()
    dash._dialog.fileSelected.emit("/a/b.uvf")
    dash._dialog.reject()
    assert loaded == ["/a/b.uvf"]


def test_a_file_dropped_on_the_window_is_loaded(dash):
    from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

    loaded = []
    dash.load = loaded.append
    data = QtCore.QMimeData()
    Q = QtCore.Qt
    for urls, want in ((["https://example.org/x.uvf"], []), (["file:///a/b%20c.uvf"], ["/a/b c.uvf"])):
        data.setUrls([QtCore.QUrl(u) for u in urls])
        enter = QtGui.QDragEnterEvent(QtCore.QPoint(5, 5), Q.DropAction.CopyAction, data, Q.MouseButton.LeftButton,
                                      Q.KeyboardModifier.NoModifier)
        enter.ignore()
        dash.dragEnterEvent(enter)
        assert enter.isAccepted() == bool(want)
        if want:
            dash.dropEvent(QtGui.QDropEvent(QtCore.QPointF(5, 5), Q.DropAction.CopyAction, data,
                                            Q.MouseButton.LeftButton, Q.KeyboardModifier.NoModifier))
        QtWidgets.QApplication.processEvents()
        assert loaded == want


def test_all_the_commands_are_in_the_sidebar(dash, obs):
    """The groups of the macOS app's inspector, in its order and its words (packaging/macos/app/Views.swift); the toolbar opens, saves and hides it."""
    import re

    from pyqtgraph.Qt import QtWidgets

    def texts(kind, name=""):
        return [w.text() for w in dash.sidebar.findChildren(kind, name)]

    groups = ["Data", "Self-calibration", "Gain scale", "Flagging", "Imaging", "Map size"]
    assert texts(QtWidgets.QLabel, "groupTitle") == groups
    buttons = ["Load", "Selfcal", "Gscale", "Smart Flag", "Apply UV Range", "Apply Taper", "Apply Map Size"]
    assert texts(QtWidgets.QPushButton) == ["Choose…", *buttons]
    swift = os.path.join(os.path.dirname(__file__), "..", "packaging", "macos", "app", "Views.swift")
    if os.path.exists(swift):
        app = open(swift, encoding="utf-8").read()
        app = app[app.index("struct ControlsForm"):app.index("struct ActionRow")]
        assert re.findall(r'SectionTitle\("([^"]+)"\)', app) == groups
        assert re.findall(r'ActionRow\(title: "([^"]+)"', app) == buttons
        labels = re.findall(r'(?:Toggle|TextField|LabeledContent)\("([^"]+)"', app)
        rows = [r.label.text() for r in dash.sidebar.findChildren(QtWidgets.QFrame) if hasattr(r, "label")]
        assert labels == [r for r in rows if r and r not in {label for _, label, _ in difmapy.commands.BAYES_MODELS}]
    assert [a.text() for a in dash.save_menu.actions()] == [f"{label}…" for label, *_ in difmapy.commands.SAVERS.values()]
    assert dash.map_panel.current_plot().uv_edits == {}
    dash.sidebar_button.click()
    assert dash.sidebar.isHidden()
    dash.sidebar_button.click()
    assert not dash.sidebar.isHidden()


def test_the_controls_say_what_can_be_done(obs, uvfits_file):
    """Without data there is only a file to open; without a model, no calibration. A line on the data and one on the model follow them."""
    from pyqtgraph.Qt import QtCore, QtTest

    d = Dashboard()
    calibrate = d.selfcal_button, d.gscale_button
    others = d.smartflag_button, d.uvrange_button, d.uvtaper_button, d.mapsize_button, d.save_button
    assert not any(b.isEnabled() for b in (*calibrate, *others, d.load_button))
    assert d.about["model"].parentWidget().isHidden() and d.selfcal_group.footer.isHidden()
    d.file_edit.setText(str(uvfits_file))
    assert d.load_button.isEnabled()
    d.show_observation(obs)
    assert all(b.isEnabled() for b in others) and not any(b.isEnabled() for b in calibrate)
    assert d.about["model"].text() == "none" and not d.selfcal_group.footer.isHidden()
    assert f"{len(obs.antennas)} stations" in d.about["observation"].text()
    obs.addcmp(2.5, 4.0, -2.5)
    d.follow()
    assert all(b.isEnabled() for b in calibrate) and d.selfcal_group.footer.isHidden()
    assert d.about["model"].text() == "1 component, 2.5 Jy"
    # A click anywhere on the row of a switch turns it, once.
    d.show()
    row = d.amp_check.parentWidget()
    QtTest.QTest.mouseClick(row.label, QtCore.Qt.MouseButton.LeftButton)
    assert d.amp_check.isChecked()
    QtTest.QTest.mouseClick(d.amp_check, QtCore.Qt.MouseButton.LeftButton)
    assert not d.amp_check.isChecked()
    d.close()


def test_save_without_a_path_asks_with_a_native_dialog(dash, obs, tmp_path):
    obs.addcmp(2.5, 4.0, -2.5)
    assert dash.save_file("model") is None          # the dialog is open, nothing written yet
    dlg = dash._dialog
    assert dlg.isVisible()
    path = str(tmp_path / "chosen.mod")
    dlg.fileSelected.emit(path)
    assert os.path.exists(path)
    dlg.reject()


def test_output_survives_an_ascii_stdout(obs, monkeypatch):
    """A modelfit report has "±" in it. Printed through the dashboard onto
    an ASCII stdout it raised UnicodeEncodeError, which mapplot's fit took
    for a failed fit - and undid the fit. Now the text reaches the Output
    tab whole, the stream gets an escape, and the fit stands."""
    import io

    raw = io.BytesIO()
    ascii_out = io.TextIOWrapper(raw, encoding="ascii")
    monkeypatch.setattr(sys, "stdout", ascii_out)
    d = Dashboard(obs)
    mp = d.map_panel.current_plot()
    mp.verbose = True
    mp._placed = [dict(type="gauss", flux=2.0, x=4.0, y=-2.5, major=0.5, ratio=1.0, phi=0.0,
                       freepar=difmapy.observation._free_mask(["flux", "pos", "major"]))]
    res = mp.run_modelfit()
    assert res is not None and res["converged"]
    assert len(obs.model) == 1 and obs.model[0]["flux"] == pytest.approx(2.5, rel=0.01)
    assert "±" in d.output.toPlainText()
    ascii_out.flush()
    assert b"\\xb1" in raw.getvalue()
    d.close()


def test_selfcal_converges_with_modelfit_by_default(dash, obs):
    """The Selfcal card alternates selfcal and modelfit until the fit
    converges (selfcal(converge=True)) when the model has components to
    fit; a CLEAN-only model, which modelfit cannot vary, gets one round."""
    assert dash.converge_check.isChecked()
    obs.addcmp(2.0, 4.0, -2.5, type="gauss", major=0.5, free=["flux", "pos", "major"])
    res = dash.run_selfcal()
    assert "converged" in res and res["niter"] >= 2 and "history" in res
    assert "alternating with modelfit" in dash.output.toPlainText()

    obs.clearmodel()
    obs.addcmp(2.5, 4.0, -2.5)                      # fixed: nothing to fit
    res = dash.run_selfcal()
    assert res is not None and "history" not in res
    assert "running one selfcal round" in dash.output.toPlainText()

    dash.converge_check.setChecked(False)
    obs.clearmodel()
    obs.addcmp(2.0, 4.0, -2.5, type="gauss", major=0.5, free=["flux"])
    assert "history" not in dash.run_selfcal()


def test_map_size_card(dash, obs):
    """The Map size card: pixels and cell size of every later image. An empty field is chosen from the data; what makes no sense is refused, and leaves the map as it was."""
    mp = dash.map_panel.current_plot()
    npix, cell = dash.field_edits["npix"], dash.field_edits["cell"]
    assert (npix.text(), cell.text()) == ("256", "0.25")
    radplot = dash.uv_panel.current_plot()
    revs = mp._revision, radplot._revision
    npix.setText("512")
    cell.setText("0.1 mas")
    dash.mapsize_button.click()
    assert obs.dmap.shape == (512, 512) and mp.img.image.shape == (512, 512)
    assert obs.extent[0] == pytest.approx(25.6)
    assert (npix.text(), cell.text()) == ("512", "0.1")
    assert mp._revision > revs[0] and radplot._revision == revs[1]     # only the map is made again
    assert "512x512 pixels of 0.1 mas, a field of 51.2 x 51.2 mas" in dash.output.toPlainText()
    npix.setText("512x256")
    dash.run_mapsize()
    assert obs.dmap.shape == (256, 512) and npix.text() == "512x256"
    for bad, why in ((("510", "0.1"), "multiple of 4"), (("many", "0.1"), "number of pixels"),
                     (("1x2x3", "0.1"), "number of pixels"), (("512", "-1"), "positive"), (("512", "fine"), "number of mas"),
                     (("65536", "0.1"), "a lot of memory")):
        npix.setText(bad[0])
        cell.setText(bad[1])
        dash.output.clear()
        assert dash.run_mapsize() is None
        assert why in dash.output.toPlainText()
        assert obs.dmap.shape == (256, 512) and obs._xinc / difmapy.MAS == pytest.approx(0.1)
    npix.setText("")
    cell.setText("")
    dash.run_mapsize()
    assert obs._nx == 4096 and obs._xinc / difmapy.MAS == pytest.approx(obs.estimated_resolution() / 10)
    # Pixels too large for the longest baselines leave them out, and it says so; for all of them, there is no map to make.
    npix.setText("512")
    cell.setText("1.5")
    dash.run_mapsize()
    assert "on the longest baselines, are left out" in dash.output.toPlainText()
    assert "fewer than 3 pixels across the beam" in dash.output.toPlainText()
    cell.setText("20")
    assert dash.run_mapsize() is None
    assert "too large for these baselines" in dash.output.toPlainText() and obs._xinc / difmapy.MAS == pytest.approx(1.5)


def test_a_new_map_size_keeps_the_view_if_it_can(dash, obs):
    """The view stays when the field changes, unless it would show what lies outside the part of the map that can be used."""
    vb = dash.map_panel.current_plot().plot.vb
    vb.setRange(xRange=(-3, 3), yRange=(-3, 3), padding=0)
    view = vb.viewRange()
    obs.mapsize(512, 0.25)
    dash.follow()
    assert vb.viewRange() == view
    obs.mapsize(64, 0.1)                                # 6.4 mas, 3.2 of them usable
    dash.follow()
    assert max(vb.viewRange()[0]) == pytest.approx(1.6)  # (the other axis has what the aspect ratio leaves it)


def test_one_panel_can_have_the_whole_window(dash, obs):
    """The button at the right of a panel's tabs hides the other three, which wait to be brought up to date, and brings them back as they were."""
    from pyqtgraph.Qt import QtCore, QtTest, QtWidgets

    dash.resize(1200, 900)
    dash.show()
    top = dash.time_panel.parentWidget()
    top.setSizes([800, 400])
    QtWidgets.QApplication.processEvents()
    sizes = [s.sizes() for s in dash._splitters]
    everything = (*dash.panels, dash.tabs)
    vplot, mapplot = dash.time_panel.current_plot(), dash.map_panel.current_plot()
    for tabs in everything:
        button = dash.expand_buttons[tabs]
        assert button.parentWidget() is tabs.cornerWidget() and not button.isChecked()
        QtTest.QTest.mouseClick(button, QtCore.Qt.MouseButton.LeftButton)
        assert dash.expanded is tabs and button.isChecked()
        assert [t.isVisible() for t in everything] == [t is tabs for t in everything]
        QtWidgets.QApplication.processEvents()
        assert dash.sidebar.isHidden() and tabs.width() == dash.centralWidget().width()
        assert tabs.height() == dash.centralWidget().height() - dash.open_button.parentWidget().height()
        QtTest.QTest.mouseClick(button, QtCore.Qt.MouseButton.LeftButton)
        assert dash.expanded is None and all(t.isVisible() for t in (*everything, dash.sidebar))
        QtWidgets.QApplication.processEvents()
        assert [s.sizes() for s in dash._splitters] == sizes
    # From one straight to another; out of sight, a plot waits.
    dash.expand(dash.map_panel)
    rev = vplot._revision
    obs.add_window(-10, 10, -10, 10)
    mapplot.run_clean()
    assert vplot._revision == rev and vplot.outdated()
    dash.expand(dash.time_panel)
    assert vplot._revision > rev and vplot.has_model() and not mapplot.isVisible()
    # F11 for the panel in use, Esc to go back - also with a plot in focus, which has no use for them.
    dash.expand(None)
    dash.activateWindow()
    mapplot.glw.setFocus()
    QtWidgets.QApplication.processEvents()
    QtTest.QTest.keyClick(mapplot.glw, QtCore.Qt.Key.Key_F11)
    assert dash.expanded is dash.map_panel
    QtTest.QTest.keyClick(mapplot.glw, QtCore.Qt.Key.Key_Escape)
    assert dash.expanded is None


def test_a_plot_that_could_not_be_drawn_is_tried_again_with_new_data(dash, obs):
    """A plot that fails leaves a note in its tab, and is tried again once the data or the model have changed - not every half second."""
    tried = []

    def make(o):
        tried.append(len(o.model))
        if not o.model:
            raise RuntimeError("nothing to draw yet")
        return RadPlot(o)

    dash._listen()
    dash.uv_panel.specs[1] = ("fussy", make)
    dash.uv_panel.setCurrentIndex(1)
    dash.follow()
    assert tried == [0] and dash.uv_panel.current_plot() is None
    assert "fussy could not be drawn: nothing to draw yet" in dash.output.toPlainText()
    obs.addcmp(2.5, 4.0, -2.5)
    dash.follow()
    assert tried == [0, 1] and isinstance(dash.uv_panel.current_plot(), RadPlot)


def test_two_dashboards_at_once_both_show_what_is_printed(dash, uvfits_file):
    dash._listen()
    before = sys.stdout
    other = Dashboard(difmapy.load(uvfits_file))
    for _ in range(3):
        dash._listen()
        other._listen()
    print("to both")
    assert all(d.output.toPlainText().count("to both") == 1 for d in (dash, other))
    other.close()
    print("to one")
    assert "to one" in dash.output.toPlainText() and "to one" not in other.output.toPlainText()
    assert sys.stdout is before


def test_a_plot_just_drawn_is_up_to_date(dash, obs):
    """The dashboard looks for plots that are out of date twice a second: drawing one must not put it, or another, out of date - in any tab or view."""
    obs.addcmp(2.0, 4.0, -2.5, type="gauss", major=0.5, free=["flux", "pos", "major"])
    obs.add_window(-10, 10, -10, 10)
    obs.selfcal()
    obs.gscale()
    obs.uvweight(robust=0)
    for panel in dash.panels:
        for index in range(panel.count()):
            panel.setCurrentIndex(index)
            assert panel.current_plot() is not None
    mp = dash.map_panel.current_plot()
    for what in ("map", "beam", "clean", "model"):
        mp.what = what
        mp.refresh()
        dash.follow()
        revs = [p._revision for p in dash.plots()]
        dash.follow()
        dash.follow()
        assert [p._revision for p in dash.plots()] == revs, what
    # Looking at things changes nothing either.
    for query in (obs.imstat, obs.noise_stats, obs.mapinfo, obs.scans, obs.spectrum, obs.closure_phases, obs.station_gains):
        query()
    obs.copy().clean(10)
    dash.follow()
    assert [p._revision for p in dash.plots()] == revs


def test_a_narrow_map_keeps_its_colour_bar(dash, obs):
    """The title of the map asked for its whole length, which put the colour bar and the histogram outside a small panel."""
    dash.resize(1200, 760)
    dash.render()
    mapplot = dash.map_panel.current_plot()
    assert mapplot.glw.ci.size().width() <= mapplot.glw.width() + 1
