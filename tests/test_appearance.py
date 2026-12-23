"""The plots in the light and the dark appearance of the system: on the background of their window, or - in image files and notebooks - on white."""

import os

import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["QT_QPA_PLATFORMTHEME"] = ""

pg = pytest.importorskip("pyqtgraph")

import difmapy
from difmapy.plots import base, style
from difmapy.plots.dashboard import Dashboard
from pyqtgraph.Qt import QtGui

base.ensure_app()


@pytest.fixture()
def obs(uvfits_file):
    o = difmapy.load(uvfits_file)
    o.mapsize(256, 0.25)
    o.addcmp(2.5, 4.0, -2.5)
    o.selfcal(quiet=True)
    o.flag(station=o.antennas[0], tmin=0, tmax=1)
    return o


@pytest.fixture()
def turn(monkeypatch):
    """Switch the appearance as the system would, with everything open."""
    def to(appearance):
        monkeypatch.setenv("DIFMAPY_APPEARANCE", appearance)
        style.apply()
        base.recolor_windows()

    to("light")
    yield to
    monkeypatch.undo()
    base.close_all_windows()                            # each one is styled again at every switch
    style.apply()


def all_plots(obs):
    base.set_mode("inline")
    try:
        return [obs.radplot(), obs.projplot(30), obs.uvplot(), obs.vplot(2), obs.tplot(), obs.cpplot(), obs.corplot(),
                obs.fplot(), obs.possm(), obs.specplot(), obs.mapplot(verbose=False)]
    finally:
        base.set_mode("auto")


def background(plot):
    return plot.glw.backgroundBrush().color().name()


def axes(plot):
    return [entry["item"] for p in plot.glw.ci.items for entry in p.axes.values() if entry["item"].isVisible()]


def brightness(color):
    r, g, b = QtGui.QColor(color).getRgb()[:3]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def corner(image):
    """The colour of a plot's own background in its picture: just inside, past whatever is above it."""
    return image.pixelColor(2, image.height() // 2).name()


def test_every_plot_takes_the_colours_of_its_window(obs, turn):
    plots = all_plots(obs)
    light = style.palette(dark=False)["window"]
    for p in plots:
        assert background(p) == light and corner(p.render()) == light, p
        assert all(brightness(a.pen().color()) < 160 and brightness(a.textPen().color()) < 160 for a in axes(p)), p
    turn("dark")
    dark = style.palette(dark=True)["window"]
    assert brightness(dark) < 60
    for p in plots + all_plots(obs):                    # those that were open, and new ones
        assert background(p) == dark and corner(p.render()) == dark, p
        for a in axes(p):
            assert a.textPen().color().name() == "#ffffff" and brightness(a.pen().color()) > 200, p
            if a.label.toPlainText().strip():
                assert "#ffffff" in a.label.toHtml().lower(), p
    turn("light")
    assert all(background(p) == light for p in plots)


def test_the_window_is_as_it_was_after_the_switch(obs, turn):
    """The view, the page, the range of the colour bar and the groups switched off are kept, and nothing is taken to be out of date."""
    radplot, mapplot, corplot, vplot = obs.radplot(block=False), obs.mapplot(block=False, verbose=False), \
        obs.corplot(block=False), obs.vplot(2, block=False)
    vplot.set_page(1)
    vplot._checks[1].setChecked(False)
    for p in (radplot, mapplot, corplot):
        p.view_boxes()[0].setRange(xRange=(1, 2), yRange=(1, 3), padding=0)
    mapplot._cbar.setLevels((0.1, 0.4))
    views = [p.view_boxes()[0].viewRange() for p in (radplot, mapplot, corplot)]
    revisions = [p._revision for p in (radplot, mapplot, corplot, vplot)]
    model = [c["flux"] for c in obs.model]
    turn("dark")
    for p, view in zip((radplot, mapplot, corplot), views):
        assert p.view_boxes()[0].viewRange() == [pytest.approx(v) for v in view], p
    assert mapplot._cbar.levels() == (0.1, 0.4) and vplot.page == 1 and vplot._hidden_groups == {1}
    assert [p._revision for p in (radplot, mapplot, corplot, vplot)] == revisions
    assert not any(p.outdated() for p in (radplot, mapplot, corplot, vplot))
    assert [c["flux"] for c in obs.model] == model
    for p in (radplot, mapplot, corplot, vplot):
        p.close()


def test_the_system_switches_while_a_plot_is_open(obs, turn, monkeypatch):
    """Qt's signal reaches every plot, once the event loop has given the palette its new colours."""
    from pyqtgraph.Qt import QtWidgets

    p = obs.radplot(block=False)
    monkeypatch.setenv("DIFMAPY_APPEARANCE", "dark")
    style._switch(QtWidgets.QApplication.instance())
    assert background(p) == style.palette(dark=False)["window"]
    QtWidgets.QApplication.processEvents()
    assert background(p) == style.palette(dark=True)["window"]


def test_in_the_mac_app_the_background_is_the_windows_own(monkeypatch):
    monkeypatch.setenv("DIFMAPY_STYLE", "native")
    window = QtGui.QGuiApplication.palette().color(QtGui.QPalette.ColorRole.Window).name()
    assert style.plot_colors()["background"] == window
    assert "palette(window)" in style.stylesheet() and "palette(base)" not in style.stylesheet()
    with style.paper():
        assert style.plot_colors()["background"] == "#ffffff"


def test_data_colours_stand_out_from_the_background(obs, turn):
    vplot = obs.vplot(block=False)
    assert base.gradient_colors(5)[0] == (68, 1, 84)    # viridis from its darkest
    before = vplot._checks[0].styleSheet()
    turn("dark")
    for name in ("viridis", "turbo", "plasma"):
        assert all(brightness(QtGui.QColor(*c)) > base.MIN_BRIGHTNESS - 2 for c in base.gradient_colors(20, name))
    assert vplot.colors.colors == base.gradient_colors(obs.nif) and vplot._checks[0].styleSheet() != before
    vplot.toggle_help()
    assert style.palette()["text"] in vplot._help.styleSheet()
    turn("light")
    assert style.palette()["text"] in vplot._help.styleSheet()
    vplot.close()


def test_files_and_notebooks_are_on_white(obs, turn, tmp_path):
    """And the same whatever the appearance; the window stays as it is."""
    for plot in (obs.radplot(block=False), obs.mapplot(block=False, verbose=False), obs.vplot(2, block=False)):
        pictures = []
        for appearance in ("light", "dark"):
            turn(appearance)
            path = str(tmp_path / f"{appearance}.png")
            plot.savefig(path, 900, 700)
            assert corner(QtGui.QImage(path)) == "#ffffff"
            pictures.append(QtGui.QImage(path))
            png = QtGui.QImage()
            png.loadFromData(plot.to_png())
            assert corner(png) == "#ffffff"
            assert background(plot) == style.palette()["window"] and not plot.styleSheet()
        assert pictures[0] == pictures[1], plot
        plot.close()


def test_saving_a_plot_of_a_tab_that_is_not_on_show(obs, turn, tmp_path):
    """It stays in its tab: it used to be gone when the tab was opened again."""
    turn("dark")
    d = Dashboard(obs)
    d.show()
    vplot = d.time_panel.current_plot()
    d.time_panel.setCurrentIndex(1)
    vplot.savefig(str(tmp_path / "v.png"))
    assert not vplot.isVisible()
    d.time_panel.setCurrentIndex(0)
    assert vplot.isVisible() and background(vplot) == style.palette()["window"]
    d.close()
