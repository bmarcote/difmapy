"""The look of difmapy's windows: that of a macOS window, drawn by a style sheet, or the platform's own controls.

Everywhere but the macOS app, a style sheet draws every control much as macOS draws those of the app, so that the dashboard looks alike on both: a clean sans-serif typeface, segmented controls over the panels, and a sidebar of grouped rows with switches, fields without a frame and small rounded buttons. It follows the system's light or dark appearance.

In the macOS app (``difmapy.app``, a SwiftUI program whose own controls are native) the few Qt controls left - those inside the hosted plots, such as mapplot's weighting box - are left to the native style instead, and only the containers are styled. ``$DIFMAPY_STYLE`` (``web`` or ``native``) overrides the choice.

`apply` installs the style sheet on the application; it is called when the Qt application is created (`difmapy.plots.base.ensure_app`) and again when the system switches between light and dark.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
import tempfile
from pathlib import Path

from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

__all__ = ["IS_MAC", "is_dark", "native_controls", "font_family", "palette", "plot_colors", "paper", "stylesheet",
           "apply"]

IS_MAC = sys.platform == "darwin"

#: Typefaces tried in order for the style sheet; the first one installed is used.
FONT_FAMILIES = ("Inter", "SF Pro Text", ".AppleSystemUIFont", "Segoe UI", "Cantarell", "Ubuntu",
                 "Noto Sans", "Roboto", "Open Sans", "DejaVu Sans", "Helvetica Neue", "Arial")


#: Whether what is drawn goes on a page (see `paper`).
_PAPER = False


@contextlib.contextmanager
def paper():
    """Meanwhile, the colours are those of a page - light, the plots on white - whatever the appearance of the windows."""
    global _PAPER
    before, _PAPER = _PAPER, True
    try:
        yield
    finally:
        _PAPER = before


def is_dark() -> bool:
    """True when the system (or the application palette) is in dark mode; ``$DIFMAPY_APPEARANCE`` (``dark`` or ``light``) overrides it. Never on `paper`."""
    if _PAPER:
        return False
    forced = os.environ.get("DIFMAPY_APPEARANCE", "").strip().lower()
    if forced in ("dark", "light"):
        return forced == "dark"
    app = QtGui.QGuiApplication.instance()
    if app is not None:
        try:
            scheme = app.styleHints().colorScheme()
            if scheme != QtCore.Qt.ColorScheme.Unknown:
                return scheme == QtCore.Qt.ColorScheme.Dark
        except AttributeError:  # Qt < 6.5
            pass
        return app.palette().color(QtGui.QPalette.ColorRole.Window).lightness() < 128
    return False


def native_controls() -> bool:
    """True where the controls are left to the platform: in the macOS app only (or as ``$DIFMAPY_STYLE`` says)."""
    choice = os.environ.get("DIFMAPY_STYLE", "").strip().lower()
    if choice in ("web", "native"):
        return choice == "native"
    return IS_MAC and bool(os.environ.get("DIFMAPY_APP_BUNDLE"))


def font_family() -> str:
    """The typeface of the style sheet: the first of `FONT_FAMILIES` that is installed."""
    try:
        have = set(QtGui.QFontDatabase.families())
    except Exception:  # no application yet
        have = set()
    for name in FONT_FAMILIES:
        if name in have:
            return name
    return QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.GeneralFont).family()


def palette(dark=None) -> dict:
    """The colours of the design, by role, for the light or dark appearance: those of macOS."""
    dark = is_dark() if dark is None else bool(dark)
    if dark:
        return dict(
            window="#262628", surface="#1c1c1e", group="#303033", raised="#48484b", text="#f5f5f7", muted="#a1a1a6",
            faint="#737378", border="#3a3a3d", field="#1c1c1e", field_border="#4a4a4e",
            accent="#0a84ff", accent_hover="#3a9bff", accent_pressed="#0870da", accent_text="#ffffff",
            hover="#3a3a3d", pressed="#454548", track="#3a3a3d", segment="#68686d", selection="#214f7c",
        )
    return dict(
        window="#f5f5f7", surface="#ffffff", group="#ffffff", raised="#ffffff", text="#1d1d1f", muted="#6e6e73",
        faint="#a1a1a6", border="#dedee2", field="#ffffff", field_border="#cbcbd0",
        accent="#007aff", accent_hover="#2b8fff", accent_pressed="#0062cc", accent_text="#ffffff",
        hover="#e9e9ec", pressed="#dcdce0", track="#e4e4e8", segment="#ffffff", selection="#b3d7ff",
    )


def plot_colors() -> dict:
    """The colours of the plots, by role: the ``background`` is that of the window they are in, the ``ink`` that of frames, ticks, curves and titles, the ``text`` that of the numbers and labels of the axes; ``model`` and ``flag`` are the reds of the model and of the flagged data."""
    dark = is_dark()
    if _PAPER:
        background = "#ffffff"
    elif native_controls():
        background = QtGui.QGuiApplication.palette().color(QtGui.QPalette.ColorRole.Window).name()
    else:
        background = palette(dark)["window"]
    if dark:
        return dict(background=background, ink="#e1e1e6", text="#ffffff", model=(255, 82, 74), flag=(255, 105, 97))
    return dict(background=background, ink="#1e1e1e", text="#969696", model=(214, 30, 30), flag=(220, 40, 40))


def _assets(c) -> dict:
    """The little images a style sheet cannot draw (check mark, switches, the pictures of the buttons), written as SVG files and returned as ``url()`` paths."""
    folder = Path(tempfile.gettempdir()) / f"difmapy-style-{os.getuid() if hasattr(os, 'getuid') else 0}"
    folder.mkdir(parents=True, exist_ok=True)

    def lines(path, color, size=16, width=1.5):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
                f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" '
                f'stroke-linejoin="round"/></svg>')

    def switch(on, enabled):
        x = 26 if on else 10
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="36" height="20" viewBox="0 0 36 20">'
                f'<g opacity="{1 if enabled else 0.4}"><rect width="36" height="20" rx="10" '
                f'fill="{c["accent"] if on else c["field_border"]}"/>'
                f'<circle cx="{x}" cy="10.4" r="8.2" fill="#000000" opacity="0.12"/>'
                f'<circle cx="{x}" cy="10" r="8" fill="#ffffff"/></g></svg>')

    svgs = {
        "check": lines("M3.5 8.5l3 3 6-7", c["accent_text"], width=2.2),
        "down": lines("M3 4.5l3 3 3-3", c["muted"], size=12, width=1.6),
        "expand": lines("M9.5 6.5L13.5 2.5M10 2.5h3.5V6M6.5 9.5L2.5 13.5M6 13.5H2.5V10", c["muted"]),
        "shrink": lines("M13.5 2.5L9.5 6.5M13 6.5H9.5V3M2.5 13.5L6.5 9.5M3 9.5h3.5V13", c["accent"]),
        "clear": lines("M3 4.5h10M6.2 4.5V3h3.6v1.5M4.2 4.5l.6 8.5h6.4l.6-8.5M6.8 7v3.8M9.2 7v3.8", c["muted"], width=1.3),
        "open": lines("M2 12.5v-9h4l1.5 1.8H14v7.2z", c["text"], width=1.3),
        "save": lines("M8 2.5v7.2M5.2 7L8 9.8 10.8 7M2.8 10.5v3h10.4v-3", c["text"], width=1.3),
        "reload": lines("M13 8a5 5 0 1 1-1.6-3.7M13.2 2.2v2.6h-2.6", c["text"], width=1.3),
        "sidebar": lines("M2 3.5h12v9H2zM10 3.5v9M11.4 5.6h1.2M11.4 7.6h1.2", c["text"], width=1.3),
        "on": switch(True, True), "off": switch(False, True),
        "on-disabled": switch(True, False), "off-disabled": switch(False, False),
    }
    out = {}
    for name, svg in svgs.items():
        path = folder / f"{name}-{hashlib.sha1(svg.encode()).hexdigest()[:10]}.svg"
        if not path.exists():
            path.write_text(svg)
        out[name] = path.as_posix()
    return out


def stylesheet(dark=None, native=None, glass=False) -> str:
    """The application's style sheet.

    Parameters
    ----------
    dark : bool | None, default None
        Dark appearance; ``None`` follows the system.
    native : bool | None, default None
        Leave buttons, fields, check boxes and tabs to the platform style, styling only the containers; ``None`` decides with `native_controls`.
    glass : bool, default False
        The window has a glass background (macOS, ``$DIFMAPY_GLASS``): keep the containers translucent.

    Returns
    -------
    str
        The Qt style sheet.
    """
    dark = is_dark() if dark is None else bool(dark)
    c = palette(dark)
    native = native_controls() if native is None else bool(native)
    if glass:
        c = dict(c, window="transparent", group="rgba(44,44,48,0.62)" if dark else "rgba(255,255,255,0.66)")
    a = _assets(c)
    # The containers, and the pictures of the bars' buttons. In the macOS app (`native`) no rule may match a scroll
    # area, tab widget, button or field: Qt then stops drawing it (and, for a scroll area, its scroll bars) natively.
    css = f"""
    QFrame#toolbar, QFrame#bar {{ background: {c['window']}; border: none; border-bottom: 1px solid {c['border']}; }}
    QFrame#toolbar {{ min-height: 40px; }}
    QFrame#bar {{ min-height: 39px; max-height: 39px; }}
    QWidget#sidebar, QWidget#sidebarBody {{ background: {c['window']}; }}
    QFrame#group {{ background: {c['group']}; border: 1px solid {c['border']}; border-radius: 10px; }}
    QFrame#firstRow, QFrame#row {{ background: transparent; border: none; }}
    QFrame#row {{ border-top: 1px solid {c['border']}; }}
    QFrame#row QLabel, QFrame#firstRow QLabel {{ background: transparent; }}
    QLabel#rowValue {{ color: {c['muted']}; }}
    QLabel:disabled {{ color: {c['faint']}; }}
    QLabel#windowTitle, QLabel#barTitle {{ background: transparent; font-weight: 600; }}
    QLabel#groupTitle {{ background: transparent; font-size: 15px; font-weight: 600; }}
    QLabel#emptyTitle {{ background: transparent; font-size: 18px; font-weight: 600; }}
    QLabel#empty {{ background: transparent; color: {c['faint']}; }}
    QLabel#hint {{ background: transparent; color: {c['muted']}; font-size: 11px; }}
    QLabel#footer {{ background: transparent; color: {c['muted']}; border-top: 1px solid {c['border']};
                    padding: 3px 6px; font-size: 10px; }}
    """ + "".join(f"""
    QToolButton#{name} {{ border: none; border-radius: 6px; padding: 4px; image: url("{a[name]}");
                         width: 16px; height: 16px; }}
    QToolButton#{name}:hover {{ background: {c['hover']}; }}
    QToolButton#{name}:pressed {{ background: {c['pressed']}; }}
    """ for name in ("expand", "clear", "reload", "sidebar")) + f"""
    QToolButton#expand:checked {{ image: url("{a['shrink']}"); }}
    """ + "".join(f"""
    QToolButton#{name} {{ border: none; border-radius: 6px; padding: 5px 10px 5px 8px; qproperty-icon: url("{a[name]}"); }}
    QToolButton#{name}:hover {{ background: {c['hover']}; }}
    QToolButton#{name}:pressed {{ background: {c['pressed']}; }}
    QToolButton#{name}:disabled {{ color: {c['faint']}; }}
    QToolButton#{name}::menu-indicator {{ image: none; }}
    """ for name in ("open", "save"))
    if native:
        return css + "QMainWindow, QStatusBar, QSplitter { background: palette(window); }"
    font = font_family()
    fixed = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont).family()
    return f"""
    QWidget {{ font-family: "{font}"; font-size: 13px; color: {c['text']}; }}
    QMainWindow, QDialog, QMessageBox, QTabWidget {{ background: {c['window']}; }}
    QToolTip {{
        background: {c['raised']}; color: {c['text']};
        border: 1px solid {c['border']}; border-radius: 6px; padding: 5px 8px;
    }}
    """ + css + f"""
    /* the output and the Python session */
    QPlainTextEdit#output, QTextEdit#console {{
        font-family: "{fixed}"; background: {c['surface']}; border: none;
        selection-background-color: {c['selection']}; selection-color: {c['text']};
    }}

    /* text fields; those in a row of the sidebar show their frame when used */
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
        background: {c['field']}; color: {c['text']};
        border: 1px solid {c['field_border']}; border-radius: 6px;
        padding: 3px 8px; min-height: 20px;
        selection-background-color: {c['selection']}; selection-color: {c['text']};
        placeholder-text-color: {c['faint']};
    }}
    QLineEdit:hover, QComboBox:hover {{ border-color: {c['faint']}; }}
    QLineEdit:focus, QComboBox:focus {{ border: 2px solid {c['accent']}; padding: 2px 7px; }}
    QLineEdit:disabled {{ color: {c['faint']}; background: {c['hover']}; }}
    QLineEdit#rowField {{ background: transparent; border-color: transparent; }}
    QLineEdit#rowField:hover {{ border-color: {c['field_border']}; }}
    QLineEdit#rowField:focus {{ background: {c['field']}; border-color: {c['accent']}; }}
    QComboBox::drop-down {{ border: none; width: 26px; }}
    QComboBox::down-arrow {{ image: url("{a['down']}"); width: 12px; height: 12px; }}
    QComboBox QAbstractItemView, QMenu {{
        background: {c['group']}; border: 1px solid {c['border']}; border-radius: 6px; padding: 4px;
    }}
    QComboBox QAbstractItemView {{ selection-background-color: {c['accent']}; selection-color: {c['accent_text']};
                                  outline: none; }}
    QMenu::item {{ padding: 5px 22px 5px 12px; border-radius: 5px; }}
    QMenu::item:selected {{ background: {c['accent']}; color: {c['accent_text']}; }}
    QMenu::item:disabled {{ color: {c['faint']}; background: transparent; }}
    QMenu::separator {{ height: 1px; background: {c['border']}; margin: 4px 8px; }}

    /* buttons */
    QPushButton {{
        background: {c['raised']}; color: {c['text']};
        border: 1px solid {c['field_border']}; border-radius: 6px; padding: 3px 12px; min-height: 18px;
    }}
    QPushButton:hover {{ background: {c['hover']}; }}
    QPushButton:pressed {{ background: {c['pressed']}; }}
    QPushButton:focus {{ border-color: {c['accent']}; }}
    QPushButton:disabled {{ color: {c['faint']}; background: transparent; border-color: {c['border']}; }}
    QPushButton#primary {{ background: {c['accent']}; color: {c['accent_text']}; border-color: {c['accent']};
                          padding: 5px 16px; }}
    QPushButton#primary:hover {{ background: {c['accent_hover']}; }}
    QPushButton#primary:pressed {{ background: {c['accent_pressed']}; }}

    /* check boxes, and the switches of the sidebar */
    QCheckBox {{ spacing: 7px; background: transparent; }}
    QCheckBox::indicator {{
        width: 14px; height: 14px; border-radius: 4px;
        border: 1px solid {c['field_border']}; background: {c['field']};
    }}
    QCheckBox::indicator:hover {{ border-color: {c['accent']}; }}
    QCheckBox::indicator:checked {{
        background: {c['accent']}; border-color: {c['accent']}; image: url("{a['check']}");
    }}
    QCheckBox#switch {{ spacing: 0px; }}
    QCheckBox#switch::indicator {{ width: 36px; height: 20px; border: none; background: transparent;
                                  image: url("{a['off']}"); }}
    QCheckBox#switch::indicator:checked {{ image: url("{a['on']}"); }}
    QCheckBox#switch::indicator:disabled {{ image: url("{a['off-disabled']}"); }}
    QCheckBox#switch::indicator:checked:disabled {{ image: url("{a['on-disabled']}"); }}

    /* tabs: a segmented control in the middle of a bar; a lone one is a title */
    QTabWidget::pane {{ border: none; border-top: 1px solid {c['border']}; background: {c['window']}; }}
    QTabWidget::tab-bar {{ alignment: center; }}
    QTabBar {{ background: transparent; qproperty-drawBase: 0; }}
    QTabBar::tab {{
        background: {c['track']}; border: 2px solid {c['track']}; margin: 7px 0px; padding: 2px 14px; min-height: 17px;
    }}
    QTabBar::tab:first {{ border-top-left-radius: 7px; border-bottom-left-radius: 7px; }}
    QTabBar::tab:last {{ border-top-right-radius: 7px; border-bottom-right-radius: 7px; }}
    QTabBar::tab:hover:!selected {{ color: {c['muted']}; }}
    QTabBar::tab:selected {{ background: {c['segment']}; border-radius: 7px; }}
    QTabBar::tab:only-one {{ background: transparent; border-color: transparent; font-weight: 600; }}

    /* chrome */
    QStatusBar {{
        background: {c['window']}; color: {c['muted']};
        border-top: 1px solid {c['border']}; font-size: 12px;
    }}
    QStatusBar QLabel {{ color: {c['muted']}; }}
    QSplitter::handle {{ background: {c['border']}; }}
    QSplitter::handle:horizontal {{ width: 1px; }}
    QSplitter::handle:vertical {{ height: 1px; }}
    QGraphicsView {{ border: none; }}
    QScrollArea {{ border: none; background: transparent; }}
    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
    QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
    QScrollBar::handle {{ background: {c['field_border']}; border-radius: 3px; min-height: 30px; min-width: 30px; }}
    QScrollBar::handle:hover {{ background: {c['faint']}; }}
    QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{
        height: 0px; width: 0px; background: none;
    }}
    """


def _switch(app):
    """The system went from light to dark, or back."""
    from difmapy.plots.base import recolor_windows

    apply(app)
    # Not at once: Qt tells of the change before the native palette has its new colours.
    QtCore.QTimer.singleShot(0, recolor_windows)


#: Whether the last sheet applied keeps a glass window see-through.
_GLASS = False


def apply(app=None, glass=None) -> str:
    """Install the style sheet on the application (and the design's colours in the palette), and follow the system when it switches between light and dark. Returns the sheet."""
    global _GLASS
    app = app or QtWidgets.QApplication.instance()
    if app is None:
        return ""
    if glass is not None:
        _GLASS = bool(glass)
    css = stylesheet(glass=_GLASS)
    app.setStyleSheet(css)
    if not getattr(app, "_difmapy_follows_scheme", False):
        try:
            app.styleHints().colorSchemeChanged.connect(lambda *_: _switch(app))
            app._difmapy_follows_scheme = True
        except AttributeError:  # Qt < 6.5: no live switching
            pass
    if not native_controls():
        # The palette too, so that whatever the sheet does not reach (a
        # tab bar's strip, a message box) has the design's colours.
        c = palette()
        pal = app.palette()
        R = QtGui.QPalette.ColorRole
        for role, key in ((R.Window, "window"), (R.WindowText, "text"), (R.Base, "field"),
                          (R.AlternateBase, "hover"), (R.Text, "text"), (R.Button, "raised"),
                          (R.ButtonText, "text"), (R.ToolTipBase, "raised"), (R.ToolTipText, "text"),
                          (R.PlaceholderText, "faint"), (R.Highlight, "accent"),
                          (R.HighlightedText, "accent_text")):
            pal.setColor(role, QtGui.QColor(c[key]))
        app.setPalette(pal)
    return css
