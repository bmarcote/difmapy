"""The parts of the dashboard's sidebar: titled groups of rows, what a row is on the left and its control on the right, as in the inspector of a macOS window. Their look is in `difmapy.plots.style`."""

from __future__ import annotations

from pyqtgraph.Qt import QtCore, QtWidgets

__all__ = ["Group", "Sidebar", "heading"]


def heading(text, name="barTitle"):
    """`text` as the title of a bar, or whatever else `name` is styled as."""
    label = QtWidgets.QLabel(text)
    label.setObjectName(name)
    return label


class _Row(QtWidgets.QFrame):
    """A row of a group. A click anywhere on that of a switch turns it."""

    def __init__(self, first):
        super().__init__()
        self.setObjectName("firstRow" if first else "row")
        self.switch = None

    def mouseReleaseEvent(self, ev):
        if self.switch is not None and self.rect().contains(ev.position().toPoint()):
            self.switch.click()


class Group(QtWidgets.QWidget):
    """A box of rows under a title, and optionally a line of explanation (`footer`) below it."""

    def __init__(self, title, footer=""):
        super().__init__()
        self._box = QtWidgets.QFrame()
        self._box.setObjectName("group")
        self._rows = QtWidgets.QVBoxLayout(self._box)
        self._rows.setContentsMargins(0, 0, 0, 0)
        self._rows.setSpacing(0)
        self.footer = heading(footer, "hint")
        self.footer.setWordWrap(True)
        self.footer.setVisible(bool(footer))
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(heading(title, "groupTitle"))
        lay.addWidget(self._box)
        lay.addWidget(self.footer)

    def row(self, label, *widgets, tip="", indent=0):
        """A row holding `widgets` after its `label`. The label takes what room it needs, and the first widget the rest."""
        row = _Row(first=self._rows.count() == 0)
        row.setToolTip(tip)
        lay = QtWidgets.QHBoxLayout(row)
        # What is typed in a field ends where the other controls do: its frame goes beyond.
        lay.setContentsMargins(12 + indent, 4, 3 if widgets and isinstance(widgets[-1], QtWidgets.QLineEdit) else 12, 4)
        lay.setSpacing(8)
        row.label = QtWidgets.QLabel(label)
        lay.addWidget(row.label)
        for i, widget in enumerate(widgets):
            lay.addWidget(widget, 0 if i else 1)
        row.setMinimumHeight(38)
        self._rows.addWidget(row)
        return row

    def field(self, label, placeholder="", tip="", enter=None, *more):
        """A row with a field to type in; Enter there calls `enter`. `more` widgets go after it. Returns the field."""
        edit = QtWidgets.QLineEdit()
        edit.setObjectName("rowField")
        edit.setPlaceholderText(placeholder)
        edit.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        edit.setAccessibleName(label)
        if enter is not None:
            edit.returnPressed.connect(lambda: enter())
        self.row(label, edit, *more, tip=tip)
        return edit

    def switch(self, label, on=False, tip="", indent=0):
        """A row that is on or off. Returns its check box."""
        box = QtWidgets.QCheckBox()
        box.setObjectName("switch")
        box.setChecked(on)
        box.setAccessibleName(label)
        row = self.row(label, tip=tip, indent=indent)
        row.layout().addStretch(1)
        row.layout().addWidget(box)
        row.switch = box
        return box

    def value(self, label):
        """A row that shows something. Returns the label of what it shows."""
        text = QtWidgets.QLabel()
        text.setObjectName("rowValue")
        text.setWordWrap(True)
        text.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
        self.row(label, text)
        return text

    def button(self, text, slot, tip=""):
        """A row with a button that runs `slot`. Returns the button."""
        button = QtWidgets.QPushButton(text)
        button.setToolTip(tip)
        button.setAutoDefault(False)
        button.clicked.connect(lambda: slot())
        row = self.row("")
        row.layout().addStretch(1)
        row.layout().addWidget(button)
        return button


class Sidebar(QtWidgets.QWidget):
    """A bar with a title, and under it the groups, which scroll."""

    def __init__(self, title):
        super().__init__()
        self.setObjectName("sidebar")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground)
        bar = QtWidgets.QFrame()
        bar.setObjectName("bar")
        lay = QtWidgets.QHBoxLayout(bar)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(heading(title), 0, QtCore.Qt.AlignmentFlag.AlignCenter)
        body = QtWidgets.QWidget()
        body.setObjectName("sidebarBody")
        self._groups = QtWidgets.QVBoxLayout(body)
        self._groups.setContentsMargins(16, 12, 16, 20)
        self._groups.setSpacing(18)
        self._groups.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setObjectName("sidebarScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(bar)
        lay.addWidget(scroll, 1)

    def group(self, title, footer=""):
        """Add a `Group` under the others."""
        group = Group(title, footer)
        self._groups.insertWidget(self._groups.count() - 1, group)
        return group
