"""An interactive Python session as a widget: the Python tab of the dashboard and of the macOS app.

It is IPython - magics, ``obs?``, Tab completion, history shared with IPython's own - on the names of the session: the observation shown is ``obs``, and difmap's commands act on it. At the ``difmapy`` prompt it is that very session, so a variable made in one is there in the other.

What is typed runs where the plots live, in the GUI thread: anything goes, plots included, and the window waits for it as it does for its own buttons - except while it asks for something to be typed (``input()``, and so ``help()`` or ``%debug``). What it prints appears as it comes; Ctrl+C stops it at the next thing printed (not in the macOS app, whose window only gets drawn meanwhile), and in the terminal the program was started from at once.
"""

from __future__ import annotations

import builtins
import contextlib
import pydoc
import signal
import sys
import time

from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from difmapy.commands import listening
from difmapy.plots import style
from difmapy.plots.base import _qt_is_guest

__all__ = ["Console", "Shell"]

_Key = QtCore.Qt.Key
_Move = QtGui.QTextCursor.MoveOperation
_KEEP = QtGui.QTextCursor.MoveMode.KeepAnchor
_CTRL = QtCore.Qt.KeyboardModifier.ControlModifier
_SHIFT = QtCore.Qt.KeyboardModifier.ShiftModifier
_META = QtCore.Qt.KeyboardModifier.MetaModifier


class Shell:
    """IPython on the names in `namespace` (a dict): the shell already running on them, or a new one."""

    def __init__(self, namespace):
        from IPython import get_ipython
        from IPython.core.displayhook import DisplayHook
        from IPython.core.interactiveshell import InteractiveShell

        class Embedded(InteractiveShell):
            def enable_gui(self, gui=None):
                """Nothing to do: Qt's event loop, the one there is, runs already."""
                self.active_eventloop = gui

        self.namespace = namespace
        ip = get_ipython()
        #: This shell was made here (and is to be closed here), not found running.
        self.own = ip is None or ip.user_ns is not namespace
        if self.own:
            namespace.setdefault("__name__", "difmapy_session")
            main = sys.modules["__main__"]
            ip = Embedded(user_ns=namespace)
            # It takes the place of the running program's own module.
            sys.modules["__main__"], sys.modules[namespace["__name__"]] = main, ip.user_module
        self.ip = ip
        # A terminal's or a notebook's own puts results elsewhere than on stdout.
        self._show = DisplayHook(shell=ip, cache_size=ip.cache_size)

    def close(self):
        """The end of the session: its history is complete, and the thread that writes it stops."""
        if self.own:
            history = self.ip.history_manager
            history.end_session()
            if history.save_thread is not None:
                history.save_thread.stop()
                history.save_thread = None

    @property
    def number(self) -> int:
        """The number of the next cell."""
        return self.ip.execution_count

    def history(self) -> list:
        """What has been typed, in this session and the ones before, oldest first."""
        cells = [cell for *_, cell in self.ip.history_manager.get_tail(500, include_latest=True)]
        return [cell for cell, following in zip(cells, [*cells[1:], None]) if cell.strip() and cell != following]

    def needs_more(self, source):
        """The indentation of the next line if `source` is an unfinished block, or None if it can be run."""
        status, indent = self.ip.check_complete(source)
        return indent if status == "incomplete" else None

    def complete(self, source, position):
        """(start, words): what the text from `start` to `position` can be completed to."""
        from IPython.core.completer import provisionalcompleter, rectify_completions

        with provisionalcompleter(), self.ip.builtin_trap:
            found = list(rectify_completions(source, self.ip.Completer.completions(source, position)))
        start = found[0].start if found else position
        typed = source[start:position]
        words = dict.fromkeys(c.text for c in found)
        return start, [w for w in words if typed.startswith("%") or not w.startswith("%")]

    def run(self, source, read_line=input):
        """Run a cell; what it prints, its result and its errors go to ``sys.stdout``, and `read_line` is its ``input()``."""
        with self._hosted(read_line):
            self.ip.run_cell(source, store_history=True)

    @contextlib.contextmanager
    def _hosted(self, read_line):
        """No terminal while a cell runs: help is printed, not paged, and ``input()`` is `read_line`. Ctrl+C in the terminal the program was started from does stop the cell, whatever a prompt waiting there makes of it. And ``get_ipython()`` finds a shell, as whatever looks for one in a cell (astropy, matplotlib) expects."""
        from IPython import get_ipython
        from IPython.core import page

        def show(text, start=0, screen_lines=0, pager_cmd=None):
            text = text.get("text/plain", "") if isinstance(text, dict) else str(text)
            print("\n".join(text.splitlines()[start:]))

        def show_help(text, title=""):
            print(pydoc.plain(text))

        saved = page.page, pydoc.pager, builtins.input, self.ip.display_trap.hook
        page.page, pydoc.pager, builtins.input = show, show_help, read_line
        self.ip.display_trap.hook = self._show
        stands_in = get_ipython() is None
        if stands_in:  # for the time of the cell only, as IPython.embed() does it
            for cls in type(self.ip)._walk_mro():
                cls._instance = self.ip
        try:
            handler = signal.signal(signal.SIGINT, signal.default_int_handler)
        except ValueError:  # not Python's main thread
            handler = None
        try:
            yield
        finally:
            page.page, pydoc.pager, builtins.input, self.ip.display_trap.hook = saved
            if stands_in:
                type(self.ip).clear_instance()
            if handler is not None:
                signal.signal(signal.SIGINT, handler)


class _Waiting(QtCore.QObject):
    """While a cell runs, takes away everything typed or clicked, except the Ctrl+C that is to stop it."""

    EVENTS = {getattr(QtCore.QEvent.Type, name) for name in (
        "KeyPress", "KeyRelease", "ShortcutOverride", "Shortcut", "MouseButtonPress", "MouseButtonRelease",
        "MouseButtonDblClick", "Wheel", "ContextMenu", "DragEnter", "Drop", "Close")}

    def __init__(self):
        super().__init__()
        self.stop = False

    def eventFilter(self, _obj, ev):
        kind = ev.type()
        if kind not in self.EVENTS:
            return False
        if kind == QtCore.QEvent.Type.KeyPress and _is_interrupt(ev):
            self.stop = True
        if kind == QtCore.QEvent.Type.Close:
            ev.ignore()
        return True


def _is_control(ev, key) -> bool:
    """Ctrl and `key` as a terminal takes them. (Qt on macOS calls that Ctrl Meta, and Command Control.)"""
    return ev.key() == key and ev.modifiers() == (_META if style.IS_MAC else _CTRL)


def _is_interrupt(ev) -> bool:
    return _is_control(ev, _Key.Key_C)


#: How `Console.read_line` can end, other than with a line.
_INTERRUPTED, _END_OF_INPUT = 1, 2


class Console(QtWidgets.QTextEdit):
    """The session's transcript, ending in the line being typed.

    `namespace` is the dict of names it works on. `starts` is emitted before every cell and `ran` after it, for the window to catch up with whatever that changed.

    Enter runs what is typed, or continues an unfinished block (Shift+Enter always does); Up and Down go through the history, for what starts like the text before the cursor; Tab completes; Ctrl+L clears.
    """

    starts = QtCore.Signal()
    ran = QtCore.Signal()
    #: What a cell prints from a thread of its own, on its way to the GUI thread.
    _from_thread = QtCore.Signal(str)

    #: Blocks of text kept.
    MAX_BLOCKS = 20000

    def __init__(self, namespace, banner=""):
        super().__init__()
        self.setObjectName("console")
        self.setAcceptRichText(False)
        self.setAcceptDrops(False)
        self.setUndoRedoEnabled(True)
        self.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.document().setDocumentMargin(10)
        self.shell = Shell(namespace)
        self.running = False
        #: The event loop of `read_line`, while a cell waits for a line; what is typed is that line.
        self.reading = None
        self._line = ""
        # What was printed meanwhile, by others than the cell.
        self._held = []
        self._waiting = _Waiting()
        self._served = 0.0
        self._from_thread.connect(self._show)
        # History: the cells before, where Up has got to in them, and what had been typed.
        self._cells = self.shell.history()
        self._at = None
        self._typed = ""
        self._completer = QtWidgets.QCompleter(QtCore.QStringListModel(self), self)
        self._completer.setWidget(self)
        self._completer.setCaseSensitivity(QtCore.Qt.CaseSensitivity.CaseSensitive)
        self._completer.activated[str].connect(self._insert_completion)
        self._word_start = 0
        #: Where the text being typed begins; stays put as it grows.
        self._start = QtGui.QTextCursor(self.document())
        if banner:
            self._append(banner + "\n")
        self._prompt()

    # ---- the text -----------------------------------------------------

    def _end(self):
        cursor = QtGui.QTextCursor(self.document())
        cursor.movePosition(_Move.End)
        return cursor

    def _append(self, text):
        """Add output at the end. A carriage return starts the line again, as a progress bar means it to."""
        cursor = self._end()
        plain = QtGui.QTextCharFormat()
        for i, line in enumerate(text.replace("\r\n", "\n").split("\n")):
            if i:
                cursor.insertBlock(QtGui.QTextBlockFormat(), plain)
            if "\r" in line:
                cursor.movePosition(_Move.StartOfBlock, _KEEP)
                line = line.rstrip("\r").rpartition("\r")[2]
            cursor.insertText(line, plain)
        self._to_end()

    def _to_end(self):
        self.setTextCursor(self._end())
        self.ensureCursorVisible()

    def _prompt(self, text=""):
        """A new line to type in, holding `text`."""
        cursor = self._end()
        for _ in range((cursor.block().length() > 1) + (not self.document().isEmpty())):  # an empty line between
            cursor.insertBlock(QtGui.QTextBlockFormat())
        prompt = QtGui.QTextCharFormat()
        prompt.setForeground(QtGui.QColor(style.palette()["accent"]))
        prompt.setFontWeight(QtGui.QFont.Weight.Bold)
        cursor.insertText(f"In [{self.shell.number}]: ", prompt)
        self._type_here()
        self._type(cursor, text)
        self._trim()
        self.document().clearUndoRedoStacks()
        self._to_end()

    def _type_here(self):
        """What is typed begins at the end of the text there is now. Undo takes back what was typed, never the transcript."""
        self._start = self._end()
        self._start.setKeepPositionOnInsert(True)
        self.document().clearUndoRedoStacks()
        self._to_end()
        self.setCurrentCharFormat(QtGui.QTextCharFormat())

    def _trim(self):
        extra = self.document().blockCount() - self.MAX_BLOCKS
        if extra > 0:
            cursor = QtGui.QTextCursor(self.document())
            cursor.movePosition(_Move.NextBlock, _KEEP, extra)
            cursor.removeSelectedText()

    def _type(self, cursor, text):
        """Insert `text` at `cursor` as typed: the lines after the first are set in, under it."""
        inset = QtGui.QTextBlockFormat()
        inset.setLeftMargin(self.fontMetrics().horizontalAdvance(f"In [{self.shell.number}]: "))
        for i, line in enumerate(text.replace("\r\n", "\n").replace("\r", "\n").split("\n")):
            if i:
                cursor.insertBlock(inset, QtGui.QTextCharFormat())
            cursor.insertText(line, QtGui.QTextCharFormat())

    def _between(self, start, end) -> str:
        cursor = QtGui.QTextCursor(self.document())
        cursor.setPosition(start)
        cursor.setPosition(end, _KEEP)
        return cursor.selectedText().replace("\u2029", "\n").replace("\u2028", "\n").replace("\u00a0", " ")

    def source(self) -> str:
        """What has been typed so far."""
        return self._between(self._start.position(), self._end().position())

    def set_source(self, text):
        """Replace what has been typed."""
        cursor = self._end()
        cursor.setPosition(self._start.position(), _KEEP)
        cursor.removeSelectedText()
        self._type(cursor, text)
        self._to_end()

    def clear(self):
        """Clear the transcript, keeping what is being typed."""
        text = self.source()
        super().clear()
        self._prompt(text)

    # ---- running ------------------------------------------------------

    def execute(self, source=None):
        """Run `source` (default: what has been typed), and ask for the next cell."""
        if self.running:
            return
        if source is None:
            source = self.source()
        else:
            self.set_source(source)
        self._at = None
        self._append("\n")
        if source.strip().rstrip("()") in ("exit", "quit"):
            self._append("close the window to leave\n")
        elif source.strip():
            if not self._cells or self._cells[-1] != source:
                self._cells.append(source)
            self._run(source)
        self._prompt()
        self.ran.emit()

    def _run(self, source):
        self.starts.emit()
        app = QtWidgets.QApplication.instance()
        self.running, self._waiting.stop = True, False
        app.installEventFilter(self._waiting)
        app.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            with listening(self.write):
                # Not kept in the shell: a console in a cycle of references would be freed at any time, in any thread.
                self.shell.run(source, self.read_line)
        except KeyboardInterrupt:  # outside the cell itself, by a hair
            self._append("KeyboardInterrupt\n")
        finally:
            app.restoreOverrideCursor()
            app.removeEventFilter(self._waiting)
            self.running = False

    def write(self, text):
        """Show what a cell prints. The window stays drawn meanwhile, and an interrupt asked for is raised here."""
        if QtCore.QThread.currentThread() is not self.thread():
            self._from_thread.emit(text)
            return
        self._show(text)
        if self.reading:
            return
        if time.monotonic() - self._served > 0.05:
            flags = QtCore.QEventLoop.ProcessEventsFlag
            # In the macOS app the rest of the window is not Qt's, and would take a click: it only gets drawn.
            QtCore.QCoreApplication.processEvents(flags.ExcludeUserInputEvents if _qt_is_guest() else flags.AllEvents)
            self._served = time.monotonic()
        if self._waiting.stop:
            self._waiting.stop = False
            raise KeyboardInterrupt

    def _show(self, text):
        """Add `text` to the transcript - after the line that is being typed for `read_line`, if one is."""
        if self.reading:
            self._held.append(text)
        else:
            self._append(text)

    def read_line(self, prompt="") -> str:
        """``input()`` in a cell: the line typed after `prompt`. The window is live meanwhile, as it is when the prompt in a terminal waits. Ctrl+C stops the cell; Ctrl+D is the end of the input (EOFError)."""
        if QtCore.QThread.currentThread() is not self.thread():
            raise RuntimeError("input() can be used in the cell itself, not in a thread it starts")
        print(prompt, end="", flush=True)
        self._type_here()
        self.setFocus()
        app = QtWidgets.QApplication.instance()
        app.removeEventFilter(self._waiting)
        app.restoreOverrideCursor()
        self.reading = QtCore.QEventLoop()
        try:  # from the terminal the program was started from (an exception would be lost among the events)
            handler = signal.signal(signal.SIGINT, lambda *_: self.stop_reading())
        except ValueError:
            handler = None
        try:
            end = self.reading.exec()
        finally:
            self.reading = None
            if handler is not None:
                signal.signal(signal.SIGINT, handler)
            app.installEventFilter(self._waiting)
            app.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        print()
        held, self._held = "".join(self._held), []
        if held:
            self._append(held)
        if end == _INTERRUPTED:
            raise KeyboardInterrupt
        if end != 0:  # or the whole application ends
            raise EOFError
        return self._line

    def stop_reading(self):
        """Interrupt a cell that waits in `read_line`."""
        if self.reading:
            self.reading.exit(_INTERRUPTED)

    # ---- the keyboard -------------------------------------------------

    def _cursor_to_input(self):
        """The cursor, moved to the end if it is outside what is being typed: the rest is not to be edited."""
        cursor = self.textCursor()
        if min(cursor.position(), cursor.anchor()) < self._start.position():
            self._to_end()
            cursor = self.textCursor()
        return cursor

    def keyPressEvent(self, ev):
        popup = self._completer.popup()
        key, mods = ev.key(), ev.modifiers()
        if popup.isVisible() and key in (_Key.Key_Return, _Key.Key_Enter, _Key.Key_Tab, _Key.Key_Escape):
            ev.ignore()  # the popup's
            return
        cursor = self.textCursor()
        copying = ev.matches(QtGui.QKeySequence.StandardKey.Copy) and cursor.hasSelection()
        if key in (_Key.Key_Escape, _Key.Key_F11):
            ev.ignore()  # the window's
        elif copying or ev.matches(QtGui.QKeySequence.StandardKey.SelectAll):
            super().keyPressEvent(ev)
        elif self.reading and self._answer(ev):
            pass
        elif _is_interrupt(ev):
            self._append("^C\n")
            self._at = None
            self._prompt()
        elif _is_control(ev, _Key.Key_L):
            self.clear()
        elif key in (_Key.Key_Return, _Key.Key_Enter):
            self._enter(force=bool(mods & _SHIFT))
        elif key == _Key.Key_Tab:
            self._tab()
        elif key in (_Key.Key_Up, _Key.Key_Down) and not mods & _SHIFT and self._recall(key == _Key.Key_Up):
            pass
        elif key == _Key.Key_Home and self._same_block(cursor, self._start):
            cursor.setPosition(self._start.position(), _KEEP if mods & _SHIFT else QtGui.QTextCursor.MoveMode.MoveAnchor)
            self.setTextCursor(cursor)
        elif ev.matches(QtGui.QKeySequence.StandardKey.Cut) and self._cursor_to_input() != cursor:
            pass
        elif key == _Key.Key_Backspace:
            self._backspace(ev)
        else:
            if ev.text() and ev.text().isprintable() or key == _Key.Key_Delete \
                    or ev.matches(QtGui.QKeySequence.StandardKey.Paste):
                self._cursor_to_input()
            super().keyPressEvent(ev)
            if popup.isVisible():
                self._narrow()

    def _answer(self, ev) -> bool:
        """A key typed for `read_line`: True if it ends the line, or means nothing in one. The others edit it as ever."""
        key = ev.key()
        if key in (_Key.Key_Return, _Key.Key_Enter):
            self._line = self.source()
            self.reading.exit(0)
        elif _is_interrupt(ev):
            self.stop_reading()
        elif _is_control(ev, _Key.Key_D) and not self.source():
            self.reading.exit(_END_OF_INPUT)
        else:
            return key in (_Key.Key_Up, _Key.Key_Down, _Key.Key_Tab) or _is_control(ev, _Key.Key_L)
        return True

    @staticmethod
    def _same_block(a, b) -> bool:
        return a.blockNumber() == b.blockNumber()

    def _enter(self, force=False):
        cursor = self._cursor_to_input()
        rest = self._between(cursor.position(), self._end().position())
        source = self.source()
        indent = self.shell.needs_more(source)
        if not force and indent is None and ("\n" not in rest):
            self.execute()
            return
        if indent is None or rest.strip():  # as the line the cursor is in
            line = cursor.block().text()
            if self._same_block(cursor, self._start):
                line = line[self._start.positionInBlock():]
            indent = line[:len(line) - len(line.lstrip())]
        cursor.removeSelectedText()
        self._type(cursor, "\n" + indent)
        self.setTextCursor(cursor)
        self.ensureCursorVisible()

    def _backspace(self, ev):
        """As ever, but never beyond the beginning of what is typed."""
        cursor = self._cursor_to_input()
        start = self._start.position()
        before = self._between(start, cursor.position())
        if cursor.hasSelection():
            cursor.removeSelectedText()
        elif not before:
            return
        elif ev.modifiers() & (_CTRL | QtCore.Qt.KeyboardModifier.AltModifier):
            cursor.movePosition(_Move.PreviousWord, _KEEP)
            cursor.setPosition(max(cursor.position(), start), _KEEP)
            cursor.removeSelectedText()
        else:
            line = before.rpartition("\n")[2]
            if line and not line.strip() and len(line) % 4 == 0:  # a whole indentation
                cursor.movePosition(_Move.PreviousCharacter, _KEEP, 4)
                cursor.removeSelectedText()
            else:
                cursor.deletePreviousChar()
        self.setTextCursor(cursor)
        if self._completer.popup().isVisible():
            self._narrow()

    def _recall(self, back) -> bool:
        """Up on the first line, or Down on the last: the cell before or after, among those that start like the text before the cursor. False if the cursor is on another line, or in the transcript."""
        cursor = self.textCursor()
        if cursor.position() < self._start.position():
            return False
        if not self._same_block(cursor, self._start if back else self._end()):
            return False
        if self._at is None:
            if not back:
                return True
            self._at, self._typed = len(self._cells), self.source()
            self._prefix = self._between(self._start.position(), cursor.position())
        at = self._at + (-1 if back else 1)
        while 0 <= at < len(self._cells) and not (
                self._cells[at].startswith(self._prefix) and self._cells[at] != self.source()):
            at += -1 if back else 1
        if at >= len(self._cells):
            self._at = None
            self.set_source(self._typed)
        elif at >= 0:
            self._at = at
            self.set_source(self._cells[at])
        if back:
            # On the first line, so that Up goes on.
            cursor = self.textCursor()
            cursor.setPosition(self._start.position())
            cursor.movePosition(_Move.EndOfBlock)
            self.setTextCursor(cursor)
        return True

    # ---- completion ---------------------------------------------------

    def _tab(self):
        cursor = self._cursor_to_input()
        source = self.source()
        position = len(self._between(self._start.position(), cursor.position()))
        line = source[:position].rpartition("\n")[2]
        if not line.strip():
            cursor.insertText(" " * (4 - len(line) % 4))
            return
        start, words = self.shell.complete(source, position)
        self._word_start = self._start.position() + start
        typed = source[start:position]
        if len(words) == 1:
            self._insert_completion(words[0])
        elif words:
            common = _common_prefix(words)
            if common.startswith(typed) and common != typed:
                self._insert_completion(common)
            self._completer.model().setStringList(words)
            self._narrow()

    def _narrow(self):
        """Show the completions that go on from what is typed by now."""
        cursor, popup = self.textCursor(), self._completer.popup()
        typed = self._between(self._word_start, cursor.position()) if cursor.position() >= self._word_start else " "
        self._completer.setCompletionPrefix(typed)
        if typed[-1:].isspace() or not self._completer.completionCount():
            popup.hide()
            return
        popup.setCurrentIndex(self._completer.completionModel().index(0, 0))
        rect = self.cursorRect()
        rect.setWidth(popup.sizeHintForColumn(0) + popup.verticalScrollBar().sizeHint().width() + 12)
        self._completer.complete(rect)

    def _insert_completion(self, word):
        cursor = self.textCursor()
        cursor.setPosition(self._word_start)
        cursor.setPosition(self.textCursor().position(), _KEEP)
        cursor.insertText(word)
        self.setTextCursor(cursor)

    # ---- pasting, dropping, the menu ------------------------------------

    def canInsertFromMimeData(self, source):
        return source.hasText() and (not self.running or self.reading is not None)

    def insertFromMimeData(self, source):
        if self.canInsertFromMimeData(source):
            cursor = self._cursor_to_input()
            cursor.removeSelectedText()
            self._type(cursor, " ".join(source.text().split("\n")) if self.reading else source.text())
            self.setTextCursor(cursor)
            self.ensureCursorVisible()

    def inputMethodEvent(self, ev):
        self._cursor_to_input()
        super().inputMethodEvent(ev)

    def contextMenuEvent(self, ev):
        menu = QtWidgets.QMenu(self)
        menu.addAction("Copy", self.copy).setEnabled(self.textCursor().hasSelection())
        menu.addAction("Paste", self.paste).setEnabled(self.canPaste())
        menu.addSeparator()
        menu.addAction("Clear", self.clear).setEnabled(not self.running)
        menu.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.popup(ev.globalPos())


def _common_prefix(words) -> str:
    first, last = min(words), max(words)
    n = next((i for i, (a, b) in enumerate(zip(first, last)) if a != b), min(len(first), len(last)))
    return first[:n]
