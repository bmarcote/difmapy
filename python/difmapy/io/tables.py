"""Where the tables of Measurement Sets and CASA calibration tables are read and written.

By default with casatools. Without it, or when `use` says so, with another package that has a ``table`` working like casatools': vlbipy has one (``vlbipy.casacore_format``) that needs no CASA, reads a Multi-MS as one table, and hands over arrays without reordering them.
"""

from __future__ import annotations

import importlib

import numpy as np

__all__ = ["use", "get", "rows_first"]

_tools = None


def use(tools) -> None:
    """Take the tables from `tools`, an object or module with a casatools-like ``table``; None returns to the default."""
    global _tools
    _tools = tools


def get(purpose: str):
    """The tools in use: those given to `use`, else casatools, else vlbipy's. `purpose` says in the ImportError what needed them."""
    if _tools is not None:
        return _tools
    try:
        return importlib.import_module("casatools")
    except ImportError:
        pass
    try:
        return importlib.import_module("vlbipy.casacore_format.compat").NativeTools()
    except ImportError as exc:
        raise ImportError(f"{purpose} requires casatools or vlbipy: pip install casatools") from exc


def rows_first(selection, column: str) -> np.ndarray:
    """A column of a query result with the rows on the first axis: [n, nchan, ncorr] for a cube."""
    if hasattr(selection, "rows_first"):
        return np.asarray(selection.rows_first(column))
    values = np.asarray(selection.getcol(column))
    return np.transpose(values, tuple(range(values.ndim))[::-1])
