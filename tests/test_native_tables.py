"""Measurement Sets read and written through another table tool than casatools' (`difmapy.io.tables`): vlbipy's gives the same files."""

import os
import shutil

import numpy as np
import pytest

casatools = pytest.importorskip("casatools")
compat = pytest.importorskip("vlbipy.casacore_format.compat")
if not hasattr(compat.table, "new_like"):
    pytest.skip("this vlbipy cannot write Measurement Sets natively", allow_module_level=True)

from test_ms import ms_path  # noqa: F401  (the simulated MS)

import difmapy
from difmapy.io import tables
from difmapy.io.ms import save_averaged_ms, save_ms


class NativeOnly(compat.NativeTools):
    """vlbipy's tools, failing where they would hand over to casatools."""

    class table(compat.table):
        def _promote_to_casatools(self, reason=""):
            raise AssertionError(f"casatools needed for {reason}")


@pytest.fixture(autouse=True)
def default_tools():
    yield
    tables.use(None)


@pytest.fixture(scope="module")
def sources(ms_path, tmp_path_factory):  # noqa: F811
    """The simulated data as an MS and as a Multi-MS with the two spectral windows in different parts."""
    casatasks = pytest.importorskip("casatasks")
    multi = str(tmp_path_factory.mktemp("multi") / "sim.mms")
    casatasks.partition(vis=ms_path, outputvis=multi, separationaxis="spw", numsubms=2, datacolumn="all", flagbackup=False)
    return {"ms": ms_path, "mms": multi}


def columns(path):
    """Every column of the MS and of its subtables, read by casatools."""
    tb, out = casatools.table(), {}
    for sub in [""] + sorted(s for s in os.listdir(path) if os.path.isfile(os.path.join(path, s, "table.dat"))):
        tb.open(os.path.join(path, sub))
        for name in tb.colnames():
            try:
                out[sub, name] = tb.getcol(name)
            except RuntimeError:  # undefined cells, or of different shapes
                out[sub, name] = None
        tb.close()
    return out


def same(first, second):
    a, b = columns(first), columns(second)
    assert set(a) == set(b)
    for key, value in a.items():
        assert (value is None) == (b[key] is None), key
        if value is not None:
            np.testing.assert_array_equal(value, b[key], err_msg=str(key))


def state(obs):
    core = obs._core
    return [*core.calibrated_cube(), core.flags(), *core.rows(), core.inttimes(), core._ms_origin["ms_row"]]


@pytest.mark.parametrize("kind", ["ms", "mms"])
def test_the_same_data_is_loaded(sources, kind):
    expected = difmapy.load(sources[kind], stokes=None)
    tables.use(NativeOnly())
    for a, b in zip(state(expected), state(difmapy.load(sources[kind], stokes=None))):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("kind", ["ms", "mms"])
def test_the_same_files_are_written(sources, kind, tmp_path):
    for name, tools in (("casa", None), ("native", NativeOnly())):
        tables.use(tools)
        work = str(tmp_path / f"{name}.{kind}")
        shutil.copytree(sources[kind], work, symlinks=True)
        obs = difmapy.load(work, stokes=None)
        obs.flag(station="AN1", tmin=float(obs._core.times()[3]))
        assert obs.save_flags(quiet=False) > 0
        save_ms(obs._core, str(tmp_path / f"{name}_full.{kind}"), data_column="CORRECTED_DATA")
        averaged = difmapy.load(work, timeavg=180, freqavg=2)
        save_averaged_ms(averaged._core, str(tmp_path / f"{name}_avg.ms"))
        averaged.flag(station="AN2")
        assert averaged.save_flags(quiet=False) > 0
    for suffix in (f".{kind}", f"_full.{kind}", "_avg.ms"):
        same(str(tmp_path / f"casa{suffix}"), str(tmp_path / f"native{suffix}"))


def test_rows_that_were_not_loaded_keep_their_data(sources, tmp_path):
    """A new CORRECTED_DATA is readable in full: rows difmapy skips (here autocorrelations) hold DATA."""
    work = str(tmp_path / "work.ms")
    shutil.copytree(sources["ms"], work)
    tb = casatools.table()
    tb.open(work, nomodify=False)
    ant2 = tb.getcol("ANTENNA2")
    ant2[:3] = tb.getcol("ANTENNA1")[:3]
    tb.putcol("ANTENNA2", ant2)
    if "CORRECTED_DATA" in tb.colnames():
        tb.removecols(["CORRECTED_DATA"])
    tb.close()
    for name, tools in (("casa", None), ("native", NativeOnly())):
        tables.use(tools)
        out = save_ms(difmapy.load(work, stokes=None)._core, str(tmp_path / f"{name}.ms"))
        tb.open(out)
        np.testing.assert_array_equal(tb.getcol("CORRECTED_DATA")[..., :3], tb.getcol("DATA")[..., :3])
        tb.close()


def test_without_any_table_tool_the_error_says_what_to_install(monkeypatch, sources):
    import importlib

    def missing(name, *_):
        raise ImportError(name)
    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(ImportError, match="casatools or vlbipy"):
        difmapy.load(sources["ms"])
