"""The commands of the graphical interfaces - the dashboard (`difmapy.plots.dashboard`) and the macOS app (`difmapy.macapp`): each takes the observation and what was typed in its fields, as text, runs the method behind it and prints what that reports. `UserError` is a refusal, worded for the user. Nothing here touches Qt.

Also what both show and offer: `summary`, the data and the model in a line each; `fields`, the imaging setup as text; `SAVERS`, the products that can be saved; `BAYES_MODELS`; and `Tee`, which hands on whatever the session prints.
"""

from __future__ import annotations

import contextlib
import os
import re
import sys

from difmapy.units import format_flux, format_uvdist

__all__ = ["UserError", "Tee", "listening", "SAVERS", "BAYES_MODELS", "summary", "fields", "load", "smartflag", "selfcal", "gscale",
           "uvrange", "uvtaper", "mapsize", "save", "default_name"]

#: Source models the Bayesian `gscale` may compare, what they are called, and which of them are on to begin with.
BAYES_MODELS = (("clean", "CLEAN", False), ("gauss1", "1 Gaussian", True), ("gauss2", "2 Gaussians", True),
                ("gauss3", "3 Gaussians", True))
#: Taper value offered while no taper is set (the taper at the radius typed next to it).
DEFAULT_TAPER_VALUE = 0.5
#: Pixels a side beyond which a map is only made from Python: the images alone of a larger one take 10 GB.
MAX_NPIX = 16384

#: Terminal escape codes (the bold of the modelfit report), which the interfaces show as plain text.
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


class UserError(Exception):
    """A command refused, with a message for the user rather than a traceback."""


class Tee:
    """A stand-in for ``sys.stdout`` or ``sys.stderr`` that passes everything on to the real stream, and as plain text to each of `listeners`.

    Printing must never fail what printed: a report with a "±" on an ASCII stdout (the app started from Finder, a terminal without a UTF-8 locale) raised UnicodeEncodeError - a ValueError - which mapplot took for a failed fit and undid it.
    """

    def __init__(self, original, *listeners):
        self.original = original
        self.listeners = list(listeners)

    def write(self, s):
        # The listeners first: whatever happens to the stream below, the output is shown.
        if s:
            text = _ANSI.sub("", s)
            for listener in list(self.listeners):
                listener(text)
        if self.original is not None:
            try:
                self.original.write(s)
            except UnicodeEncodeError:
                enc = getattr(self.original, "encoding", None) or "ascii"
                self.original.write(s.encode(enc, "backslashreplace").decode(enc))
            except (OSError, ValueError):  # a closed or broken stream
                pass
        return len(s)

    def flush(self):
        try:
            if self.original is not None:
                self.original.flush()
        except (OSError, ValueError):
            pass

    def isatty(self):
        return bool(self.original is not None and self.original.isatty())

    def __getattr__(self, name):
        return getattr(self.original, name)


@contextlib.contextmanager
def listening(listener):
    """Hand whatever is printed meanwhile, errors included, to `listener` too."""
    tees = []
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if not isinstance(stream, Tee):
            setattr(sys, name, Tee(stream))
        tee = getattr(sys, name)
        tee.listeners.append(listener)
        tees.append((name, tee, stream))
    try:
        yield
    finally:
        for name, tee, stream in tees:
            tee.listeners.remove(listener)
            if tee is not stream and getattr(sys, name) is tee:
                setattr(sys, name, stream)


# ---- what is shown ------------------------------------------------------

def summary(obs) -> dict:
    """The ``observation`` and its ``model``, in a line of text each."""
    ncomp = len(obs.model)
    return {
        "observation": " · ".join((str(obs.source), _count(len(obs.antennas), "station"), _count(obs.nif, "IF"),
                                   " ".join(obs.pols), f"{100 * obs.flagged_fraction:.1f}% flagged")),
        "model": f"{_count(ncomp, 'component')}, {format_flux(obs.model_flux)}" if ncomp else "none",
    }


def _count(n, what) -> str:
    return f"{n} {what}{'' if n == 1 else 's'}"


def fields(obs) -> dict:
    """The imaging setup of `obs` as the fields show it: ``uvmin``, ``uvmax`` and ``radius`` in M-lambda, the taper ``value``, and ``npix`` (pixels) and ``cell`` (mas) of the map; empty for what is not set."""
    from difmapy.observation import MAS

    taper = 0.0 < obs._gauval < 1.0 and obs._gaurad > 0.0
    square = obs._nx == obs._ny
    return {
        "uvmin": format_uvdist(obs._uvmin) if obs._uvmin else "",
        "uvmax": format_uvdist(obs._uvmax) if obs._uvmax else "",
        "value": f"{obs._gauval:g}" if taper else f"{DEFAULT_TAPER_VALUE:g}",
        "radius": format_uvdist(obs._gaurad) if taper else "",
        "npix": "" if not obs._mapsize_set else f"{obs._nx}" if square else f"{obs._nx}x{obs._ny}",
        "cell": f"{obs._xinc / MAS:.6g}" if obs._mapsize_set else "",
    }


def _text(value) -> str:
    return str(value if value is not None else "").strip()


def _number(text, what, kind=float):
    """`text` as a number, or a refusal saying `what` it should have been."""
    try:
        return kind(_text(text))
    except ValueError:
        raise UserError(f'{what}, not "{text}"') from None


def _data(obs, what):
    if obs is None:
        raise UserError(f"{what}: no data loaded")
    return obs


def _model(obs, what):
    if not _data(obs, what).model:
        # Calibrating against an empty model gives NaN gains, which would poison the data.
        raise UserError(f"{what}: there is no model yet - CLEAN (c) or fit (m, f) one in the map first")
    return obs


# ---- the commands -------------------------------------------------------

def load(path, timeavg="", freqavg=""):
    """The observation in a UVFITS file or Measurement Set, as `difmapy.load` reads it. `timeavg` is a time with a unit ("10s"), `freqavg` a number of channels or "all"; empty for none."""
    import difmapy

    path = _text(path)
    if not path:
        raise UserError("load: choose a file first")
    if os.path.basename(path) == "table.dat":
        path = os.path.dirname(path)
    freqavg = _text(freqavg).lower() or None
    if freqavg not in (None, "all"):
        freqavg = _number(freqavg, 'load: the frequency average is a number of channels or "all"', int)
    try:
        obs = difmapy.load(path, timeavg=_text(timeavg) or None, freqavg=freqavg)
    except Exception as exc:
        raise UserError(f"load: could not load {path}: {exc}") from exc
    obs.header()
    return obs


def smartflag(obs, use_phases=True, antenna_sigma=""):
    """`smartflag` over all the data, testing the phases too unless `use_phases` is false, at the antenna sigma given (empty: 5)."""
    _data(obs, "smartflag")
    what = "smartflag: the antenna sigma is a positive number"
    sigma = _number(_text(antenna_sigma) or 5.0, what)
    if not sigma > 0:
        raise UserError(f'{what}, not "{_text(antenna_sigma)}"')
    return obs.smartflag(use_phases=bool(use_phases), antenna_sigma=sigma, quiet=False)


def selfcal(obs, phase=True, amp=False, converge=True, solint=""):
    """Self-calibrate: phase and/or amplitude, at the solution interval given (minutes as a bare number, or with a unit, or "scan"; empty for one solution per integration), alternating with `modelfit` until the fit converges when `converge` - which needs components with free parameters: a model of CLEAN components alone gets one round, with a note saying so."""
    _model(obs, "selfcal")
    if not (amp or phase):
        raise UserError("selfcal: tick phase, amplitude or both")
    if converge and not obs.nvariable:
        print("selfcal: the model has no free parameters (CLEAN components only), so there is "
              "nothing for modelfit to converge; running one selfcal round")
        converge = False
    return obs.selfcal(amp=bool(amp), phase=bool(phase), solint=_text(solint) or 0.0, converge=bool(converge),
                       quiet=False)


def gscale(obs, float_scale=False, bayes=False, models=()):
    """`gscale`, floating the flux scale if `float_scale`; with `bayes`, the Bayesian gscale over the source models given ("clean", "gauss1", ...)."""
    _model(obs, "gscale")
    if not bayes:
        return obs.gscale(float_scale=bool(float_scale), quiet=False)
    if not models:
        raise UserError("gscale: tick at least one source model for Bayes")
    return obs.gscale(float_scale=bool(float_scale), bayes=True, models=tuple(models), plot=False, quiet=False)


def uvrange(obs, uvmin="", uvmax=""):
    """Image only the visibilities between the two UV radii (M-lambda, or a number with a unit; an empty max is no limit), and re-image."""
    _data(obs, "uvrange").uvrange(_text(uvmin) or 0.0, _text(uvmax) or 0.0)
    _report(obs, "uvrange")


def uvtaper(obs, value="", radius=""):
    """Taper the gridding weights to `value` at `radius` (M-lambda, or with a unit); an empty or zero value turns the taper off. Re-images."""
    _data(obs, "uvtaper")
    value = _number(_text(value) or 0.0, "uvtaper: the value is a number between 0 and 1")
    obs.uvtaper(value, (_text(radius) or 0.0) if value else 0.0)
    _report(obs, "uvtaper")


def mapsize(obs, npix="", cell=""):
    """Make the maps `npix` pixels a side ("2048", or "2048x1024": width and height) of `cell` mas, and re-image. An empty field is chosen from the data, as `auto_mapsize` does: 4096 pixels, a tenth of the resolution each."""
    from difmapy.observation import DEFAULT_NPIX, DEFAULT_OVERSAMPLE

    _data(obs, "mapsize")
    what = 'mapsize: the size is a number of pixels, "2048", or a width and a height, "2048x1024"'
    sides = [_number(n, what, int) for n in re.split(r"\s*[x×,\s]\s*", _text(npix).lower() or f"{DEFAULT_NPIX}")]
    if len(sides) > 2:
        raise UserError(f'{what}, not "{npix}"')
    if max(sides) > MAX_NPIX:
        raise UserError(f"mapsize: {max(sides)} pixels a side take a lot of memory; if you mean it, call mapsize() in Python")
    size = _number(re.sub(r"\s*mas$", "", _text(cell)) or obs.estimated_resolution() / DEFAULT_OVERSAMPLE,
                   "mapsize: the cell size is a number of mas")
    before = {name: getattr(obs, name) for name in obs._IMAGING}
    obs.mapsize(sides[0], size, ny=sides[-1])
    try:
        obs.invert(verbose=False)
    except RuntimeError:
        vars(obs).update(before)
        raise
    east, _west, _south, north = obs.extent
    minor = obs.estimated_beam[1]
    print(f"mapsize: {obs._nx}x{obs._ny} pixels of {size:.4g} mas, a field of {2 * east:.4g} x {2 * north:.4g} mas "
          f"whose inner half can be cleaned; {minor / size:.3g} pixels across the beam's minor axis")
    obs._warn_beyond("mapsize")
    if minor < 3.0 * size:
        print("mapsize: fewer than 3 pixels across the beam: use smaller ones to clean or fit in this map")


def _report(obs, what):
    """Re-image `obs` and print the beam that its UV range and taper now give (after `uvrange` or `uvtaper`, named by `what`)."""
    obs.invert(verbose=False)
    bmaj, bmin, bpa = obs.estimated_beam
    hi = f"{format_uvdist(obs._uvmax)} M-lambda" if obs._uvmax else "no limit"
    taper = (f"taper {obs._gauval:g} at {format_uvdist(obs._gaurad)} M-lambda"
             if 0.0 < obs._gauval < 1.0 and obs._gaurad > 0.0 else "no taper")
    print(f"{what}: uv range {format_uvdist(obs._uvmin)} M-lambda to {hi}, {taper}; "
          f"beam {bmaj:.4g} x {bmin:.4g} mas at {bpa:.4g} deg")


# ---- saving -------------------------------------------------------------

def _native_suffix(casa, aips):
    """A default suffix that depends on the data's native table format."""
    return lambda obs: casa if obs.caltable_formats()[0] == "casa" else aips


def _save_session(obs, path):
    root, ext = os.path.splitext(path)
    obs.save(root if ext.lower() in (".uvf", ".fits", ".ms") else path)


#: What can be saved: kind -> (button label, dialog title, file filter, default suffix (or a function of the observation giving it), writer(obs, path)).
SAVERS = {
    "clean": ("Restored map", "Save the restored (CLEAN) map", "FITS (*.fits)", ".clean.fits",
              lambda obs, p: obs.wmap(p)),
    "dirty": ("Dirty map", "Save the residual (dirty) map", "FITS (*.fits)", ".dirty.fits",
              lambda obs, p: obs.wdmap(p)),
    "beam": ("Dirty beam", "Save the dirty beam", "FITS (*.fits)", ".beam.fits",
             lambda obs, p: obs.wbeam(p)),
    "model": ("Model", "Save the model", "difmap model (*.mod)", ".mod",
              lambda obs, p: obs.wmodel(p)),
    "uvfits": ("Visibilities", "Save the calibrated visibilities", "UVFITS (*.uvf *.uvfits)", ".uvf",
               lambda obs, p: obs.wobs(p)),
    "caltable": ("Calibration table", "Save the calibration table", "All files (*)",
                 _native_suffix(".G", ".TASAV.FITS"), lambda obs, p: obs.savecaltable(p)),
    "flags": ("Flags", "Save the flags added in the session", "All files (*)",
              _native_suffix(".flagcmd", ".FG.TASAV.FITS"), lambda obs, p: obs.wflags(p)),
    "corrections": ("Gain corrections", "Save the amplitude corrections per station and IF", "JSON (*.json)",
                    ".corrections.json", lambda obs, p: obs.wcorrections(p)),
    "session": ("Whole session", "Save the whole session (prefix)", "All files (*)", "",
                _save_session),
}


def default_name(obs, kind) -> str:
    """The file name to offer for saving `kind`: the data's name with the product's suffix."""
    suffix = SAVERS[kind][3]
    return os.path.splitext(obs.filename or "difmapy")[0] + (suffix(obs) if callable(suffix) else suffix)


def save(obs, kind, path):
    """Write one product of the session (`kind`: a key of `SAVERS`) to `path`, and return the path."""
    _data(obs, "save")
    if kind not in SAVERS:
        raise UserError(f"save: nothing called {kind!r} to save")
    label, _title, _filter, _suffix, write = SAVERS[kind]
    write(obs, path)
    print(f"saved {label.lower()}: {path}")
    return path
