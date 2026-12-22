"""Source models fitted free of the station gains (`Observation.closurefit`), and the closure invariants behind them.

Every calibration error of a station multiplies the visibilities of all its baselines, ``V_ab = g_a conj(g_b) M_ab + noise``, and drops out of the *closure invariants*: with `N` stations, ``N^2 - 3N + 1`` real numbers per integration that depend on the source alone. They are the closure phases and the closure amplitudes together, kept as complex numbers (Thyagarajan, Nityananda & Samuel 2022, arXiv:2108.11399). Self-calibration cannot change them, so they say whether a model is right where the visibilities only say that model and gains agree.

`modelfit` and `selfcal` in turn fit the model to data carrying the errors of the gains, and the gains to that model: an error shared by both stays. Here the gains are eliminated instead, so the model never sees them:

1. **The gains are solved with every trial model** and projected out of its derivatives (variable projection). In the frame of the predicted visibility, the log-amplitudes act on the radial part of the residual and the phases on the tangential one, so each is a small linear system per integration. What remains is the information of the closure invariants, with the noise still Gaussian: no ratio of noisy visibilities is formed.
2. **Phases are free in every integration; amplitudes are not.** The log-amplitude of a station is a level per IF for the whole observation (prior `amp_prior`) plus a deviation per integration (prior `amp_drift`). Closures alone cannot tell the size of a smooth source from amplitudes falling towards the outer stations; that the errors of the Tsys are nearly constant while the baselines rotate does. ``amp_drift = inf`` leaves the closures alone.
3. **A fractional error floor** (`error_floor`, 1%) stands for what no station gain describes (bandpass mismatch, polarization leakage). Without it a few baselines between the largest dishes decide the fit of a bright source.
4. **New components are searched where they help with the gains solved again**: the expected drop of chi-squared at every position, not the peak of a residual map - half of an off-centre component is taken up by the gains. At the limit every component is taken out in turn and searched for again.
5. **A component has to repeat.** What no station gain describes and the noise does not include (a baseline or a subband in error, structure the Gaussians cannot follow) also asks for components, at any chi-squared. The flux of each is measured on its own in independent parts of the data (blocks of time, halves of the IFs), and one whose fluxes scatter too much for their mean is taken out (`component_repeats`).

Closures hold neither the total flux density nor the position. The priors on the levels keep the flux scale of the array; the position is that of the visibilities as they are calibrated.
"""

from __future__ import annotations

import math
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

__all__ = ["ClosureData", "closure_chisq", "closure_data", "closure_invariants", "component_repeats", "fit_components",
           "position_shift", "station_variations"]

MAS = math.pi / 180.0 / 3600e3
#: Visibility of a circular Gaussian: ``exp(-GAUSS * (fwhm * uv distance)^2)``.
GAUSS = math.pi ** 2 / (4.0 * math.log(2.0))
#: Smallest component width [mas]: a point source for any array on Earth.
MIN_WIDTH = 1e-3
#: Iterations of the gains with each trial model: from nothing, and from the gains of the model before it (whose
#: chi-squared is then right to 1e-6; it converges quadratically).
COLD_ITERATIONS, WARM_ITERATIONS = 16, 3
#: Integrations x IFs on which new components are searched (evenly spread; the fits kept use all of them).
SEARCH_UNITS = 200
#: A component may end up this many times the half-width searched away from the first one, and be this many times as wide
#: (3C395: jet emission 74 mas out and 44 mas wide with 43 searched). Beyond, only an error of the shortest baselines asks
#: for it (4C 39.25: 0.2 Jy, 450 mas out and 136 mas wide).
MAX_DISTANCE, MAX_WIDTH = 2.5, 1.5
#: Parts of the data the components are compared between: blocks of time x halves of the IFs.
TIME_BLOCKS, IF_HALVES = 4, 2
#: Gap [s] between two integrations that starts another scan, for `station_variations`.
SCAN_GAP = 60.0


@dataclass(frozen=True)
class ClosureData:
    """The selected visibilities, one *unit* (row) per integration and IF, one column per baseline (0 weight: none)."""

    vis: np.ndarray       # complex [unit, baseline], a -> b with a < b
    weight: np.ndarray    # 1 / sigma^2 of the real (and of the imaginary) part
    u: np.ndarray         # wavelengths
    v: np.ndarray
    ant1: np.ndarray      # [baseline]
    ant2: np.ndarray
    time: np.ndarray      # [unit]
    if_index: np.ndarray  # [unit]
    antennas: tuple

    @property
    def nant(self) -> int:
        return len(self.antennas)

    def take(self, units) -> "ClosureData":
        return replace(self, **{k: getattr(self, k)[units] for k in ("vis", "weight", "u", "v", "time", "if_index")})

    def with_floor(self, floor: float) -> "ClosureData":
        """The same with ``floor * |V|`` added in quadrature to the noise."""
        if not floor:
            return self
        good = self.weight > 0
        w = np.where(good, 1.0 / (1.0 / np.where(good, self.weight, 1.0) + (floor * np.abs(self.vis)) ** 2), 0.0)
        return replace(self, weight=w)

    @property
    def present(self) -> np.ndarray:
        """Whether each station has data in each unit, [unit, station]."""
        here = np.zeros((len(self.vis), self.nant), bool)
        for k in range(len(self.ant1)):
            good = self.weight[:, k] > 0
            here[good, self.ant1[k]] = True
            here[good, self.ant2[k]] = True
        return here

    @property
    def nclosure(self) -> int:
        """Independent real numbers left once a complex gain per station and unit is taken out (N^2 - 3N + 1 each)."""
        stations = self.present.sum(axis=1)
        return int(2 * (self.weight > 0).sum() - (2 * stations - 1).sum())

    @property
    def resolution(self) -> float:
        """1 / the longest baseline, in mas."""
        return 1.0 / float(np.hypot(self.u, self.v)[self.weight > 0].max()) / MAS


def closure_data(obs, uvmin: float = 0.0, uvmax: float = 0.0, model: bool = False) -> ClosureData:
    """The calibrated, unflagged visibilities of the selection of `obs`, arranged by integration, IF and baseline.
    With `model`, those of its model in their place (same weights and order)."""
    core = obs._core
    vis, weight = (np.asarray(x) for x in core.stream_vis())
    if model:
        vis = np.asarray(core.full_model())
    time, ant1, ant2, u, v, _ = (np.asarray(x) for x in core.rows())
    selection = core.selection()
    freq = np.asarray(selection["if_freq"], float)
    used = np.asarray(selection["if_used"], bool)
    ant1, ant2 = ant1.astype(int), ant2.astype(int)
    nant, nif = len(obs.antennas), vis.shape[1]
    a, b = np.triu_indices(nant, 1)
    column = np.full((nant, nant), -1)
    column[a, b] = np.arange(len(a))
    times, unit = np.unique(time, return_inverse=True)
    col = column[np.minimum(ant1, ant2), np.maximum(ant1, ant2)]
    cross = col >= 0
    swap = ant1 > ant2
    shape = (len(times), nif, len(a))
    V, W, U, X = np.zeros(shape, complex), np.zeros(shape), np.zeros(shape), np.zeros(shape)
    sign = np.where(swap, -1.0, 1.0)
    for k in range(nif):
        uk, vk = sign * u * freq[k], sign * v * freq[k]
        w = np.where(used[k], np.maximum(weight[:, k], 0.0), 0.0).astype(float)
        radius = np.hypot(uk, vk)
        w = np.where((radius < uvmin) | ((radius > uvmax) if uvmax > 0 else False), 0.0, w)
        at = (unit[cross], k, col[cross])
        V[at] = np.where(swap, np.conj(vis[:, k]), vis[:, k])[cross]
        W[at], U[at], X[at] = w[cross], uk[cross], vk[cross]
    flat = [x.reshape(-1, len(a)) for x in (V, W, U, X)]
    data = ClosureData(*flat, a, b, np.repeat(times, nif), np.tile(np.arange(nif), len(times)), tuple(obs.antennas))
    return data.take((data.weight > 0).sum(axis=1) >= 3)


def closure_invariants(data: ClosureData, unit: int) -> tuple[np.ndarray, list]:
    """The complex closure invariants of one unit, and the stations ``(reference, j, k)`` of each.

    The *advariant* of a triangle, ``V_0j V_k0 / conj(V_jk)``, has the closure phase as its phase and keeps of all the
    gains only ``|g_0|^2`` of the reference station 0. Every triangle with that station is taken, and all are divided
    by their quadratic mean, which removes it: (N-1)(N-2)/2 complex numbers, one real constraint.
    """
    n = data.nant
    full = np.full((n, n), np.nan + 0j)
    good = data.weight[unit] > 0
    a, b = data.ant1[good], data.ant2[good]
    full[a, b] = data.vis[unit, good]
    full[b, a] = np.conj(full[a, b])
    ref = int(np.argmax(np.isfinite(full).sum(axis=1)))
    others = [i for i in range(n) if i != ref]
    stations = [(ref, j, k) for x, j in enumerate(others) for k in others[x + 1:]
                if np.isfinite(full[ref, j]) and np.isfinite(full[k, ref]) and np.isfinite(full[j, k]) and full[j, k]]
    if not stations:
        return np.zeros(0, complex), []
    adv = np.array([full[r, j] * full[k, r] / np.conj(full[j, k]) for r, j, k in stations])
    return adv / math.sqrt(float((np.abs(adv) ** 2).mean())), stations


# ----------------------------------------------------------------------
# the model: rows of (flux [Jy], x, y [mas], fwhm [mas]), circular Gaussians
# ----------------------------------------------------------------------


def _model(theta, data, derivatives=False):
    r2 = (data.u ** 2 + data.v ** 2) * MAS ** 2
    M, J = np.zeros_like(data.vis), []
    for flux, x, y, width in theta:
        e = np.exp(-GAUSS * width * width * r2) * np.exp(2j * np.pi * MAS * (data.u * x + data.v * y))
        M += flux * e
        if derivatives:
            J += [e, 2j * np.pi * MAS * data.u * flux * e, 2j * np.pi * MAS * data.v * flux * e,
                  -2.0 * GAUSS * width * r2 * flux * e]
    return (M, np.stack(J, axis=-1)) if derivatives else M


# ----------------------------------------------------------------------
# the gains
# ----------------------------------------------------------------------


class _Gains:
    """Log-amplitude levels [if, station], their deviations and the phases [unit, station]."""

    def __init__(self, data, prior, drift):
        self.p_level = 1.0 / prior ** 2 if math.isfinite(prior) else 1e-6
        self.p_drift = 1.0 / drift ** 2 if math.isfinite(drift) else 1e-6
        self.nif = int(data.if_index.max()) + 1
        self.level = np.zeros((self.nif, data.nant))
        self.drift = np.zeros((len(data.vis), data.nant))
        self.phase = None

    def copy(self, units=None):
        g = object.__new__(_Gains)
        g.__dict__.update(self.__dict__)
        g.level = self.level.copy()
        g.drift = self.drift.copy() if units is None else self.drift[units]
        g.phase = None if self.phase is None else (self.phase.copy() if units is None else self.phase[units])
        return g

    def restarted(self, data):
        """These levels for `data`; the deviations and phases are to be solved."""
        g = self.copy()
        g.drift, g.phase = np.zeros((len(data.vis), data.nant)), None
        return g

    def factor(self, data):
        amp = self.level[data.if_index] + self.drift
        a, b = data.ant1, data.ant2
        return np.exp(amp[:, a] + amp[:, b] + 1j * (self.phase[:, a] - self.phase[:, b]))

    def penalty(self) -> float:
        return float(self.p_drift * (self.drift ** 2).sum() + self.p_level * (self.level ** 2).sum())


def _by_station(data, x, sign):
    """Sum ``x`` [unit, baseline, ...] over the baselines of each station, ``sign`` times on their second end."""
    ends = np.zeros((data.nant, len(data.ant1)))
    column = np.arange(len(data.ant1))
    ends[data.ant1, column], ends[data.ant2, column] = 1.0, sign
    return ends @ x if x.ndim == 3 else x @ ends.T


class _Projector:
    """The normal equations of the gains around one prediction, and what they leave of any other direction."""

    def __init__(self, data, gains, amplitude):
        n = data.nant
        eye = np.eye(n)[None]
        power = np.zeros((len(amplitude), n, n))
        power[:, data.ant1, data.ant2] = data.weight * amplitude ** 2
        power = power + power.transpose(0, 2, 1)
        diagonal = eye * power.sum(axis=2)[:, :, None]
        phase = diagonal - power
        scale = np.trace(phase, axis1=1, axis2=2)[:, None, None] / n + 1e-30
        # The common phase is free: a tiny ridge fixes it; a station without data gets a unit diagonal.
        absent = (phase.diagonal(axis1=1, axis2=2) == 0)[:, :, None] * eye
        self.data, self.gains, self.wq = data, gains, data.weight * amplitude
        self.phase_inv = np.linalg.inv(phase + 1e-9 * scale * eye + absent)
        self.amp = diagonal + power
        self.amp_inv = np.linalg.inv(self.amp + gains.p_drift * eye)
        self.keep = gains.p_drift * self.amp_inv        # what the deviations leave to the levels
        self.level_inv = np.linalg.inv(self._levels(self.keep @ self.amp) + gains.p_level * eye)

    def _levels(self, x):
        out = np.zeros((self.gains.nif,) + x.shape[1:])
        np.add.at(out, self.data.if_index, x)
        return out

    def rhs(self, residual):
        """Right-hand sides of the phases, the deviations and the levels for the (rotated) residual."""
        g = self.gains
        phase = _by_station(self.data, self.wq * residual.imag, -1)
        amp = _by_station(self.data, self.wq * residual.real, 1)
        drift = amp - g.p_drift * g.drift
        level = self._levels((self.keep @ (amp - g.p_drift * g.drift)[:, :, None])[:, :, 0] + g.p_drift * g.drift)
        return phase, drift, level - g.p_level * g.level

    def step(self, residual):
        phase, drift, level = self.rhs(residual)
        dl = np.clip((self.level_inv @ level[:, :, None])[:, :, 0], -0.4, 0.4)
        rest = drift - (self.amp @ dl[self.data.if_index][:, :, None])[:, :, 0]
        return (np.clip((self.phase_inv @ phase[:, :, None])[:, :, 0], -1.0, 1.0),
                np.clip((self.amp_inv @ rest[:, :, None])[:, :, 0], -0.4, 0.4), dl)

    def directions(self, J):
        """Each direction [unit, baseline, k] on the gains: (phases, deviations, levels), and solved for them."""
        w = self.wq[:, :, None]
        phase, amp = _by_station(self.data, w * J.imag, -1), _by_station(self.data, w * J.real, 1)
        level = self._levels(self.keep @ amp)
        return (phase, amp, level), (self.phase_inv @ phase, self.amp_inv @ amp, self.level_inv @ level)


def _solve_gains(data, M, gains, niter=60, tol=1e-5):
    n = data.nant
    a, b = data.ant1, data.ant2
    if gains.phase is None:
        # Phases of the leading eigenvector of V conj(M): right whatever the phase errors, without wraps.
        K = np.zeros((len(data.vis), n, n), complex)
        K[:, a, b] = np.sqrt(data.weight) * data.vis * np.conj(M) / np.maximum(np.abs(M), 1e-30)
        gains.phase = np.angle(np.linalg.eigh(K + np.conj(K.transpose(0, 2, 1)))[1][:, :, -1])
    for _ in range(niter):
        P = M * gains.factor(data)
        residual = (data.vis - P) * np.exp(-1j * np.angle(P))
        dp, dd, dl = _Projector(data, gains, np.abs(P)).step(residual)
        gains.phase += dp
        gains.drift += dd
        gains.level += dl
        if max(np.abs(dp).max(), np.abs(dd).max(), np.abs(dl).max()) < tol:
            break
    return gains


def _cost(data, theta, gains):
    M = _model(theta, data)
    gains = _solve_gains(data, M, gains.copy(), COLD_ITERATIONS if gains.phase is None else WARM_ITERATIONS)
    chisq = float((data.weight * np.abs(data.vis - M * gains.factor(data)) ** 2).sum())
    return chisq + gains.penalty(), gains


# ----------------------------------------------------------------------
# the fit
# ----------------------------------------------------------------------


def _fit(data, theta, gains, niter=60, tol=1e-5):
    """Levenberg-Marquardt on the components with the gains projected out; the first component keeps its position."""
    theta, damping = np.array(theta, float), 1e-3
    cost, gains = _cost(data, theta, gains)
    w = data.weight
    for _ in range(niter):
        M, J = _model(theta, data, derivatives=True)
        G = gains.factor(data)
        P = M * G
        turn = np.exp(-1j * np.angle(P))
        residual, J = (data.vis - P) * turn, J * (G * turn)[:, :, None]
        H = np.einsum("ub,ubi,ubj->ij", w, J.real, J.real) + np.einsum("ub,ubi,ubj->ij", w, J.imag, J.imag)
        grad = np.einsum("ub,ubi->i", w * residual.real, J.real) + np.einsum("ub,ubi->i", w * residual.imag, J.imag)
        projector = _Projector(data, gains, np.abs(P))
        for B, X, y in zip(*projector.directions(J), projector.rhs(residual)):
            H -= np.einsum("uni,unj->ij", B, X)
            grad -= np.einsum("uni,un->i", X, y)
        free = np.ones(len(grad), bool)
        free[1:3] = False
        H, grad = np.where(np.outer(free, free), H, 0.0), np.where(free, grad, 0.0)
        scale = np.maximum(np.diag(H), 1e-9 * np.diag(H).max())
        for _ in range(12):
            step = np.linalg.lstsq(H + np.diag(np.where(free, damping * scale, 1.0)), grad, rcond=1e-14)[0]
            trial = theta + step.reshape(theta.shape)
            trial[:, 3] = np.maximum(np.abs(trial[:, 3]), MIN_WIDTH)
            new, new_gains = _cost(data, trial, gains)
            if new < cost:
                break
            damping *= 6.0
        else:
            break
        done = cost - new < tol * cost
        theta, cost, gains, damping = trial, new, new_gains, max(damping / 5.0, 1e-9)
        if done:
            break
    return theta, cost, gains


def _search(data, theta, gains, half, cell):
    """Expected drop of chi-squared for a point added at every position, the gains solved again; and its flux."""
    axis = np.arange(-round(half / cell), round(half / cell) + 1) * cell
    P = _model(theta, data) * gains.factor(data)
    turn = np.exp(-1j * np.angle(P))
    residual, G, w = (data.vis - P) * turn, gains.factor(data) * turn, data.weight
    projector = _Projector(data, gains, np.abs(P))
    gradient, curvature = np.zeros((len(axis),) * 2), np.zeros((len(axis),) * 2)
    east = np.exp(2j * np.pi * MAS * data.u[:, :, None] * axis)
    natural = float((w * np.abs(G) ** 2).sum())
    for row, y in enumerate(axis):
        z = (G * np.exp(2j * np.pi * MAS * data.v * y))[:, :, None] * east
        gradient[row] = np.tensordot(w * np.conj(residual), z, 2).real
        curvature[row] = natural
        for B, X in zip(*projector.directions(z)):
            curvature[row] -= np.einsum("unx,unx->x", B, X)
    # Where a point cannot be told from a change of the gains the curvature vanishes: not a detection.
    curvature = np.maximum(curvature, 1e-3 * natural)
    flux = gradient / curvature
    return axis, np.where(flux > 0, gradient * flux, 0.0), flux


def _seeds(axis, drop, flux, count):
    inner = drop[1:-1, 1:-1]
    highest = np.max([np.roll(drop, (i, j), (0, 1))[1:-1, 1:-1] for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=0)
    at = np.argwhere((inner >= highest) & (inner > 0)) + 1
    at = sorted(at.tolist(), key=lambda p: -drop[p[0], p[1]])[:count]
    return [(flux[y, x], axis[x], axis[y]) for y, x in at]


def _parts(data: ClosureData) -> np.ndarray:
    """The part of the data each unit belongs to: `TIME_BLOCKS` blocks with as many integrations, x `IF_HALVES`."""
    times, at = np.unique(data.time, return_inverse=True)
    block = at * TIME_BLOCKS // len(times)
    nif = int(data.if_index.max()) + 1
    return block * IF_HALVES + data.if_index * IF_HALVES // nif


def _repeats(data: ClosureData, theta: np.ndarray, gains) -> dict:
    G = gains.factor(data)
    P = _model(theta, data) * G
    turn = np.exp(-1j * np.angle(P))
    residual, w, projector = (data.vis - P) * turn, data.weight, _Projector(data, gains, np.abs(P))
    # Every component with a flux of 1 Jy: how the prediction changes with its flux, all of them at once.
    unit = np.stack([_model([[1.0, *row[1:]]], data) for row in theta], axis=-1) * (G * turn)[:, :, None]
    gradient = np.einsum("ub,ubi->ui", w * residual.real, unit.real) + np.einsum("ub,ubi->ui", w * residual.imag, unit.imag)
    curvature = np.einsum("ub,ubi->ui", w, np.abs(unit) ** 2)
    # The phases and deviations are those of each unit and are projected out; the levels are common to all of them.
    given, solved = projector.directions(unit)
    for B, X, y in zip(given[:2], solved[:2], projector.rhs(residual)[:2]):
        curvature -= np.einsum("uni,uni->ui", B, X)
        gradient -= np.einsum("uni,un->ui", X, y)
    part = _parts(data)
    total, weight = (np.stack([x[part == k].sum(axis=0) for k in np.unique(part)]) for x in (gradient, curvature))
    weight = np.maximum(weight, 1e-30)
    fluxes = theta[:, 0] + total / weight                                    # [part, component]
    mean = (weight * fluxes).sum(axis=0) / weight.sum(axis=0)
    n = len(fluxes)
    scatter = np.sqrt((weight * (fluxes - mean) ** 2).sum(axis=0) / weight.sum(axis=0) / max(n - 1, 1))
    error = np.maximum(scatter, 1.0 / np.sqrt(weight.sum(axis=0)))           # never better than the noise allows
    return {"parts": fluxes.T, "mean": mean, "error": error, "repeat": mean / error if n > 1 else np.full(len(theta), np.nan)}


def component_repeats(data: ClosureData, theta: np.ndarray, amp_prior: float = 0.2, amp_drift: float = 0.05) -> dict:
    """The flux of every component measured on its own in independent parts of the data, the station gains free.

    A component of the source has the same flux in each; one that stands for an error of some baselines, subbands or
    hours does not. Returns `parts` [component, part], their weighted `mean`, its `error` from the scatter between the
    parts and `repeat`, the mean in units of that error.
    """
    theta = np.asarray(theta, float)
    return _repeats(data, theta, _cost(data, theta, _Gains(data, amp_prior, amp_drift))[1])


def fit_components(data: ClosureData, ncomp: int = 5, amp_prior: float = 0.2, amp_drift: float = 0.05,
                   field: float = 0.0, seeds: int = 4, swaps: int = 2, starts: Optional[tuple] = None,
                   min_repeat: float = 15.0) -> dict:
    """Up to `ncomp` circular Gaussians fitted with the station gains eliminated; see the module text.

    A component is kept when chi-squared (scaled to one per closure) drops by twice what the Bayesian information
    criterion asks for its four parameters, and at the end only if its flux repeats between parts of the data to
    `min_repeat` times its error (`component_repeats`; 0 keeps all). `field` is the half-width searched [mas], 0 for 12
    resolution elements. Returns `components` (rows of flux, x, y, fwhm), `chisq` with these gains, the `level`
    (log-amplitude [if, station] of the data over the model), the `drift` rms per station, the `repeat` of every
    component and those `dropped` (rows of flux, x, y, fwhm, repeat).
    """
    n = max(data.nclosure, 1)
    res = data.resolution
    starts = starts or (0.1 * amp_prior, amp_prior)
    half = field or 12.0 * res
    some = np.arange(len(data.vis))[::max(1, len(data.vis) // SEARCH_UNITS)]
    few = data.take(some)
    start = 1.2 * float(np.median(np.abs(data.vis[data.weight > 0])))

    def physical(theta):
        """Emission, within `MAX_DISTANCE` and `MAX_WIDTH` of the area searched."""
        away = np.hypot(theta[:, 1] - theta[0, 1], theta[:, 2] - theta[0, 2])
        return bool((theta[:, 0] > 0).all() and (away < MAX_DISTANCE * half).all()
                    and (theta[:, 3] < MAX_WIDTH * half).all())

    def add(theta, gains):
        """The best fit with one more component, on some of the units, then on all."""
        near = gains.copy(some)
        tries = [_fit(few, np.vstack([theta, [f, x, y, w * res]]), near, niter=5)
                 for f, x, y in _seeds(*_search(few, theta, near, half, 0.5 * res), seeds) for w in (0.1, 0.8)]
        # A few steps tell the promising starts from the rest: only the best two are followed to the end, or the next
        # ones when those leave for a negative flux or the edge of the field.
        followed = []
        for trial in sorted((t for t in tries if physical(t[0])), key=lambda t: t[1]):
            end = _fit(few, trial[0], trial[2], niter=25)
            if physical(end[0]):
                followed.append(end)
                if len(followed) == 2:
                    break
        if not followed:
            return None
        best = min(followed, key=lambda t: t[1])
        new = _fit(data, best[0], best[2].restarted(data))
        return new if physical(new[0]) else None

    def grow(fit):
        while len(fit[0]) < ncomp:
            new = add(fit[0], fit[2])
            if new is None or fit[1] - new[1] < 8.0 * math.log(n) * max(1.0, new[1] / n):
                break
            fit = new
        return fit

    def improve(fit):
        for _ in range(swaps):
            better = False
            for i in range(len(fit[0]) - 1, 0, -1):
                without = _fit(data, np.delete(fit[0], i, axis=0), fit[2])
                new = add(without[0], without[2])
                if new is not None and fit[1] - new[1] > 0.003 * fit[1] + 5.0:
                    fit, better = new, True
            if not better:
                break
            fit = grow(fit)
        return fit

    def run(prior):
        """Grown with the levels held to `prior`, then fitted and searched again with the prior asked for."""
        fit = grow(min((_fit(data, [[start, 0.0, 0.0, w * res]], _Gains(data, prior, min(amp_drift, prior)))
                        for w in (0.15, 0.5, 1.5)), key=lambda t: t[1]))
        relaxed = _Gains(data, amp_prior, amp_drift)
        relaxed.level = fit[2].level.copy()
        return improve(grow(_fit(data, fit[0], relaxed)))

    # While the model is still one or two components, free amplitudes take up what it misses and it can grow into a
    # poor solution (3C345: chi-squared 6 per closure instead of 2, one station x0.34). Held tight at first they
    # cannot, but then a station really far off misleads it. With six sets of random station errors on 3C345 each way
    # failed once or twice and never both: both are run, and the better one is kept.
    with ThreadPoolExecutor(len(starts)) as pool:
        theta, cost, gains = min(pool.map(run, starts), key=lambda t: t[1])
    dropped = []
    repeats = _repeats(data, theta, gains)["repeat"]
    while min_repeat and len(theta) > 1 and np.nanmin(repeats[1:], initial=np.inf) < min_repeat:
        worst = 1 + int(np.nanargmin(repeats[1:]))                # the first one holds the position
        dropped.append([*theta[worst], repeats[worst]])
        theta, cost, gains = _fit(data, np.delete(theta, worst, axis=0), gains)
        repeats = _repeats(data, theta, gains)["repeat"]
    # Closures do not hold the flux scale, the priors only weakly: the median station sets it, as in gscale.
    seen = data.present
    typical = [np.median([gains.level[k, s] for k in range(gains.nif) if seen[data.if_index == k, s].any()])
               for s in range(data.nant) if seen[:, s].any()]
    shift = float(np.median(typical))
    chisq = cost - gains.penalty()
    gains.level -= shift
    theta = theta * [math.exp(2.0 * shift), 1.0, 1.0, 1.0]
    here = data.present
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        drift = np.sqrt(np.nanmean(np.where(here, gains.drift, np.nan) ** 2, axis=0))
    seen = np.array([[bool(here[data.if_index == k, s].any()) for s in range(data.nant)] for k in range(gains.nif)])
    scale = math.exp(2.0 * shift)
    return {"components": theta, "chisq": chisq, "nclosure": n, "level": np.where(seen, gains.level, np.nan),
            "drift": drift, "repeat": repeats, "dropped": [[row[0] * scale, *row[1:]] for row in dropped]}


def closure_chisq(data: ClosureData, model: np.ndarray) -> dict:
    """How far the closures of the data are from those of `model` (visibilities [unit, baseline]): every station gain
    is free in every unit. `chisq`, `nclosure`, and the reduced chi-squared of each `baseline` and `station`."""
    gains = _solve_gains(data, np.where(model == 0, 1e-30, model), _Gains(data, math.inf, math.inf))
    r2 = data.weight * np.abs(data.vis - model * gains.factor(data)) ** 2
    good = data.weight > 0
    share = data.nclosure / max(2 * good.sum(), 1)         # closures per real number: the rest went into the gains
    per_baseline, count = r2.sum(axis=0), 2 * good.sum(axis=0)
    station, station_count = np.zeros(data.nant), np.zeros(data.nant)
    for ends in (data.ant1, data.ant2):
        np.add.at(station, ends, per_baseline)
        np.add.at(station_count, ends, count)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"chisq": float(r2.sum()), "nclosure": data.nclosure, "baseline": per_baseline / (count * share),
                "station": station / (station_count * share)}


def station_variations(data: ClosureData, model: np.ndarray, interval: float = 20.0) -> list[dict]:
    """How much each station's phase and amplitude still move against `model` within every scan.

    The closures cannot show this: it is what a solution per scan leaves behind. The gains are solved in every
    integration, averaged over the IFs and `interval` seconds, and each scan's own mean is taken off; the phases are
    relative to the median station. One dict per scan and station: `station`, `start`, `stop` (the times of `data`),
    `bins`, `phase_rms`, `phase_range` (highest - lowest), `phase_error` (of one bin) [deg] and `amp_rms` (relative).
    """
    model = np.where(model == 0, 1e-30, model)
    gains = _solve_gains(data, model, _Gains(data, math.inf, math.inf))
    here = data.present
    amp = gains.level[data.if_index] + gains.drift
    power = _by_station(data, data.weight * np.abs(model * gains.factor(data)) ** 2, 1)      # 1 / phase error^2
    reference = int(np.argmax((power * here).sum(axis=0)))
    kept = here[:, reference]
    turned = np.where(here, np.exp(1j * (gains.phase - gains.phase[:, reference][:, None])), 0.0)
    times = np.unique(data.time)
    scan_of = np.cumsum(np.r_[0, np.diff(times) > SCAN_GAP])[np.searchsorted(times, data.time)]
    out = []
    for scan in np.unique(scan_of[kept]):
        rows = np.flatnonzero(kept & (scan_of == scan))
        start = data.time[rows].min()
        bins, at = np.unique(np.floor((data.time[rows] - start) / interval), return_inverse=True)
        if len(bins) < 3:
            continue
        shape = (len(bins), data.nant)
        z, w, a = np.zeros(shape, complex), np.zeros(shape), np.zeros(shape)
        weight = power[rows] * here[rows]
        for k in range(int(data.if_index.max()) + 1):
            mine = data.if_index[rows] == k
            if not mine.any():
                continue
            # Every IF has its own phase and level: they go first.
            total = (weight[mine] * turned[rows][mine]).sum(axis=0)
            level = (weight[mine] * amp[rows][mine]).sum(axis=0) / np.maximum(weight[mine].sum(axis=0), 1e-30)
            np.add.at(z, at[mine], weight[mine] * turned[rows][mine] * np.exp(-1j * np.angle(total)))
            np.add.at(a, at[mine], weight[mine] * (amp[rows][mine] - level))
            np.add.at(w, at[mine], weight[mine])
        seen = w > 0
        phase = np.where(seen, np.angle(z), np.nan)
        phase = phase - np.nanmedian(phase, axis=1, keepdims=True)
        for s in np.flatnonzero(seen.sum(axis=0) >= 3):
            x = phase[seen[:, s], s]
            x = np.degrees(np.angle(np.exp(1j * (x - np.angle(np.exp(1j * x).mean())))))
            y = (a[:, s] / np.maximum(w[:, s], 1e-30))[seen[:, s]]
            out.append({"station": data.antennas[s], "start": float(start), "stop": float(data.time[rows].max()),
                        "bins": len(x), "phase_rms": float(np.sqrt((x ** 2).mean())), "phase_range": float(np.ptp(x)),
                        "phase_error": float(np.degrees(np.median(1.0 / np.sqrt(w[seen[:, s], s])))),
                        "amp_rms": float(y.std())})
    return out


def position_shift(data: ClosureData, theta: np.ndarray) -> tuple[float, float]:
    """The shift (east, north) [mas] that puts the model where the calibrated visibilities have the source: the peak
    of their cross-correlation, which the closures do not know."""
    res = data.resolution
    good = data.weight > 0
    z = (data.weight * data.vis * np.conj(_model(theta, data)))[good]
    u, v = 2 * np.pi * MAS * data.u[good], 2 * np.pi * MAS * data.v[good]
    x = y = 0.0
    for half, cell in ((20.0 * res, 0.4 * res), (0.8 * res, 0.05 * res), (0.1 * res, 0.005 * res)):
        axis = np.arange(-round(half / cell), round(half / cell) + 1) * cell
        image = (np.exp(-1j * np.outer(y + axis, v)) * z @ np.exp(-1j * np.outer(x + axis, u)).T).real
        row, col = np.unravel_index(int(np.argmax(image)), image.shape)
        x, y = x + axis[col], y + axis[row]
    return float(x), float(y)
