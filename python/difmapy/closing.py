"""Flags of what no station gain explains: the closure pass of the smart outlier flagger (:mod:`difmapy.outliers`).

The antenna test of :func:`difmapy.outliers.find_outliers` compares every baseline with itself in time. A baseline shows
the wander of its two stations' phases and amplitudes there, which hides an error of its own: interference between
two stations, a correlator fault, a bad frequency range. That error is what the closure invariants see (closure
phases and amplitudes, as complex numbers): they do not change with any station gain.

Forming them multiplies the noise of several visibilities. The same information, with Gaussian noise, is what is left
of each visibility once the gains of the stations are solved in its cell (one time bin, channel block and hand):

1. every scan's reference is one bin of it (``C = V`` there), so it holds that bin's station gains and closes;
2. the gains ``g`` of every bin are solved against it, ``V = g_a conj(g_b) C`` (robust weights; first phases from the
   leading eigenvector, right whatever the rates), and ``C`` becomes the mean of ``V / (g_a conj(g_b))`` over the scan;
3. ``V / (g_a conj(g_b))`` of each bin is compared with that of the *other* bins of its scan, in units of its own
   scatter (followed in time) or of ``closing_floor`` of the amplitude, whichever is larger.

A cell beyond ``baseline_sigma`` is flagged on its baseline. When most baselines of a station are beyond ``sigma`` in a
cell the station is: interference of random phase on all its baselines does not close either. A station's own gain
errors (a drop, a jump, slewing) close and are not seen here: this pass comes after the antenna test, not instead.
"""

from __future__ import annotations

import numpy as np

from difmapy.outliers import (RAYLEIGH_MEDIAN, _antenna_tables, _gather, _gather_median, _limit, _segments)

#: Passes of the test at most: cells it flags leave the references of the next one.
PASSES = 4
#: Rounds of gains and reference, and gain iterations in each.
ROUNDS, ITERATIONS = 4, 8
#: Signal-to-noise a station's gain needs in a cell (at 5, clean data of signal-to-noise 1 per cell lost 2%; at 15
#: nothing), partners a station needs, and bins a scan needs.
MIN_GAIN_SNR, MIN_PARTNERS, MIN_BINS = 15.0, 3, 4
#: Fraction of a station's baselines beyond ``sigma`` that blames the station.
MAJORITY = 0.5
#: Other bins from which on a bin is compared with a straight line through them, not with their mean.
LINE_FROM = 8


class _Stations:
    """Sums over the baselines of every station by matrix products."""

    def __init__(self, ant1, ant2, nant):
        self.a, self.b, self.nant = ant1, ant2, nant
        column = np.arange(len(ant1))
        self.first, self.second = np.zeros((2, nant, len(ant1)), np.float32)
        self.first[ant1, column] = self.second[ant2, column] = 1.0

    def total(self, x):
        return (self.first + self.second) @ x

    def start(self, vis, reference, weight):
        """Phases of the leading eigenvector of ``V conj(C)`` in every cell."""
        x = weight * vis * np.conj(reference)
        matrix = np.zeros((vis.shape[1], self.nant, self.nant), np.complex64)
        matrix[:, self.a, self.b] = x.T
        matrix += np.conj(matrix.transpose(0, 2, 1))
        return np.exp(1j * np.angle(np.linalg.eigh(matrix)[1][:, :, -1])).T.astype(np.complex64)

    def solve(self, vis, reference, weight, gains):
        """Gains of every cell, ``V = g_a conj(g_b) C``; Cauchy weights once they have settled. Also their precision."""
        cross, power = vis * np.conj(reference), np.abs(reference) ** 2
        for step in range(ITERATIONS):
            w = weight
            if step >= 2:
                left = vis - gains[self.a] * np.conj(gains[self.b]) * reference
                w = weight / (1.0 + weight * np.abs(left) ** 2 / 9.0)
            x, size = w * cross, np.abs(gains) ** 2
            top = self.first @ (x * gains[self.b]) + self.second @ (np.conj(x) * gains[self.a])
            precision = self.first @ (w * power * size[self.b]) + self.second @ (w * power * size[self.a])
            gains = 0.5 * (gains + np.where(precision > 0, top / np.where(precision > 0, precision, 1.0), 1.0))
        return gains.astype(np.complex64), precision


def _of_the_others(value, weight, seg):
    """Every bin predicted from the other bins of its scan within ``level_bins``, and the variance of that."""
    index = seg.neighbours
    here = np.arange(index.shape[0])
    s0, s1, s2 = np.zeros((3,) + weight.shape, np.float32)
    count = np.zeros(weight.shape, np.int16)
    y0, y1 = np.zeros((2,) + value.shape, np.complex64)
    for j in range(index.shape[1]):
        at = np.maximum(index[:, j], 0)
        w = np.where(index[:, j] >= 0, weight[:, at], 0.0).astype(np.float32)
        step = (at - here).astype(np.float32)
        s0 += w
        s1 += w * step
        s2 += w * step * step
        y0 += w * value[:, at]
        y1 += w * step * value[:, at]
        count += w > 0
    det = s0 * s2 - s1 * s1
    line = (count >= LINE_FROM) & (det > 1e-3 * s0 * s2)
    det, s0 = np.where(line, det, 1.0), np.where(s0 > 0, s0, 1.0)
    predicted = np.where(line, (s2 * y0 - s1 * y1) / det, y0 / s0)
    variance = np.where(line, s2 / det, 1.0 / s0)
    return predicted, np.where(count >= 2, variance, np.nan)


def closure_scores(vis, count, flagged, seg, stations, limit: float, floor: float) -> np.ndarray:
    """How far every cell is from the closures of the other bins of its scan, in sigmas (radius; NaN: not tested)."""
    shape, nt, nbl = vis.shape, vis.shape[-1], vis.shape[0]
    v = vis.reshape(-1, nt)
    c = np.where(~flagged.reshape(-1, nt) & np.isfinite(v), count.reshape(-1, nt), 0).astype(np.float32)
    v = np.where(c > 0, v, 0).astype(np.complex64)
    cells = lambda x: x.reshape(nbl, -1)
    # The bin of each scan with data on most baselines, near its middle, is the first reference.
    data = (c.reshape(nbl, -1, nt) > 0).sum(axis=0)
    middle = (seg.starts + (seg.lengths - 1) / 2.0)[seg.index]
    rank = data - 0.01 * np.abs(np.arange(nt) - middle)
    best = np.stack([start + rank[:, start:start + n].argmax(axis=1) for start, n in zip(seg.starts, seg.lengths)],
                    axis=1)
    reference = np.take_along_axis(v, np.tile(best, (nbl, 1)), axis=1)[:, seg.index]
    amplitude = np.where(c > 0, np.abs(v), np.nan).astype(np.float32)
    samples = max(float(np.median(c[c > 0])), 1.0) if (c > 0).any() else 1.0
    noise = 0.3 * np.sqrt(samples) * _gather_median(amplitude, seg.gather)[0][:, seg.index]
    used, gains, score = c, None, np.full(v.shape, np.nan, np.float32)
    for turn in range(ROUNDS):
        size = np.abs(reference)
        fit = (c > 0) & (size > 0) & np.isfinite(noise)
        variance = np.where(fit, noise ** 2 / np.maximum(c, 1e-6) + (floor * size) ** 2, 1.0)
        weight = np.where(fit & (variance > 0), 1.0 / np.maximum(variance, 1e-30), 0.0).astype(np.float32)
        if gains is None:
            gains = stations.start(cells(v), cells(reference), cells(weight))
        gains, precision = stations.solve(cells(v), cells(reference), cells(weight), gains)
        known = (stations.total(cells(fit).astype(np.float32)) >= MIN_PARTNERS) \
            & (precision * np.abs(gains) ** 2 >= (MIN_GAIN_SNR if turn else 3.0) ** 2)      # the first noise is a guess
        product = (gains[stations.a] * np.conj(gains[stations.b])).reshape(v.shape)
        good = (c > 0) & (known[stations.a] & known[stations.b]).reshape(v.shape)
        level = np.where(good, product, 1.0)
        corrected = np.where(good, v / level, 0).astype(np.complex64)
        own = np.where(good, c * np.abs(level) ** 2, 0).astype(np.float32)
        weighted = np.where(used > 0, own, 0).astype(np.float32)
        expected, spread = _of_the_others(corrected, weighted, seg)
        with np.errstate(invalid="ignore", divide="ignore"):
            unit = np.sqrt(1.0 / np.where(good, own, np.nan) + spread).astype(np.float32)
            departure = np.where(good, np.abs(corrected - expected), np.nan).astype(np.float32)
            scan_noise = _gather_median(departure / unit, seg.gather)[0]
            noise = (_gather_median(scan_noise, seg.window)[0] / RAYLEIGH_MEDIAN)[:, seg.index]
            score = departure / np.hypot(noise * unit, floor * np.abs(expected))
            used = np.where(np.nan_to_num(score) > limit, 0, c)
            keep = np.where(used > 0, own, 0)
            total = np.add.reduceat(keep, seg.starts, axis=1)
            mean = np.add.reduceat(keep * corrected, seg.starts, axis=1) / np.where(total > 0, total, np.nan)
        reference = np.nan_to_num(mean)[:, seg.index].astype(np.complex64)
    bins = np.add.reduceat(good.astype(np.int32), seg.starts, axis=1)[:, seg.index]
    return np.where(bins >= MIN_BINS, score, np.nan).astype(np.float32).reshape(shape)


def closure_flags(grid, settings, antenna_flags, baseline_flags) -> tuple[np.ndarray, np.ndarray]:
    """The flags the closures add to ``antenna_flags`` and ``baseline_flags`` (:class:`difmapy.outliers.OutlierResult`)."""
    antennas, alone = np.zeros_like(antenna_flags), np.zeros_like(baseline_flags)
    if grid.nant < 4 or not grid.vis.size:
        return antennas, alone
    seg = _segments(grid.times, grid.segment, float(settings.trend_minutes) * 60.0, int(settings.level_bins))
    stations = _Stations(grid.ant1, grid.ant2, grid.nant)
    limit, single = _limit(settings.sigma, True), _limit(settings.baseline_sigma, True)
    a, b = grid.ant1, grid.ant2
    for spw in range(grid.vis.shape[1]):
        before = baseline_flags[:, spw] | antenna_flags[a, spw] | antenna_flags[b, spw]
        for _ in range(PASSES):
            flagged = before | alone[:, spw] | antennas[a, spw] | antennas[b, spw]
            score = closure_scores(grid.vis[:, spw], grid.count[:, spw], flagged, seg, stations, limit, float(settings.closing_floor))
            tested = np.isfinite(score)
            flat = lambda x: x.reshape(len(a), -1).astype(np.float32)
            out, have = (stations.total(flat(x)).reshape((grid.nant,) + score.shape[1:])
                         for x in (np.nan_to_num(score) > limit, tested))
            # The station with the most of them only: its partners show one such baseline each.
            blamed = (have >= 4) & (out > MAJORITY * have) & (out == out.max(axis=0))
            single_out = (np.nan_to_num(score) > single) & ~blamed[a] & ~blamed[b]
            if not blamed.any() and not single_out.any():
                break
            antennas[:, spw] |= blamed
            alone[:, spw] |= single_out
    return antennas, alone
