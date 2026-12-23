"""Frequency averaging (`chanaver`, `load(freqavg=...)`), the time
averaging options of `load`, and `Observation.copy`."""

import numpy as np
import pytest

import difmapy
from conftest import CH_WIDTH, IF_OFFSET, NCHAN, NIF, REF_FREQ


def _stream(o):
    vis, wt = o._core.stream_vis()
    return np.asarray(vis), np.asarray(wt)


def test_freqavg_on_load_halves_the_channels(uvfits_file):
    o = difmapy.load(uvfits_file, freqavg=2)
    assert o.nchan == [NCHAN // 2] * NIF
    for cif, (freq, df, nchan) in enumerate(o._core.ifs):
        f0 = REF_FREQ + IF_OFFSET * cif
        # The first output channel is centred between the two it averages.
        assert freq == pytest.approx(f0 + 0.5 * CH_WIDTH)
        assert df == pytest.approx(2 * CH_WIDTH)


def test_averaged_channels_give_the_same_stream(uvfits_file):
    """The stream averages the selected channels of each IF anyway, so
    averaging them first in equal-weight groups changes nothing."""
    full = _stream(difmapy.load(uvfits_file))
    for n in (2, "all", True):
        vis, wt = _stream(difmapy.load(uvfits_file, freqavg=n))
        np.testing.assert_allclose(vis, full[0], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(wt, full[1], rtol=1e-5)


def test_freqavg_only_averages_the_requested_channels(uvfits_file):
    """`channels` with `freqavg` drops the others from the averages - the
    way band edges are left out - and the result is what selecting those
    channels would give."""
    chans = [(1, 3), (NCHAN + 1, NCHAN + 3)]
    ref = _stream(difmapy.load(uvfits_file, channels=chans))
    avg = difmapy.load(uvfits_file, channels=chans, freqavg="all")
    assert avg.nchan == [1] * NIF
    vis, wt = _stream(avg)
    np.testing.assert_allclose(vis, ref[0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(wt, ref[1], rtol=1e-5)


def test_freqavg_must_divide_the_channels(uvfits_file):
    with pytest.raises(ValueError, match="equally"):
        difmapy.load(uvfits_file, freqavg=3)


def test_flag_state_survives_channel_averaging(uvfits_file):
    o = difmapy.load(uvfits_file, stokes=None)
    flags = np.array(o.flags, copy=True)
    flags[0, 0, :] = True            # one of the two channels of bin 0
    flags[1, 0:2, :] = True          # both channels of bin 0
    o._core.set_flags(np.ascontiguousarray(flags))
    a = o.chanaver(2)
    af = np.asarray(a.flags)
    assert not af[0, 0].any(), "one good input keeps the sample good"
    assert af[1, 0].all(), "no good input flags it"
    # ...but it is flagged, not deleted, so unflag brings it back.
    a.unflag()
    assert not np.asarray(a.flags)[1, 0].any()


def test_timeavg_and_its_old_name(uvfits_file):
    a = difmapy.load(uvfits_file, timeavg="2min")
    b = difmapy.load(uvfits_file, average=120)
    assert a._core.nrow == b._core.nrow < difmapy.load(uvfits_file)._core.nrow
    with pytest.raises(ValueError, match="timeavg"):
        difmapy.load(uvfits_file, timeavg=60, average=120)


def test_time_and_frequency_averaging_together(uvfits_file):
    o = difmapy.load(uvfits_file, timeavg="2min", freqavg="all")
    assert o.nchan == [1] * NIF
    assert o._core.nrow < difmapy.load(uvfits_file)._core.nrow
    assert o._core.selection()["stokes"] == "I"
    # Calibration provenance survives, so tables can still be written.
    assert o._core._cal_origin["format"] == "uvfits"


def test_copy_is_independent(uvfits_file):
    o = difmapy.load(uvfits_file)
    o.mapsize(256, 0.25)
    o.addcmp(1.0, 0.0, 0.0)
    c = o.copy()
    c.flag(station=c.antennas[0])
    c.clrmod()
    c.mapsize(128, 1.0)
    c._core.apply_gain_factors(np.full((o.nif, len(o.antennas)), 2.0, np.float32))
    assert o.flagged_fraction == 0.0 < c.flagged_fraction
    assert len(o.model) == 1 and not c.model
    assert o._nx == 256
    amp, _, _ = o._core.gains()
    assert np.allclose(amp, 1.0)
    assert c._core._cal_origin == o._core._cal_origin


def test_apply_gain_factors_scales_the_data(uvfits_file):
    o = difmapy.load(uvfits_file)
    nant = len(o.antennas)
    before, _ = _stream(o)
    fac = np.ones((o.nif, nant), np.float32)
    fac[:, 1] = 1.5
    o._core.apply_gain_factors(fac)
    after, _ = _stream(o)
    _, a1, a2, *_ = o._core.rows()
    has1 = (np.asarray(a1) == 1) | (np.asarray(a2) == 1)
    np.testing.assert_allclose(np.abs(after[has1]), 1.5 * np.abs(before[has1]),
                               rtol=1e-5)
    np.testing.assert_allclose(after[~has1], before[~has1], rtol=1e-6)
    with pytest.raises(ValueError):
        o._core.apply_gain_factors(np.zeros((o.nif, nant), np.float32))


@pytest.mark.parametrize("fn", [
    difmapy.load, difmapy.observe, difmapy.Observation.from_uvfits,
    difmapy.Observation.from_ms, difmapy.uvaver, difmapy.chanaver,
    difmapy.Observation.uvaver, difmapy.Observation.chanaver,
], ids=lambda f: f.__qualname__)
def test_every_loader_parameter_is_documented(fn):
    """help() on a loader must list everything that can be passed."""
    import inspect

    doc = fn.__doc__
    assert "{" not in doc, "an unfilled placeholder"
    for name in inspect.signature(fn).parameters:
        if name in ("self", "cls"):
            continue
        assert f"{name} :" in doc, f"{fn.__qualname__}: {name} undocumented"


def test_ms_only_options_are_refused_for_uvfits(uvfits_file):
    with pytest.raises(ValueError, match="Measurement Sets only"):
        difmapy.load(uvfits_file, field=0)
    with pytest.raises(ValueError, match="Measurement Sets only"):
        difmapy.load(uvfits_file, data_column="CORRECTED_DATA")
    o = difmapy.load(uvfits_file, wtscale=2.0, stokes=None)
    ref = difmapy.load(uvfits_file, stokes=None)
    np.testing.assert_allclose(np.asarray(o._core.calibrated_cube()[1]),
                               2 * np.asarray(ref._core.calibrated_cube()[1]))


def test_loaders_document_their_shared_parameters_identically():
    """The parameter text is written out in each loader's docstring (so
    that tools reading the source, like the API reference, see it); the
    copies must not drift apart."""
    import inspect

    def entries(fn):
        doc = inspect.cleandoc(fn.__doc__)
        body = doc[doc.index("Parameters"):doc.index("Returns")]
        out, name = {}, None
        for line in body.splitlines()[2:]:
            if line and not line.startswith(" "):
                name = line.split(" :")[0]
                out[name] = [line]
            elif name:
                out[name].append(line)
        return {k: "\n".join(v).rstrip() for k, v in out.items()}

    ref = entries(difmapy.load)
    for fn in (difmapy.Observation.from_ms, difmapy.Observation.from_uvfits):
        for name, text in entries(fn).items():
            if name != "path":
                assert text == ref[name], f"{fn.__qualname__}: {name}"


@pytest.fixture()
def uneven(uvfits_file):
    """Calibrated, shifted, partly flagged data with weights of their own."""
    o = difmapy.load(uvfits_file)
    rng = np.random.default_rng(3)
    flags = rng.random(o.flags.shape) < 0.3
    flags[:40] = True                                   # and whole bins without any good data
    o._core.set_flags(flags)
    amp, phs, bad = (np.asarray(x) for x in o._core.gains())
    o._core.set_gains(rng.uniform(0.7, 1.4, amp.shape).astype(np.float32),
                      rng.uniform(-3, 3, phs.shape).astype(np.float32), rng.random(bad.shape) < 0.05)
    o.shift(1.5, -0.7)
    return o


@pytest.mark.parametrize("scatter", [False, True])
def test_time_averages_are_the_weighted_means(uneven, scatter):
    o, width = uneven, 97.0
    vis, wt = (np.asarray(x) for x in o._core.calibrated_cube(apply_shift=True))
    time, a1, a2, *uvw = (np.asarray(x) for x in o._core.rows())
    uvw, inttime = np.stack(uvw, axis=1), np.asarray(o._core.inttimes())
    avg = o.uvaver(width, doscatter=scatter)
    out, owt = (np.asarray(x) for x in avg._core.calibrated_cube())
    otime, o1, o2, *ouvw = (np.asarray(x) for x in avg._core.rows())
    ouvw, oint = np.stack(ouvw, axis=1), np.asarray(avg._core.inttimes())
    bins = np.floor(time / width).astype(int)
    expected = sorted({(b, i, j) for b, i, j in zip(bins, a1, a2)})
    assert len(expected) == avg._core.nrow < o._core.nrow
    dead = 0
    for k, (b, i, j) in enumerate(expected):
        rows = (bins == b) & (a1 == i) & (a2 == j)
        assert (o1[k], o2[k]) == (i, j) and oint[k] == pytest.approx(inttime[rows].sum())
        w = np.where(wt[rows] > 0, wt[rows], 0).astype(float)
        mean = (w * vis[rows]).sum(axis=0) / np.where(w.sum(axis=0) > 0, w.sum(axis=0), 1)
        np.testing.assert_allclose(out[k], mean, atol=2e-5)
        total, n = w.sum(axis=0), (w > 0).sum(axis=0)
        if scatter:
            square = np.where(w > 0, np.abs(vis[rows] - mean) ** 2, 0).sum(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                total = np.where(n > 1, n * (n - 1) / square, total)
        np.testing.assert_allclose(owt[k], total, rtol=1e-3)
        row = w.sum(axis=(1, 2)) if w.any() else np.ones(rows.sum())
        np.testing.assert_allclose(ouvw[k], (row[:, None] * uvw[rows]).sum(axis=0) / row.sum(), rtol=1e-9)
        dead += not w.any()
    assert dead                                         # those are deleted, not averaged
    # One time for all the baselines of a bin: they are one integration.
    assert avg._core.ntimes == len(set(bins))
    with pytest.raises(ValueError, match="positive"):
        o.uvaver(0)


def test_channel_averages_are_the_weighted_means(uneven):
    o = uneven
    vis, wt = (np.asarray(x) for x in o._core.calibrated_cube(apply_shift=True))
    used = np.zeros(NCHAN * NIF, dtype=bool)
    used[1:NCHAN * NIF - 1] = True
    avg = o.chanaver(2, channels=[(1, NCHAN * NIF - 2)])
    out, owt = (np.asarray(x) for x in avg._core.calibrated_cube())
    for c in range(NCHAN * NIF // 2):
        at = np.flatnonzero(used & (np.arange(NCHAN * NIF) // 2 == c))
        w, v = wt[:, at].astype(float), vis[:, at]
        good = (w > 0).any(axis=1, keepdims=True)
        w = np.where(good, np.maximum(w, 0), -w)        # the flagged ones where there is nothing else
        np.testing.assert_allclose(out[:, c], (w * v).sum(axis=1) / w.sum(axis=1), atol=2e-5)
        np.testing.assert_allclose(owt[:, c], np.where(good[:, 0], 1, -1) * w.sum(axis=1), rtol=1e-5)
    with pytest.raises(ValueError, match="invalid channel range"):
        o.chanaver(2, channels=[(0, NCHAN * NIF)])
    with pytest.raises(ValueError, match="negative"):
        o.chanaver(-1)
