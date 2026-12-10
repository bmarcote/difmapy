"""`Observation.set_gains`: an edited gain table becomes the one the data are calibrated with."""

import numpy as np
import pytest

import difmapy
from difmapy.io.solutions import from_gain_table


def _selfcalibrated(path):
    from conftest import FLUX, X0_MAS, Y0_MAS
    o = difmapy.load(path)
    o.select("I")
    o.addcmp(FLUX, X0_MAS, Y0_MAS)
    o.selfcal(amp=True, phase=True, quiet=False, verbose=False)
    return o


def test_an_edited_table_calibrates_the_data_and_exports_as_such(corrupted_uvfits_file):
    o = _selfcalibrated(corrupted_uvfits_file[0])
    mark = o.gain_snapshot()
    before = o.moddif()["chisq"]
    o.set_gains(mark["amp"] * 2.0)
    sol = from_gain_table(o, since=mark)
    assert np.allclose(sol.amp[sol.used], 2.0, rtol=1e-5)
    assert not np.isclose(o.moddif()["chisq"], before, rtol=1e-3)
    o.set_gains(mark["amp"], mark["phs"])
    assert np.isclose(o.moddif()["chisq"], before, rtol=1e-5)


def test_the_shape_is_checked(corrupted_uvfits_file):
    o = _selfcalibrated(corrupted_uvfits_file[0])
    mark = o.gain_snapshot()
    with pytest.raises(ValueError, match="shape"):
        o.set_gains(mark["amp"][:, :, :-1])


def test_an_export_since_a_snapshot_marks_only_what_was_solved_after_it(corrupted_uvfits_file):
    """A gscale applied to every integration, then a self-calibration that has no data for one station for a while:
    exported since the snapshot, only the entries the self-calibration solved count as used, so `flag_uncalibrated`
    flags the rest instead of writing a unity gain there (V589D HB, not up for the first 6.5 h)."""
    from conftest import FLUX, X0_MAS, Y0_MAS
    o = difmapy.load(corrupted_uvfits_file[0])
    o.select("I")
    o.addcmp(FLUX, X0_MAS, Y0_MAS)
    nif, nant = o.nif, len(o.antennas)
    o._core.apply_gain_factors(np.full((nif, nant), 1.1, np.float32))
    mark = o.gain_snapshot()
    assert mark["used"].all()
    times = np.asarray(o._core.times())
    half = float(times[len(times) // 2])
    station = list(o.antennas)[1]
    o.flag(station=station, tmax=half)
    o.selfcal(amp=True, phase=False, float_scale=True, quiet=False, verbose=False)
    sol = from_gain_table(o, since=mark)
    a = list(o.antennas).index(station)
    late = times > half + 1.0
    assert not sol.used[times < half - 1.0][:, :, a].any()
    assert sol.used[late][:, :, a].all()
    others = [k for k in range(nant) if k != a]
    assert sol.used[:, :, others].all()
    assert np.array_equal(sol.flags(flag_uncalibrated=True), ~sol.used | sol.bad)
    # A snapshot from an older difmapy, without the counts: every entry ever solved counts.
    legacy = {k: v for k, v in mark.items() if k != "nsol"}
    assert from_gain_table(o, since=legacy).used.all()


def test_an_edit_of_a_solved_entry_counts_as_solved_since(corrupted_uvfits_file):
    o = _selfcalibrated(corrupted_uvfits_file[0])
    mark = o.gain_snapshot()
    assert not from_gain_table(o, since=mark).used.any()
    o.set_gains(mark["amp"] * 2.0)
    sol = from_gain_table(o, since=mark)
    assert np.array_equal(sol.used, mark["used"])


def test_gscale_after_set_gains_reports_its_own_corrections(corrupted_uvfits_file):
    """`set_gains` writes amplitudes without marking them solved; a gscale after it still starts from them, so it
    reports (and the Bayesian one applies) only what is left to correct, not the table's total again."""
    from conftest import FLUX, X0_MAS, Y0_MAS
    path, _ = corrupted_uvfits_file

    def fresh():
        o = difmapy.load(path)
        o.select("I")
        o.addcmp(FLUX, X0_MAS, Y0_MAS)
        return o

    plain = fresh().gscale(quiet=False, verbose=False)["gains"]
    o = fresh()
    amp = o.gain_snapshot()["amp"]
    amp[:, :, 1] *= 2.0
    o.set_gains(amp)
    after = o.gscale(quiet=False, verbose=False)["gains"]
    name = list(o.antennas)[1]
    assert after[name] == pytest.approx(plain[name] / 2.0, rel=0.01)
    # The Bayesian one leaves the stations where it would have put them without the edit, against each other (the
    # edit changes which station is the median, so the scale of the whole array may move).
    unedited = fresh().gscale(bayes=True, models=("point1",), quiet=False, verbose=False, plot=False, apply=False)
    o = fresh()
    o.set_gains(amp)
    r = o.gscale(bayes=True, models=("point1",), quiet=False, verbose=False, plot=False)
    np.testing.assert_allclose(r.mean[:, 1] - r.mean[:, 0], unedited.mean[:, 1] - unedited.mean[:, 0] - np.log(2.0),
                               atol=0.01)
    gains, first = o.station_gains(), list(o.antennas)[0]
    assert gains[name] / gains[first] == pytest.approx(
        np.median(unedited.factors[:, 1] / unedited.factors[:, 0]), rel=0.02)
