"""Unit-bearing arguments: "30s", "1min", "scan", "2scan".

Plain numbers must keep the unit each argument has always had, so that
existing scripts are unaffected; strings are how a different unit (or a
scan-based interval) is asked for.
"""

import numpy as np
import pytest

import difmapy
from difmapy.units import (flux_unit, format_dec, format_flux, format_interval, format_ra,
                           format_value, parse_interval, parse_time)


@pytest.mark.parametrize(
    "spec,seconds",
    [
        (30, 30.0), (30.0, 30.0), ("30", 30.0),
        ("30s", 30.0), ("30 s", 30.0), ("30sec", 30.0), ("30 seconds", 30.0),
        ("1m", 60.0), ("1min", 60.0), ("1 minute", 60.0), ("2.5 mins", 150.0),
        ("1h", 3600.0), ("1.5 hours", 5400.0), ("1hr", 3600.0),
        ("0.5d", 43200.0),
        ("-30s", -30.0), ("1e2s", 100.0),
    ],
)
def test_parse_time(spec, seconds):
    assert parse_time(spec) == pytest.approx(seconds)


def test_parse_time_default_unit():
    """A bare number means the argument's own unit."""
    assert parse_time(30, "min") == 1800.0
    assert parse_time("30", "min") == 1800.0
    assert parse_time("30s", "min") == 30.0  # a unit always wins
    assert parse_time(None) is None


@pytest.mark.parametrize(
    "spec,expected",
    [
        (0, (0.0, 0)), (30, (1800.0, 0)), ("30s", (30.0, 0)),
        ("scan", (0.0, 1)), ("SCAN", (0.0, 1)), (" scan ", (0.0, 1)),
        ("2scan", (0.0, 2)), ("3 scans", (0.0, 3)),
    ],
)
def test_parse_interval(spec, expected):
    assert parse_interval(spec, "min") == expected


@pytest.mark.parametrize(
    "spec", ["30 furlongs", "abc", "", "scan5", "1.5scan", "0scan", "-2scan"]
)
def test_parse_interval_rejects_nonsense(spec):
    with pytest.raises(ValueError):
        parse_interval(spec, "min")


def test_format_interval():
    assert format_interval(0.0, 0) == "per integration"
    assert format_interval(30.0, 0) == "every 30 s"
    assert format_interval(90.0, 0) == "every 90 s"
    assert format_interval(1800.0, 0) == "every 30 min"
    assert format_interval(5400.0, 0) == "every 90 min"
    assert format_interval(7200.0, 0) == "every 2 h"
    assert format_interval(0.0, 1) == "per scan"
    assert format_interval(0.0, 3) == "every 3 scans"


def test_format_value_rounds_to_the_error():
    # Two significant figures of the error, the value to match.
    assert format_value(12.3456, 0.0421, "mas") == "12.346 ± 0.042 mas"
    assert format_value(-41.27, 3.6, "deg") == "-41.3 ± 3.6 deg"
    assert format_value(12345.6, 230) == "12346 ± 230"
    assert format_value(0.7, 0.0996) == "0.700 ± 0.100"
    assert format_value(-1e-5, 0.02, "mas") == "0.000 ± 0.020 mas"   # no -0.000
    # No uncertainty: None, or the NaN of a parameter that was not fitted.
    assert format_value(12.3456, unit="mas") == "12.35 mas"
    assert format_value(2.0, float("nan"), "mas") == "2 mas"
    # An error far below the value (noiseless data) or none at all.
    assert format_value(1.5, 3e-9, "Jy") == "1.5 ± 3e-09 Jy"
    assert format_value(1.5, 0.0, "Jy") == "1.5 ± 0 Jy"


@pytest.mark.parametrize("jy, unit", [
    (250.0, "Jy"), (99.0, "Jy"), (1.5, "Jy"), (0.1, "Jy"),
    (0.09, "mJy"), (0.0123, "mJy"), (1.5e-4, "mJy"),
    (9e-5, "µJy"), (3.2e-5, "µJy"), (3e-9, "µJy"),
    (-0.004, "mJy"), (0.0, "Jy"), (float("nan"), "Jy"),
])
def test_flux_unit_keeps_the_number_between_a_tenth_and_a_hundred(jy, unit):
    name, size = flux_unit(jy)
    assert name == unit
    if 1e-7 <= abs(jy) < 100:
        assert 0.1 <= abs(jy) / size < 100


def test_format_flux():
    assert format_flux(1.5021, 0.0034) == "1.5021 ± 0.0034 Jy"
    assert format_flux(0.0123, 0.0004) == "12.30 ± 0.40 mJy"
    assert format_flux(3.2e-5, 2.1e-6) == "32.0 ± 2.1 µJy"
    assert format_flux(3.2e-5) == "32 µJy"
    assert format_flux(-0.004, 0.001) == "-4.0 ± 1.0 mJy"
    # Consistent with zero: read on the scale of the error.
    assert format_flux(2e-6, 3e-3) == "0.0 ± 3.0 mJy"


# ----------------------------------------------------------------------
# scans
# ----------------------------------------------------------------------


def test_scans_are_found_by_their_gaps(scanned_uvfits_file):
    path, nscan = scanned_uvfits_file
    o = difmapy.load(path)
    o.select("I")

    # 60 s integrations, so the default gap is 5 x 60 s, well under the
    # 10-minute gaps between scans.
    assert o.default_scangap == pytest.approx(300.0, rel=1e-3)
    scans = o.scans()
    assert len(scans) == nscan
    assert sum(s["nint"] for s in scans) == o._core.ntimes
    assert [s["first"] for s in scans] == [0, 15, 30, 45]
    for s in scans:
        assert s["tmax"] > s["tmin"]

    # A gap longer than the inter-scan gaps merges everything; a shorter
    # one still finds the same scans, since nothing inside one is that
    # far apart.
    assert len(o.scans(gap="30min")) == 1
    assert len(o.scans(gap="100s")) == nscan
    assert len(o.scans(gap=100)) == nscan


def test_selfcal_scan_interval_gives_one_solution_per_scan(scanned_uvfits_file):
    from conftest import FLUX, X0_MAS, Y0_MAS

    path, nscan = scanned_uvfits_file
    o = difmapy.load(path)
    o.select("I")
    o.addcmp(FLUX, X0_MAS, Y0_MAS)

    # nbins counts solution bins per (subarray, IF).
    per_if = o.nif
    assert o.selfcal(phase=True, solint="scan", quiet=False, verbose=False)["nbins"] == nscan * per_if
    o.uncalib()
    assert o.selfcal(phase=True, solint="2scan", quiet=False, verbose=False)["nbins"] == 2 * per_if
    o.uncalib()
    assert o.selfcal(phase=True, solint="4scan", quiet=False, verbose=False)["nbins"] == per_if

    # A duration cannot make that guarantee: fixed bins are aligned to
    # the clock, not to the scans, so they do not come out one per scan.
    o.uncalib()
    assert o.selfcal(phase=True, solint="5min", quiet=False, verbose=False)["nbins"] != nscan * per_if

    # More scans per solution than there are is one solution.
    o.uncalib()
    assert o.selfcal(phase=True, solint="99scan", quiet=False, verbose=False)["nbins"] == per_if


def test_selfcal_scangap_overrides_the_scan_detection(scanned_uvfits_file):
    from conftest import FLUX, X0_MAS, Y0_MAS

    path, nscan = scanned_uvfits_file
    o = difmapy.load(path)
    o.select("I")
    o.addcmp(FLUX, X0_MAS, Y0_MAS)
    # With a gap longer than the ones in the data there is one scan, so
    # "scan" solves the whole observation at once.
    res = o.selfcal(phase=True, solint="scan", scangap="30min", quiet=False, verbose=False)
    assert res["nbins"] == o.nif
    o.uncalib()
    res = o.selfcal(phase=True, solint="scan", scangap=100, quiet=False, verbose=False)
    assert res["nbins"] == nscan * o.nif


def test_selfcal_reports_the_interval_it_used(scanned_uvfits_file, capsys):
    from conftest import FLUX, X0_MAS, Y0_MAS

    path, _ = scanned_uvfits_file
    o = difmapy.load(path)
    o.select("I")
    o.addcmp(FLUX, X0_MAS, Y0_MAS)
    o.selfcal(phase=True, solint="scan")
    assert "phase per scan" in capsys.readouterr().out
    o.uncalib()
    o.selfcal(amp=True, phase=True, solint="90s")
    assert "amplitude and phase every 90 s" in capsys.readouterr().out


def test_selfcal_solint_number_is_still_minutes(scanned_uvfits_file):
    """difmap's unit for a bare solint, unchanged."""
    from conftest import FLUX, X0_MAS, Y0_MAS

    path, _ = scanned_uvfits_file
    o = difmapy.load(path)
    o.select("I")
    o.addcmp(FLUX, X0_MAS, Y0_MAS)
    a = o.selfcal(phase=True, solint=5, quiet=False, verbose=False)["nbins"]
    o.uncalib()
    b = o.selfcal(phase=True, solint="5min", quiet=False, verbose=False)["nbins"]
    assert a == b


def test_selfcal_rejects_a_bad_interval(uvfits_file):
    o = difmapy.load(uvfits_file)
    o.select("I")
    with pytest.raises(ValueError, match="cannot read"):
        o.selfcal(phase=True, solint="10 fortnights")


# ----------------------------------------------------------------------
# the other unit-bearing arguments
# ----------------------------------------------------------------------


def test_time_ranges_take_units(uvfits_file):
    o = difmapy.load(uvfits_file)
    o.select("I")
    t = np.asarray(o._core.times())
    half = float(np.median(t))

    # The same half of the observation, spelled four ways.
    counts = []
    for tmax in (half, f"{half}s", f"{half / 60.0}min", f"{half / 3600.0}h"):
        counts.append(o.flag(tmin=0, tmax=tmax, quiet=False))
        o.unflag()
    assert len(set(counts)) == 1 and counts[0] > 0

    s_num = o.spectrum(tmax=half)
    s_str = o.spectrum(tmax=f"{half / 60.0}min")
    assert np.allclose(s_num["wt"], s_str["wt"])


def test_uvaver_takes_units(uvfits_file):
    o = difmapy.load(uvfits_file)
    o.select("I")
    by_number = o.uvaver(180.0)
    by_string = o.uvaver("3min")
    assert by_number._core.ntimes == by_string._core.ntimes
    assert by_number._core.nrow == by_string._core.nrow


def test_fplot_time_range_takes_units(uvfits_file):
    import os

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QT_QPA_PLATFORMTHEME"] = ""
    pytest.importorskip("pyqtgraph")
    from difmapy.plots.diagnostics import FPlot

    o = difmapy.load(uvfits_file)
    o.select("I")
    p = FPlot(o, nplot=1, tmin="0s", tmax="30min")
    assert (p.tmin, p.tmax) == (0.0, 1800.0)
    p.close()


def test_format_ra_and_dec():
    """Sexagesimal, to two significant figures of the uncertainty (an arc in mas; for RA, at the declination given), and carrying a rounded 60 s into the minutes."""
    ra, dec = np.radians(30.0), np.radians(40.0)
    assert format_ra(ra) == "02:00:00.000000"
    assert format_dec(dec) == "+40:00:00.00000"
    # 0.05 mas at Dec 40: 4.4e-6 s of time -> 7 places; 0.05 mas = 5e-5 arcsec -> 6 places.
    assert format_ra(ra, 0.05, dec) == "02:00:00.0000000"
    assert format_dec(dec, 0.05) == "+40:00:00.000000"
    assert format_ra(ra, float("nan"), dec) == "02:00:00.000000"
    assert format_ra(np.radians(15 * (1 + 59 / 60 + 59.99999999 / 3600))) == "02:00:00.000000"
    assert format_ra(np.radians(359.99999999999)) == "00:00:00.000000"
    assert format_dec(np.radians(-(10 + 59 / 60 + 59.999999999 / 3600))) == "-11:00:00.00000"
    assert format_dec(np.radians(-0.5 / 3600), 10.0) == "-00:00:00.500"
    # A diverged fit's component has no sky position: reported, not a crash (V589A, J1346-6024).
    assert (format_ra(float("nan"), 0.1, dec), format_dec(float("nan"), 0.1)) == ("nan", "nan")

