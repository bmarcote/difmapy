"""Bayesian station amplitude calibration (`gscale(bayes=True)`)."""

import json
import math
import os
import re

import numpy as np
import pytest
from astropy.io import fits

import difmapy
from difmapy.bayescal import ModelSpec
from conftest import NIF

MODELS = ("clean", "point1", "gauss1")


def _load(path):
    o = difmapy.load(path)
    o.mapsize(256, 0.25)
    return o


def _expected(gerr):
    """The corrections the Bayesian gscale finds for these gain errors: the
    inverse amplitudes, with the median station's set to one (its
    default norm="median")."""
    c = 1.0 / np.array([a for a, _ in gerr])
    return c / np.median(c)


def test_recovers_injected_station_gains(corrupted_uvfits_file):
    path, gerr = corrupted_uvfits_file
    o = _load(path)
    r = o.gscale(bayes=True, models=MODELS, quiet=False, verbose=False, plot=False)
    # A point source: the one-parameter-per-axis model wins.
    assert r.best_model in ("point1", "gauss1")
    assert r.model_prob[r.models.index("clean")] < 1e-6
    # The plain gscale finds the truth...
    np.testing.assert_allclose(np.exp(np.median(r.naive, axis=0)),
                               _expected(gerr), rtol=1e-3)
    # ...the leave-one-out estimates agree with it on a point source...
    np.testing.assert_allclose(r.mean, r.naive, atol=2e-3)
    # ...what is applied is the average of the two posteriors: "as
    # calibrated" shrinks the estimate by its 10% prior, "off" (the wide
    # prior, outlier_sigma = 1) barely...
    tau0, tau1, v = 0.1 ** 2, 1.0 ** 2, r.sigma ** 2
    np.testing.assert_allclose(
        r.applied_log,
        (1 - r.p_correction) * r.mean * tau0 / (tau0 + v) + r.p_correction * r.mean * tau1 / (tau1 + v), rtol=1e-9)
    assert (r.sigma < 0.02).all()
    # ...only a station clearly beyond the 10% a-priori accuracy is off
    # (AN1, x1.40 against the median AN4), but every offset measured this
    # well is corrected, within the a-priori accuracy too: AN2's x0.95 and
    # AN3's x1.17 are not left in the data.
    p = np.median(r.p_correction, axis=0)
    assert p[1] > 0.95 and p[2] < 0.25 and p[4] < 0.25
    np.testing.assert_allclose(np.median(r.factors, axis=0), _expected(gerr), rtol=0.01)
    assert r.applied
    # ...and the corrections really are in the data now.
    gains = o.station_gains()
    np.testing.assert_allclose([gains[n] for n in o.antennas],
                               np.median(r.factors, axis=0), rtol=1e-5)


@pytest.fixture()
def per_if_errors(uvfits_file):
    """Gain errors that differ between the IFs - opposite ones, for
    most stations - baked into the data (by averaging, which applies
    the gain table and starts afresh). AN2's second IF is exact."""
    err = np.array([[1.30, 0.75, 1.10, 0.90, 1.05],
                    [0.80, 1.25, 1.00, 1.15, 0.95]], np.float32)
    o = _load(uvfits_file)
    o._core.apply_gain_factors(err)
    return o.uvaver(60), err


def test_corrections_are_per_if(per_if_errors):
    o, err = per_if_errors
    r = o.gscale(bayes=True, models=("point1", "gauss1"), quiet=False, verbose=False, plot=False)
    truth = 1.0 / err
    truth /= np.median(truth, axis=1, keepdims=True)   # the median station, per IF
    np.testing.assert_allclose(np.exp(r.naive), truth, rtol=2e-3)
    np.testing.assert_allclose(np.exp(r.mean), truth, rtol=0.01)
    # Each IF gets its own correction, and is applied as such.
    assert r.factors.shape == err.shape
    amp, _ = o._gain_amps(fill=1.0)          # a correction of exactly one leaves no solution
    np.testing.assert_allclose(np.median(amp, axis=0), r.factors, rtol=1e-5)
    # AN1 is 40% off in IF1 and only 20% in IF2: off in the one, not
    # clearly in the other; the median stations (exact) are left alone.
    p = r.p_correction
    assert p[0, 1] > 0.95 and p[1, 1] < 0.6 and p[0, 4] < 0.25 and p[1, 2] < 0.25

    rows = {row["station"]: row for row in r.station_table()}
    per_if = rows["AN0"]["per_if"]
    assert [d["if"] for d in per_if] == [1, 2]
    assert per_if[0]["correction"] == pytest.approx(r.factors[0, 0])
    assert per_if[1]["correction"] == pytest.approx(r.factors[1, 0])

    # The report shows every IF, not a median over them.
    text = r.summary()
    assert "IF1" in text and "IF2" in text
    line = next(ln for ln in text.splitlines() if ln.strip().startswith("AN0"))
    assert f"{r.factors[0, 0]:.3f}" in line and f"{r.factors[1, 0]:.3f}" in line
    assert any("AN1: a correction is needed in IF1" in f for f in r.findings())


@pytest.fixture()
def one_station_far_off(uvfits_file):
    """AN0 a factor 4 low in IF1 only; everything else exact."""
    err = np.ones((NIF, 5), np.float32)
    err[0, 0] = 0.25
    o = _load(uvfits_file)
    o._core.apply_gain_factors(err)
    return o.uvaver(60)


def test_one_station_far_off_does_not_drag_the_others(one_station_far_off):
    """The median station holds the flux scale: AN0 gets its x4 and the
    others nothing; difmap's mean renormalisation (norm="mean") would
    have scaled every other station of IF1 by 1/1.6, and the findings
    say so."""
    r = one_station_far_off.gscale(bayes=True, models=("point1",), quiet=False, verbose=False, plot=False, apply=False)
    np.testing.assert_allclose(np.exp(r.naive[0]), [4, 1, 1, 1, 1], rtol=0.01)
    np.testing.assert_allclose(np.exp(r.naive[1:]), 1.0, rtol=0.01)
    # It is corrected in full, in the IF it is off in only; nothing else moves.
    np.testing.assert_allclose(r.factors[0, 0], 4.0, rtol=0.02)
    np.testing.assert_allclose(np.delete(r.factors.ravel(), 0), 1.0, atol=0.01)
    assert any(re.match(r"AN0: difmap's gscale gives it x(3\.9\d|4\.0\d) in IF1, .* by x0\.6[23] .*"
                        r"applied to it: x(3\.9\d|4\.0\d) \(P = 1\.00\)$", f) for f in r.findings())

    mean = one_station_far_off.gscale(bayes=True, models=("point1",), quiet=False, verbose=False, plot=False, apply=False,
                                            norm="mean")
    np.testing.assert_allclose(np.exp(mean.naive[0]), np.array([4, 1, 1, 1, 1]) / 1.6, rtol=0.01)
    assert not any("mean renormalisation" in f for f in mean.findings())
    with pytest.raises(ValueError):
        one_station_far_off.gscale(bayes=True, models=("point1",), quiet=False, verbose=False, plot=False, norm="mode")
    with pytest.raises(ValueError):
        one_station_far_off.gscale(bayes=True, models=("point1",), quiet=False, verbose=False, plot=False, outlier_sigma=0.05)


def test_model_sigma_leaves_an_unconstrained_station_alone(one_station_far_off):
    """A model uncertainty as large as the offset (what the station's own
    jackknife would say of one nobody else constrains) undoes the
    confidence of a fixed-model run: AN0's x4 is mostly left alone, the
    others are untouched, and a per-IF value of the wrong length is an
    error."""
    r = one_station_far_off.gscale(bayes=True, models=("point1",), quiet=False, verbose=False, plot=False, apply=False,
                                         model_sigma={"AN0": [2.0, None], "AN9": 0.5})
    assert r.p_correction[0, 0] < 0.6
    assert r.factors[0, 0] < 1.3
    np.testing.assert_allclose(np.delete(r.factors.ravel(), 0), 1.0, atol=0.01)
    assert r.settings["model_sigma"]["AN0"][0] == 2.0
    with pytest.raises(ValueError):
        one_station_far_off.gscale(bayes=True, models=("point1",), quiet=False, verbose=False, plot=False, apply=False,
                                         model_sigma={"AN0": [2.0, 2.0, 2.0]})


def test_an_offset_within_the_a_priori_accuracy_is_corrected_as_far_as_it_is_measured(corrupted_uvfits_file):
    """AN3's x1.17 is within reach of the 10% a-priori accuracy, so the data
    hardly say it is off; measured to 1-2% it is still corrected almost in
    full. Buried in a 30% model uncertainty, the same offset is noise to
    the prior and is left alone."""
    path, gerr = corrupted_uvfits_file
    o = _load(path)
    sharp = o.gscale(bayes=True, models=("point1",), quiet=False, verbose=False, plot=False, apply=False)
    blurred = o.gscale(bayes=True, models=("point1",), quiet=False, verbose=False, plot=False, apply=False,
                       model_sigma={"AN3": 0.3})
    assert (sharp.p_correction[:, 3] < 0.5).all() and (blurred.p_correction[:, 3] < 0.5).all()
    np.testing.assert_allclose(sharp.factors[:, 3], _expected(gerr)[3], rtol=0.01)
    assert (blurred.factors[:, 3] < 1.05).all()
    assert any(f.startswith("AN3: within its a-priori accuracy") for f in sharp.findings())


def test_one_correction_for_all_ifs_averages_them(per_if_errors):
    """per_if=False: one correction per station; with opposite errors in
    the two IFs the combined estimate is uncertain and near unity."""
    o, _ = per_if_errors
    r = o.gscale(bayes=True, models=("point1",), quiet=False, verbose=False, plot=False,
                       per_if=False, apply=False)
    np.testing.assert_array_equal(r.factors[0], r.factors[1])
    assert (r.sigma[:, :2] > 0.05).all()
    assert "all IFs" in r.summary()


def test_subbands_are_levelled_around_the_station_level(per_if_errors):
    """if_sigma: each station's level is decided once, on its IF-combined estimate (as per_if=False does), and its
    subbands follow their own estimates around it, each departure shrunk by the if_sigma prior - in full when
    measured well (here the data's own subband steps of 30-75%), not at all when the estimates are noise (AN0 with a
    model uncertainty of a factor e: one level in both IFs)."""
    o, err = per_if_errors
    kw = dict(models=("point1",), quiet=False, verbose=False, plot=False, apply=False)
    shared = o.gscale(bayes=True, per_if=False, **kw)
    r = o.gscale(bayes=True, if_sigma=0.1, **kw)
    truth = 1.0 / err
    truth /= np.median(truth, axis=1, keepdims=True)
    np.testing.assert_allclose(r.factors[1] / r.factors[0], truth[1] / truth[0], rtol=0.02)
    # On top of the station level per_if=False gives, by the shrunk departure from the combined estimate.
    shrink = 0.1 ** 2 / (0.1 ** 2 + r.sigma ** 2)
    np.testing.assert_allclose(np.log(r.factors), np.log(shared.factors) + shrink * (r.mean - shared.mean), atol=1e-6)
    assert (r.p_correction[0] == r.p_correction[1]).all()          # one decision per station
    assert r.settings["if_sigma"] == 0.1 and "IF1" in r.summary() and "10% prior" in r.summary()

    noisy = o.gscale(bayes=True, if_sigma=0.1, model_sigma={"AN0": 1.0}, **kw)
    assert noisy.factors[0, 0] == pytest.approx(noisy.factors[1, 0], rel=0.01)
    np.testing.assert_allclose(noisy.factors[1, 1:] / noisy.factors[0, 1:], truth[1, 1:] / truth[0, 1:], rtol=0.02)
    with pytest.raises(ValueError):
        o.gscale(bayes=True, if_sigma=0.0, **kw)


def test_held_stations_get_nothing_and_hold_the_flux_scale(corrupted_uvfits_file):
    """fixed: AN1 is taken as right (it is x1.40 against the median station AN4): it gets no correction, and the
    estimates of every IF are scaled to it rather than to the median station - so AN4, now 1/1.40 off, is corrected
    and the scale of the data moves onto AN1's."""
    path, gerr = corrupted_uvfits_file
    o = _load(path)
    r = o.gscale(bayes=True, models=MODELS, fixed=["AN1"], quiet=False, verbose=False, plot=False, apply=False)
    expected = _expected(gerr) / _expected(gerr)[1]
    np.testing.assert_allclose(np.exp(np.median(r.naive, axis=0)), expected, rtol=2e-3)
    np.testing.assert_array_equal(r.factors[:, 1], 1.0)
    assert (r.p_correction[:, 1] == 0).all() and (r.applied_sigma[:, 1] == 0).all()
    assert (r.p_correction[:, 4] > 0.95).all()
    np.testing.assert_allclose(r.factors[:, 4], expected[4], rtol=0.02)
    assert r.settings["fixed"] == ["AN1"] and "held, and holding the flux scale: AN1" in r.summary()
    assert not any("median station holds the scale" in f for f in r.findings())
    with pytest.raises(ValueError, match="unknown station"):
        o.gscale(bayes=True, models=("point1",), fixed=["XX"], quiet=False, verbose=False, plot=False, apply=False)


def test_leaves_well_calibrated_data_alone(uvfits_file):
    o = _load(uvfits_file)
    r = o.gscale(bayes=True, models=MODELS, quiet=False, verbose=False, plot=False)
    np.testing.assert_allclose(r.factors, 1.0, atol=2e-3)
    # With nothing to correct, the prior wins.
    assert (r.p_correction < 0.2).all()


def test_threads_do_not_change_the_answer(corrupted_uvfits_file):
    path, _ = corrupted_uvfits_file
    a = _load(path).gscale(bayes=True, models=MODELS, quiet=False, verbose=False, plot=False,
                                 workers=1)
    b = _load(path).gscale(bayes=True, models=MODELS, quiet=False, verbose=False, plot=False,
                                 workers=8)
    np.testing.assert_array_equal(a.applied_log, b.applied_log)
    np.testing.assert_array_equal(a.model_prob, b.model_prob)


def test_run_bookkeeping(corrupted_uvfits_file):
    path, _ = corrupted_uvfits_file
    o = _load(path)
    nant = len(o.antennas)
    r = o.gscale(bayes=True, models=MODELS, quiet=False, verbose=False, plot=False, apply=False)
    assert len(r.runs) == len(MODELS) * (1 + nant)
    assert all(run["ok"] for run in r.runs), r.runs
    assert r.logg.shape == (len(MODELS), 1 + nant, NIF, nant)
    amp, _, _ = o._core.gains()
    assert np.allclose(amp, 1.0), "apply=False must leave the data alone"

    r = o.gscale(bayes=True, models=MODELS, quiet=False, verbose=False, plot=False, apply=False,
                       jackknife=False)
    assert len(r.runs) == len(MODELS)


def test_one_correction_per_station(corrupted_uvfits_file):
    path, _ = corrupted_uvfits_file
    r = _load(path).gscale(bayes=True, models=MODELS, quiet=False, verbose=False, plot=False,
                                 per_if=False, apply=False)
    np.testing.assert_allclose(r.factors, np.broadcast_to(r.factors[:1], r.factors.shape), rtol=1e-12)


def test_model_names():
    assert ModelSpec.parse("clean") == ModelSpec("clean", "clean", 200)
    assert ModelSpec.parse("clean500").n == 500
    assert ModelSpec.parse("gauss2") == ModelSpec("gauss2", "gauss", 2)
    assert ModelSpec.parse("3 points").kind == "point"
    assert ModelSpec.parse("Current").kind == "current"
    for bad in ("gauss0", "wavelets"):
        with pytest.raises(ValueError):
            ModelSpec.parse(bad)


def test_writes_report_figure_and_table(corrupted_uvfits_file, tmp_path):
    path, gerr = corrupted_uvfits_file
    o = _load(path)
    prefix = str(tmp_path / "out" / "synth")
    r = o.gscale(bayes=True, models=MODELS, quiet=False, verbose=False, plot=False, prefix=prefix)

    with open(prefix + ".json") as fh:
        rep = json.load(fh)
    assert rep["best_model"] == r.best_model
    assert [s["station"] for s in rep["stations"]] == o.antennas
    assert rep["findings"] and rep["applied"] is True
    assert set(rep["corrections_per_if"]) == set(o.antennas)

    # UVFITS data: an AIPS table of the constant corrections.
    tasav = prefix + ".TASAV.FITS"
    assert r.files["caltable"] == [tasav]
    with fits.open(tasav) as h:
        sn = h["AIPS SN"].data
    # Two identical rows per station (start and end of the observation).
    assert len(sn) == 2 * len(o.antennas)
    fac = r.factors                                     # [nif, nant]
    np.testing.assert_allclose(sn["REAL1"][: len(o.antennas)], fac.T, rtol=1e-6)
    np.testing.assert_allclose(sn["IMAG1"], 0.0, atol=1e-7)

    if pytest.importorskip("matplotlib"):
        assert os.path.getsize(prefix + ".png") > 10000


def test_station_mismatch_does_not_follow_sensitivity():
    """The same 10% model error on every baseline: chi-squared grows with a station's weight, the mismatch not."""
    from types import SimpleNamespace
    from difmapy.bayescal import _antenna_chisq, _antenna_mismatch
    rng = np.random.default_rng(3)
    sens = np.array([30.0, 1.0, 1.0, 0.5])             # station 0 a phased array, 30x the weight of the others
    a1, a2 = np.triu_indices(4, 1)
    a1, a2 = np.repeat(a1, 400), np.repeat(a2, 400)
    model = np.ones((a1.size, 2), complex)
    wt = (1e4 * sens[a1] * sens[a2])[:, None] * np.ones((1, 2))
    sigma = 1 / np.sqrt(wt)
    vis = 1.1 * model + sigma * (rng.normal(size=model.shape) + 1j * rng.normal(size=model.shape))
    core = SimpleNamespace(stream_vis=lambda: (vis, wt), stream_model=lambda: model,
                           selection=lambda: {"if_used": [True, True]}, rows=lambda: (None, a1, a2))
    o = SimpleNamespace(_core=core, antennas=["YY", "EF", "MC", "T6"])
    chi, _ = _antenna_chisq(o)
    mis = _antenna_mismatch(o)
    assert np.argmax(chi) == 0 and chi[0] > 2 * np.median(chi)
    assert np.allclose(mis, 0.1, rtol=0.05)


def test_a_figure_without_stations_does_not_lose_the_report(corrupted_uvfits_file, tmp_path):
    """No station with a correction (its data all flagged but a few points): the figure has nothing to draw, which
    must not cost the report and the table (EM178, inverse phase referencing: the self-calibration of the target
    failed with numpy's "zero-size array to reduction operation fmin")."""
    import dataclasses
    pytest.importorskip("matplotlib")
    path, _ = corrupted_uvfits_file
    o = _load(path)
    r = o.gscale(bayes=True, models=("point1",), quiet=False, verbose=False, plot=False, apply=False)
    empty = dataclasses.replace(r, applied_log=np.full_like(r.applied_log, np.nan),
                                applied_sigma=np.full_like(r.applied_sigma, np.nan))
    with pytest.raises(ValueError, match="no station has a correction"):
        empty.plot(show=False)
    prefix = str(tmp_path / "empty")
    files = empty.write(prefix, verbose=False)
    assert "plot" not in files and os.path.exists(prefix + ".json") and os.path.exists(prefix + ".corrections.json")


def test_bayes_is_an_option_of_gscale(uvfits_file):
    """The Bayesian calibration is `gscale(bayes=True)`: there is no `bayes_gscale` any more, its options are refused without `bayes`, and the plain gscale's own are refused with it."""
    o = _load(uvfits_file)
    o.addcmp(2.5, 4.0, -2.5)
    assert not hasattr(o, "bayes_gscale")
    with pytest.raises(TypeError, match="models only applies with bayes=True"):
        o.gscale(models=("point1",))
    with pytest.raises(TypeError, match="per_if, workers only apply with bayes=True"):
        o.gscale(per_if=False, workers=2)
    with pytest.raises(TypeError, match="mapstats and outfile"):
        o.gscale(bayes=True, outfile="x.json")
    # The defaults spelt out are not "given".
    assert set(o.gscale(models=("gauss1", "gauss2", "gauss3"), apply=True, quiet=False, verbose=False)["gains"]) \
        == set(o.antennas)


def test_a_stuck_fit_with_more_components_falls_back_on_the_simpler_one():
    """RM015: gauss2 without T6 ended at chi-squared 1.19e6 against gauss1's 0.97e6 and asked T6 for x0.55."""
    from difmapy.bayescal import _nested_fallback

    def run(model, exclude, chisq, value, ok=True):
        if not ok:      # what _one_run returns for a fit that raised: no statistics, no parameter count
            return {"model": model, "exclude": exclude, "ok": False, "error": "RuntimeError: diverged"}
        return {"model": model, "exclude": exclude, "ok": ok, "chisq": chisq, "chisq_before": 2 * chisq,
                "ndata": 100, "nparam": 4, "logg": np.full((1, 2), value)}

    specs = [ModelSpec.parse(m) for m in ("current", "gauss1", "gauss2", "gauss3", "point1")]
    results = [run("current", None, 9.0, 0.0), run("gauss1", None, 9.0, 0.0), run("gauss2", None, 8.9, 0.1),
               run("gauss3", None, 10.5, 0.3), run("gauss1", "T6", 9.7, -0.2), run("gauss2", "T6", 11.9, -0.6),
               run("gauss3", "T6", 0.0, 0.0, ok=False), run("point1", "T6", 5.0, 0.9)]
    replaced = _nested_fallback(results, specs)
    assert replaced == {("gauss3", None): "gauss2", ("gauss2", "T6"): "gauss1", ("gauss3", "T6"): "gauss1"}
    by = {(r["model"], r["exclude"]): r for r in results}
    assert by[("gauss2", "T6")]["chisq"] == 9.7 and by[("gauss2", "T6")]["logg"][0, 0] == -0.2
    assert by[("gauss3", "T6")]["ok"] and by[("gauss3", "T6")]["fallback"] == "gauss1"
    assert by[("gauss3", "T6")]["nparam"] == 12 and "error" not in by[("gauss3", "T6")]   # charged for 3 Gaussians
    assert by[("gauss3", None)]["logg"][0, 0] == 0.1 and by[("gauss3", None)]["nparam"] == 4
    assert by[("gauss2", None)]["chisq"] == 8.9 and "fallback" not in by[("gauss2", None)]   # better: its own
    assert "fallback" not in by[("point1", "T6")]                 # another kind: not nested in the Gaussians


def test_a_failed_full_array_fit_falls_back_and_the_posterior_still_counts_its_parameters():
    """V589A, 1057-797: gauss2 and gauss3 on the full array diverged; their fallback on gauss1 had no parameter
    count and the posterior raised KeyError('nparam'), failing the whole self-calibration of the epoch."""
    from difmapy.bayescal import _model_posterior, _nested_fallback

    ok = {"ok": True, "chisq": 100.0, "chisq_before": 200.0, "ndata": 1000, "nparam": 4, "logg": np.zeros((1, 2))}
    results = [{"model": "current", "exclude": None, **ok}, {"model": "gauss1", "exclude": None, **ok},
               {"model": "gauss2", "exclude": None, "ok": False, "error": "RuntimeError: the model came out empty"},
               {"model": "gauss3", "exclude": None, "ok": False, "error": "ValueError: NaN"}]
    specs = [ModelSpec.parse(m) for m in ("current", "gauss1", "gauss2", "gauss3")]
    _nested_fallback(results, specs)
    full = {r["model"]: r for r in results}
    assert [full[m]["nparam"] for m in ("gauss2", "gauss3")] == [8, 12]
    prob = _model_posterior(full, ["current", "gauss1", "gauss2", "gauss3"])[0]
    assert prob[0] == prob[1] > prob[2] > prob[3]      # same fit, more parameters: less probable


def test_a_component_beyond_the_sky_fails_the_run_instead_of_crashing_the_report(uvfits_file):
    """A fit that diverges puts a component where no sky position exists: modelfit reports it (NaN position), the
    Bayesian run counts it as failed."""
    from difmapy.bayescal import _off_sky

    o = _load(uvfits_file)
    o.addcmp(1.0, 0.0, 0.0)
    assert not _off_sky(o)
    o.addcmp(0.1, 3e8, 3e8)                     # 1.5 rad east and north: off the celestial sphere
    assert _off_sky(o)
    assert all(math.isnan(v) for v in o._sky_position(3e8, 3e8))
    report = o._position_report(3e8, 3e8, 0.1, 0.1)
    assert (report["ra"], report["dec"]) == ("nan", "nan") and math.isnan(report["dec_deg"])
