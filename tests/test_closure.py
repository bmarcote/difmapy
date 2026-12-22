"""Closure invariants and the model fit with the station gains eliminated (`difmapy.closure`)."""

import numpy as np
import pytest

import difmapy
from difmapy import closure
from difmapy.closure import MAS, ClosureData


def simulated(theta, amp=0.0, phase=0.0, noise=0.005, nant=8, ntime=40, nif=2, seed=3):
    """Visibilities of circular Gaussians on `nant` stations rotating with the Earth: station amplitudes constant per IF
    (log-normal of width `amp`), phases random in every integration (width `phase`)."""
    rng = np.random.default_rng(seed)
    a, b = np.triu_indices(nant, 1)
    x, y = rng.uniform(-3e7, 3e7, (2, nant))
    angle = np.linspace(0, 1.6, ntime)[:, None]
    sx, sy = x * np.cos(angle) - y * np.sin(angle), 0.6 * (x * np.sin(angle) + y * np.cos(angle))
    u, v = (np.repeat(s[:, a] - s[:, b], nif, axis=0) for s in (sx, sy))
    k = np.tile(np.arange(nif), ntime)
    data = ClosureData(np.zeros(u.shape, complex), np.full(u.shape, noise ** -2.0), u, v, a, b,
                       np.repeat(np.arange(ntime) * 60.0, nif), k, tuple("ABCDEFGH"[:nant]))
    level = rng.normal(0, amp, (nif, nant)) if amp else np.zeros((nif, nant))
    gain = np.exp(level[k] + 1j * rng.normal(0, phase, (len(k), nant)))
    vis = closure._model(theta, data) * gain[:, a] * np.conj(gain[:, b])
    vis = vis + noise * (rng.normal(size=vis.shape) + 1j * rng.normal(size=vis.shape))
    return closure.replace(data, vis=vis), level


TWO = np.array([[1.0, 0.0, 0.0, 1.0], [0.3, 6.0, -3.0, 2.0]])


def test_invariants_do_not_change_with_the_gains_and_carry_the_closure_phases():
    data, _ = simulated(TWO)
    rng = np.random.default_rng(1)
    g = np.exp(rng.normal(0, 0.7, data.nant) + 1j * rng.uniform(-3, 3, data.nant))
    before, stations = closure.closure_invariants(data, 5)
    after, _ = closure.closure_invariants(closure.replace(data, vis=data.vis * g[data.ant1] * np.conj(g[data.ant2])), 5)
    assert len(before) == (data.nant - 1) * (data.nant - 2) // 2
    np.testing.assert_allclose(after, before, rtol=1e-9)
    ref, j, k = stations[0]
    at = {(int(a), int(b)): data.vis[5, i] for i, (a, b) in enumerate(zip(data.ant1, data.ant2))}
    leg = lambda p, q: at[p, q] if p < q else np.conj(at[q, p])
    np.testing.assert_allclose(np.angle(before[0]), np.angle(leg(ref, j) * leg(j, k) * leg(k, ref)), atol=1e-9)


def test_one_closure_chisq_whatever_the_gains_and_one_per_closure_at_the_truth():
    clean, _ = simulated(TWO)
    model = closure._model(TWO, clean)
    stats = closure.closure_chisq(clean, model)
    assert stats["nclosure"] == len(clean.vis) * (clean.nant ** 2 - 3 * clean.nant + 1)
    assert stats["chisq"] / stats["nclosure"] == pytest.approx(1.0, abs=0.05)
    g = np.exp(np.random.default_rng(2).normal(0, 0.3, (len(clean.vis), clean.nant)) * (1 + 1j))
    z = g[:, clean.ant1] * np.conj(g[:, clean.ant2])
    turned = closure.replace(clean, vis=clean.vis * z, weight=clean.weight / np.abs(z) ** 2)
    assert closure.closure_chisq(turned, model)["chisq"] == pytest.approx(stats["chisq"], rel=1e-5)


def test_finds_the_source_and_the_station_levels_through_large_gain_errors():
    data, level = simulated(TWO, amp=0.15, phase=2.0)
    fit = closure.fit_components(data, ncomp=5)
    got = fit["components"][np.argsort(-fit["components"][:, 0])]
    assert len(got) == 2                                      # no component the data do not ask for
    np.testing.assert_allclose(got[1, 1:3] - got[0, 1:3], [6.0, -3.0], atol=0.05)
    np.testing.assert_allclose(got[:, 3], [1.0, 2.0], atol=0.1)
    assert got[1, 0] / got[0, 0] == pytest.approx(0.3, abs=0.01)
    spread = lambda x: x - np.median(x, axis=1, keepdims=True)
    np.testing.assert_allclose(spread(fit["level"]), spread(level), atol=0.02)


def test_a_component_that_does_not_repeat_is_dropped():
    data, _ = simulated(TWO)
    # An error no station gain describes, in a quarter of the time: 5% of the flux at a place of its own.
    ghost = closure._model(np.array([[0.05, -9.0, 5.0, 0.1]]), data)
    vis = data.vis.copy()
    early = data.time < np.quantile(data.time, 0.25)
    vis[early] += ghost[early]
    data = closure.replace(data, vis=vis)
    three = np.vstack([TWO, [[0.0125, -9.0, 5.0, 0.1]]])
    found = closure.component_repeats(data, three)
    assert (found["repeat"][:2] > 50).all() and found["repeat"][2] < 4
    np.testing.assert_allclose(found["parts"][2], [0.05, 0.05, 0, 0, 0, 0, 0, 0], atol=0.008)
    loose = closure.fit_components(data, ncomp=5, min_repeat=0)
    kept = closure.fit_components(data, ncomp=5)
    assert len(kept["components"]) == 2 < len(loose["components"]) and kept["dropped"]
    assert np.hypot(*(np.subtract(kept["dropped"][0][1:3], kept["components"][0, 1:3]) - [-9.0, 5.0])) < 1.5


def test_station_variations_finds_the_station_that_moves_within_the_scan():
    data, _ = simulated(TWO, ntime=60, phase=0.0)
    data = closure.replace(data, time=data.time / 6.0 + 1000.0 * (data.time >= 30 * 60.0))      # two scans of 5 min
    wander = np.radians(25.0) * np.sin(2 * np.pi * (data.time % 1000.0) / 200.0) * (data.time < 1000.0)
    gain = np.exp(1j * wander[:, None] * ((data.ant1 == 2).astype(float) - (data.ant2 == 2)))
    vis = data.vis * gain * np.exp(1j * 0.7 * ((data.ant1 == 4).astype(float) - (data.ant2 == 4)))   # E: constant
    found = closure.station_variations(closure.replace(data, vis=vis), closure._model(TWO, data))
    rms = {(r["station"], r["start"] < 1000.0): r["phase_rms"] for r in found}
    assert rms["C", True] == pytest.approx(25.0 / np.sqrt(2), abs=2.5)
    assert max(v for k, v in rms.items() if k != ("C", True)) < 3.0
    assert {r["bins"] for r in found} == {15}


def test_a_missing_station_and_flagged_baselines_are_no_obstacle():
    data, _ = simulated(TWO, amp=0.1, phase=1.0)
    weight = data.weight.copy()
    weight[: len(weight) // 2, (data.ant1 == 3) | (data.ant2 == 3)] = 0.0
    weight[::7, 4] = 0.0
    data = closure.replace(data, weight=weight)
    fit = closure.fit_components(data, ncomp=2)
    assert fit["chisq"] / fit["nclosure"] == pytest.approx(1.0, abs=0.1)
    assert np.isfinite(fit["level"]).all()


def test_position_comes_from_the_visibilities():
    data, _ = simulated(TWO + [[0, 2.5, -1.0, 0], [0, 2.5, -1.0, 0]])
    assert closure.position_shift(data, TWO) == pytest.approx((2.5, -1.0), abs=0.03)


def test_closurefit_replaces_the_model_and_gives_the_corrections(corrupted_uvfits_file):
    path, *_ = corrupted_uvfits_file if isinstance(corrupted_uvfits_file, tuple) else (corrupted_uvfits_file,)
    obs = difmapy.load(str(path))
    result = obs.closurefit(quiet=False, verbose=False)
    assert obs.model == result["components"] and len(obs.model) == 1
    assert obs.nvariable > 0                                  # modelfit can go on from it
    assert set(result["corrections"]) == set(obs.antennas)
    before = obs.closure_stats(verbose=False)["rchisq"]
    obs.selfcal(amp=True, phase=True, verbose=False)
    assert obs.closure_stats(verbose=False)["rchisq"] == pytest.approx(before, rel=0.05, abs=0.02)


def test_the_checks_of_an_observation(uvfits_file, capsys):
    obs = difmapy.load(str(uvfits_file))
    with pytest.raises(ValueError, match="no model"):
        obs.component_check()
    obs.closurefit(verbose=False)
    checked = obs.component_check()
    assert len(checked) == len(obs.model) and checked[0]["repeat"] > 8
    assert "independent parts" in capsys.readouterr().out
    assert obs.component_check(quiet=True, verbose=False) is None
    assert all(r["phase_rms"] < 10 for r in obs.station_variations())


def test_closure_invariants_of_an_observation(uvfits_file):
    obs = difmapy.load(str(uvfits_file))
    found = obs.closure_invariants(if_index=1)
    n = len(obs.antennas)
    assert {x["if"] for x in found} == {1} and len(found[0]["value"]) == (n - 1) * (n - 2) // 2
    assert found[0]["stations"][0][0] in obs.antennas


def test_says_what_is_missing(uvfits_file):
    obs = difmapy.load(str(uvfits_file))
    with pytest.raises(ValueError, match="no model"):
        obs.closure_stats()
    with pytest.raises(ValueError, match="positive"):
        obs.closurefit(amp_prior=0)
    obs.ignore(*obs.antennas[2:])
    with pytest.raises(ValueError, match="no closures"):
        obs.closurefit(verbose=False)


def test_components_are_emission_inside_the_field():
    """An error of one short baseline asks for a negative or a huge component: neither is fitted."""
    data, _ = simulated(TWO)
    short = int(np.argmin(np.hypot(data.u, data.v).mean(axis=0)))
    vis = data.vis.copy()
    vis[:, short] *= 0.8
    fit = closure.fit_components(closure.replace(data, vis=vis), ncomp=5, min_repeat=0)
    theta, half = fit["components"], 12.0 * data.resolution
    assert (theta[:, 0] > 0).all() and (theta[:, 3] < closure.MAX_WIDTH * half).all()
    away = np.hypot(theta[:, 1] - theta[0, 1], theta[:, 2] - theta[0, 2])
    assert (away < closure.MAX_DISTANCE * half).all()
