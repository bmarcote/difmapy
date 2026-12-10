# Bayesian amplitude calibration

`gscale` finds one amplitude correction per station against a model -
but that model was built from the same data, so a station whose
amplitude scale is wrong has already pulled the model towards its error.
`gscale(bayes=True)` breaks that circle and puts error bars on the result.

```python
r = obs.gscale(bayes=True, prefix="3C345_bayes", quiet=False)  # runs, applies, writes the report
print(r)                                    # the summary again
r.plot()                                    # the diagnostic figure
r.factors                                   # [IF, station] corrections applied
```

## What it does

1.  **Leave one station out.** For each station, and once for the full
    array, the source model is rebuilt with that station ignored, phase
    self-calibrating as it goes. The station is then brought back,
    phased up against that fixed model, and the whole array `gscale`d -
    so its correction comes from a model it had no say in. The runs that
    leave out the *other* stations give a jackknife spread.

    Where leaving a station out moves its own estimate a lot, that
    shift counts as systematic uncertainty too. It may mean the
    full-array model had absorbed the station's error - or just that the
    station's baselines reach spatial frequencies nobody else
    constrains, and the data cannot tell the two apart.

2.  **Compare source models.** The same is done for several model
    families - by default one to three Gaussians - and the
    full-array runs are weighed against each other by the Bayesian
    information criterion, with the chi-squared rescaled by the best
    model's reduced chi-squared (VLBI weights are rarely absolute). The
    corrections are averaged over models by their posterior
    probabilities.

3.  **Shrink to the prior.** Each station is either *as calibrated* -
    its error drawn from a Gaussian of width `prior_sigma` (default 10%,
    the a-priori amplitude calibration accuracy) - or *off*, drawn from
    a much wider one (`outlier_sigma`). The Bayes factor between the two
    gives `P(needed)`. Each hypothesis shrinks the estimate by its own
    prior, and what is applied is the posterior average over both. An
    offset measured to much better than `prior_sigma` is therefore
    applied almost in full whichever hypothesis wins (as calibrated
    means small, not zero): a station that needs x1.20, measured to 2%,
    gets x1.19. One no better measured than `prior_sigma` is shrunk
    towards no correction unless the data say the station is off, and
    one clearly off is applied in full.

!!! note "It is an approximation"

    The likelihoods are Gaussian throughout (in log amplitude for the
    gains) and the model evidence is BIC, which is what makes every
    step closed-form and the whole thing cheap enough to run on every
    station.

## Per IF

Like `gscale`, it solves every IF separately (`per_if=True`, the
default). The summary has one column per IF with the correction, its 1σ
uncertainty and a mark where it is needed (`*`, P ≥ 0.95) or probably
needed (`?`, P ≥ 0.75):

```
Station corrections (factors multiply the data; +- 1 sigma; * needed, P >= 0.95; ? probably, P >= 0.75;
prior sigma 10%):
  station         IF1 1.611G       IF2 1.642G       IF3 1.675G       IF4 1.706G  rchi2 before   after
  JB            0.972+-5.9%      0.947+-7.2%      0.958+-6.9%      0.977+-6.6%           1671   966.5
  WB            0.838+-8.0%*     0.811+-7.0%*     0.861+-8.5%?     0.914+-8.8%           2930     921
  EF            0.975+-6.4%      0.968+-6.7%      0.996+-5.7%      0.967+-7.2%           4699    2334
```

`per_if=False` combines the IFs into one correction per station.

`if_sigma` (e.g. 0.1) sits between the two: each station's level is decided once, on its IF-combined
estimate, and every IF follows its own estimate around that level, its departure shrunk by a Gaussian prior
of width `if_sigma`. A subband step measured to much better than `if_sigma` is levelled in full, even on a
station left alone as a whole; the per-IF estimates of a weak station, which are noise, collapse to its one
level. An IF without an estimate gets the station's level.

`fixed` names stations whose amplitudes are already right - e-MERLIN antennas set against 3C286's model, say.
They get no correction, and every IF's flux scale is held by them (the median of their estimates there is set to
one, in place of the median station's), so the other stations are scaled to them: what difmap's amplitude
self-calibration does with antennas fixed by `selfant`. They still take part in the source models.

## The diagnostics

![The diagnostic figure of the Bayesian gscale](../images/bayes_gscale.png){ loading=lazy }

- **Station corrections**: the plain full-array `gscale` (orange), the
  leave-one-out estimate (green) and the value applied with its
  uncertainty (blue), against the prior band - each station's IFs side
  by side.
- **Is a correction warranted?** `P(needed)` for each station and IF.
- **Source-model evidence**: how far each model is from the best.
- **Leave-one-out influence**: how much each station's gain moves when
  another is left out of the model.
- **Station fit**: each station's reduced chi-squared before and after.
  The chi-squared grows with a station's sensitivity (the same fractional
  model error costs a phased array or a 100-m dish far more of it), so the
  "worst-fitting station" of the findings is ranked instead by the model
  mismatch: the rms of `V - M` beyond the thermal noise, as a fraction of
  `|M|` (`antenna_mismatch` in the result and its JSON).

## What it writes

With `prefix`:

| file | contents |
|---|---|
| `<prefix>.json` | settings, per-model evidence, per-station and per-IF corrections with uncertainties and probabilities, the influence matrix, every run, and the findings in words |
| `<prefix>.png` | the diagnostic figure (needs matplotlib) |
| `<prefix>.G` and/or `<prefix>.TASAV.FITS` | a calibration table of the constant corrections, for the other sources of the observation (`outformat`, `ms` and `uvfits` as for [`savecaltable`](caltables.md)) |

## Options worth knowing

`models`
:   The source models to compare: `"gaussN"`, `"pointN"`, `"clean"`
    (`"clean500"` for 500 iterations a round), and `"current"` for the
    model already in the observation. The default is
    `("gauss1", "gauss2", "gauss3")`: CLEAN is left out because the
    comparison often favoured it where it should not have, so add it
    explicitly if you want it weighed too.

`prior_sigma`
:   How well you trust the a-priori amplitude calibration. An offset
    within it is corrected as far as it is measured better than it.

`timeavg`
:   Average the working copy first; the corrections are constant, so
    this costs little and speeds up long tracks.

`workers`
:   Threads to use. Every run works on its own copy of the observation,
    so they go in parallel: 36 runs on the 3C345 test data take 2 s on
    10 cores, and the result does not depend on the number of threads.

`apply`
:   `False` to look at the result without changing the data.

All the parameters are in the reference of [`Observation.gscale`](../reference/observation.md); the result object is in the [Bayesian calibration reference](../reference/bayescal.md). Without `float_scale` (the default) the flux scale of every IF is kept by its median station (`norm="median"`); `float_scale=True` lets it follow the model's instead, as for the plain `gscale`.

## What it cannot correct

The Bayesian `gscale` solves what the plain one solves, with error bars, so it shares its blind spots:

- **The two hands.** One gain per station serves RR and LL together, so an RCP/LCP amplitude offset (a wrong
  Tsys or DPFU of one receptor) is invisible to it. Level the hands before the data reach difmapy - vlbipy does
  it in its scalar bandpass.
- **Time.** The corrections are constant over the observation. A station whose sensitivity changes during the
  run keeps that change; follow it with `selfcal(amp=True, phase=False, solint="scan")` on a well-modelled
  calibrator, and keep the Bayesian level by normalising those solutions to their median over time before
  exporting them (`savecaltable(..., solutions=...)`).
- **Small, poorly measured offsets.** An offset within `prior_sigma` whose uncertainty is as large as
  `prior_sigma` is mostly left alone: the data cannot tell it from the calibration's own scatter. A well measured
  one is corrected. The uncertainty is only as honest as the leave-one-out, jackknife and model spreads make it, so
  an error of the source model that every run shares is corrected as if it were the station's.
- **Weak stations per IF.** With `per_if=True`, a station with little signal gets one noisy estimate per IF, and
  the table carries that noise to every source it is applied to. Give an `if_sigma` (or, when the subbands are
  already level, use `per_if=False`).
