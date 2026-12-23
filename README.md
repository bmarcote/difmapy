# difmapy

A modern reimplementation of [Difmap](ftp://ftp.astro.caltech.edu/pub/difmap/difmap.html)
(Shepherd 1997) for interactive VLBI imaging and self-calibration:
a **Rust** compute engine with a **Python** API and **pyqtgraph**
interactive plots.

**Documentation: <https://bmarcote.github.io/difmapy/>** - a user guide
and the full command reference (sources in `docs/`).

Where the original paged one IF at a time through scratch files
(`uvdata.scr`, `ifdata.scr`, `modvis.scr`), difmapy keeps **everything
in RAM**. Visibilities and weights are never modified: flags live in a
separate FLAG array and calibrations in separate gain/baseline tables,
composed on the fly when the working data stream is built. Every
operation — selection, gridding, CLEAN, self-cal, flagging — therefore
runs in real time and is fully reversible.

Differences from the original by design:

* **`select("I")` is permissive**: total intensity is formed from
  whichever parallel hands are usable, so data survive when one hand is
  missing or flagged (difmap called this `pi`, which remains as a legacy
  alias). With both hands present and equal weights this is exactly
  (RR+LL)/2, so the flux scale is unchanged; where only one hand
  survives the other is assumed identical, which neglects circular
  polarization. Output images declare Stokes I. `Q`, `U` and `V` remain
  strict, since a missing hand cannot be guessed for polarization.
  Intensity is also loaded by default if not specified.
* **An IF stays good while any of its channels is**: the channel average
  that forms each IF's visibility is taken over the unflagged channels
  only. difmap flags the whole IF when one selected channel is flagged
  (and deletes it when one is deleted); here the IF is flagged only when
  every channel with data is.
* reads **UVFITS and Measurement Sets** (both single-source)
* **flags are stored in an explicit FLAG column**, the MS convention,
  and can be written straight back into the MS with `save_flags()`
  instead of having to write out a new UV file.
* **Calibration tables can be exported for CASA and AIPS** via `savecaltable()`: a CASA "G Jones" table and/or an AIPS SN table in a TASAV FITS file (by default whichever matches the data you loaded). The table compiles all calibration corrections performed to the data in the Difmapy session, so it can be applied inside CASA or AIPS to other data sets, such as the other sources of the observation.
* **Bayesian station amplitude calibration** with `gscale(bayes=True)`: `gscale` with each station left out of the source model in turn, several source models compared, and the corrections shrunk towards the a-priori calibration, with a JSON report, a diagnostic figure and a calibration table (see below).
* native **multi-IF / multi-channel** handling: all subbands (IFs /
  SPWs) are gridded together (multi-frequency synthesis), and each may
  have a different number of channels
* **loading selects total intensity**, since that is how nearly every
  session starts (`stokes=None` to skip it)
* **Briggs robust weighting** as a single number from -2 to +2, in
  addition to difmap's own `binwid`/`errpow` scheme
* **Modelfitting done inside mapplot() via 'f'**: If you set a component in the image,
  you can directly fit the component to the uv data by pressing "f". No need to do it in the terminal.
* Python API instead of the sphere command language; interactive plots
  use pyqtgraph instead of PGPLOT

The numerics are faithful ports of the difmap algorithms
(uvinvert/uvtrans gridding+FFT, Högbom mapclean, mapres restore,
modvis models, slfcal self-calibration, modfit/lmfit model fitting).

## Install

Building needs a Rust toolchain (https://rustup.rs); using difmapy does
not.

```sh
pip install maturin
maturin develop --release --extras plot,ms   # + Bayesian gscale figure + MS support
```

(Do not follow it with a plain `pip install .`: that replaces the
editable install with a copy, and later edits to the checkout would no
longer take effect.)

difmapy is licensed under the GNU Affero General Public License v3.0
(AGPL-3.0-only); see `LICENSE`. The AGPL permits commercial use and
requires source availability under the same license for distributed
modified versions and qualifying network services. See `INSTALL.md`
for building redistributable wheels and publishing to PyPI.

## Usage

### The `difmapy` command

```sh
difmapy                                   # empty interactive session
difmapy mysource.uvfits                   # load and select Stokes I
difmapy data.ms --stokes I --mapsize 2048 --cell 0.5
difmapy data.ms --channels 0-31           # channel ranges
difmapy big.uvfits --timeavg 10s          # time-average on load
difmapy big.ms --freqavg all              # one channel per IF on load
difmapy multi.ms --field 3C345 --data-column CORRECTED_DATA
difmapy data.ms -c "clean(200, 0.03)"     # run commands on startup
difmapy data.ms --batch -c "wmap('m.fits')"   # scripted, no prompt
```

`difmapy --help` lists every option; the loading ones are the parameters
of `difmapy.load`, which `help(difmapy.load)` documents one by one.

This opens an IPython session with the observation bound to `obs` and
the difmap-style commands available as bare functions, so a session
reads much like difmap:

```
In [1]: invert()
In [2]: add_window(-5, 5, -5, 5)
In [3]: clean(200, 0.03)
In [4]: selfcal(phase=True)
In [5]: radplot()          # opens; the prompt stays usable
In [6]: wmap('clean.fits')
```

The Qt event loop is driven by IPython, so plot windows stay live and
interactive while you keep typing - flagging in a plot updates `obs`
immediately. `load('other.uvfits')` switches dataset and rebinds the
commands. `--batch` makes the same commands usable from shell scripts.

### As a library

```python
import difmapy

obs = difmapy.load("mysource.uvfits")  # or a .ms directory; difmapy.observe
obs = difmapy.load("big.uvfits", timeavg="10s") # time-average on load (also difmapy.uvaver)
obs = difmapy.load("big.ms", freqavg=4)        # average 4 channels at a time (also chanaver)
obs = difmapy.load("big.ms", channels=[(2, 29)], freqavg="all")  # drop edges, then average
obs.header()                           # prints the summary
print(obs.pols)                        # ['RR', 'LL', 'RL', 'LR']

# Loading already selects total intensity; select() changes it at will:
# obs.select("I", channels=[(0, 31)])  # channel ranges (global axis)
# obs.select("RR") / "LL" / "Q" / "U" / "V" / "XX" ... also available
# difmapy.load(path, stokes=None)      # load without selecting anything

obs.mapsize(2048, 0.5)                 # pixels (multiple of 4), mas/pixel
# obs.auto_mapsize()                   # 4096 pixels of resolution/10
obs.uvweight(robust=0)                 # Briggs: -2 uniform ... +2 natural
                                       # (default is difmap's uniform 2, 0)
obs.startmod(flux=1.0)                 # phase selfcal to a point source

for _ in range(4):                     # the classic difmap loop
    obs.clean(200, 0.03)               # prints and returns a summary dict
    obs.selfcal(phase=True)
obs.gscale()                           # amplitude scale per station
obs.selfcal(amp=True, phase=True, solint="scan")
obs.clean(400, 0.02)

obs.mapplot()                          # interactive; also spelled maplot()
obs.radplot()                          # amp+phase vs uv-radius, model in red
obs.projplot(30)                       # vs uv distance projected at PA 30; < / > turn it
obs.vplot(3)                           # amp+phase vs time, 3 baselines/page
obs.vplot(3, "EF")                     # only EF's baselines (difmap's order)
obs.fplot()                            # amp+phase vs frequency, time-averaged
obs.possm()                            # AIPS POSSM: vector averages vs frequency, 3x3 baselines
obs.tplot()                            # time sampling; orange = partly flagged
obs.cpplot()                           # closure phases vs the model
obs.corplot()                          # self-cal gains per antenna; shift+drag flags solutions

info = obs.mapinfo()                   # beam, peak, model, residual noise
obs.restore()                          # restored map, in obs.restored_map
obs.wmap("clean.fits")                 # FITS output with WCS + beam
obs.save("mysession")                  # .uvf .mod .win .par.json, plus the
                                       # .ms, caltable and image (see below)
                                       # (+ mysession.ms if loaded from an MS)
# later: obs = difmapy.Observation.get("mysession")

obs.clearmodel()                       # drop every component and start over
```

Commands follow one convention, so the prompt shows the reports and
nothing else:

- `quiet=True`, the default, returns None: nothing is echoed as
  `Out[n]: {...}` under the report a command prints. `quiet=False` hands
  the result back - a dict, a count, the observation itself (so
  `obs.select("I", quiet=False).mapsize(...)` still chains).
- `verbose=True`, the default on every command that prints a report
  (`invert`, `clean`, `restore`, `modelfit`, `selfcal`, `gscale`,
  `selfant`, `startmod`, `header`, `savecaltable`,
  `wflags`, `save`), prints it; `verbose=False` prints nothing.

Queries whose whole point is their value (`imstat`, `mapinfo`,
`noise_stats`, `moddif`, `scans`, `station_gains`, `spectrum`,
`closure_phases`, ...) always return it, and plot commands always return
their window. A scripted run that keeps the numbers asks for them:

```python
res = obs.clean(200, 0.03, quiet=False)
res["ncomp"], res["cleaned_flux"], res["total_flux"], res["residual_rms"]

fit = obs.modelfit(quiet=False)   # niter=-1: iterate until it converges
fit["rchisq"], fit["converged"], fit["components"], fit["errors"]

g = obs.gscale(quiet=False)       # {"gains": {"EF": 1.03, ...}, ...}
g["gains"]["EF"], g["gains_per_if"]["EF"]

sc = obs.selfcal(phase=True, quiet=False)   # difmap's "fit before/after"
sc["fit_before"]["rms"], sc["fit_after"]["rms"], sc["fit_after"]["sigma"]
sc["map_before"]["max"], sc["map_after"]["rms"]   # when a map exists

res = obs.clean(200, 0.03, quiet=False, verbose=False)   # silent
```

`gscale` reports the same before/after numbers. Note that with its
default `float_scale=False` (difmap's behaviour) the gains are
renormalised to preserve the *data's* flux scale rather than pull it
onto the model, so the corrections can be large while the map peak
barely moves - the fit statistics are what show that they were applied.

Every one of them also takes `outfile=`, which writes the same result
to a JSON file (whatever `quiet` says):

```python
obs.clean(200, 0.03, outfile="clean.json")
obs.selfcal(phase=True, outfile="selfcal1.json")
obs.mapinfo(outfile="image.json")
```

`invert`, `clean`, `modelfit`, `selfcal`, `gscale`, `imstat`,
`noise_stats`, `moddif`, `mapinfo`, `station_gains`,
`baseline_corrections`, `spectrum`, `closure_phases` and `scans` all
accept it. Arrays become lists and NaN - which JSON has no syntax for,
and which means "no solution" here - becomes `null`.

`selfcal` measures the model-data fit on both sides of the solution, as
difmap does (`obs.moddif()` on its own returns the same numbers), and
adds the residual-map statistics whenever a map is already there -
which costs nothing in an imaging loop, because self-cal invalidates the
map and the next `clean` would have to re-invert anyway. Pass
`mapstats=False` to skip them or `verbose=False` to print nothing.

`selfcal(converge=True)` alternates self-calibration and `modelfit()`
(same selfcal parameters every time) until the model-data fit stops
improving - the fit's sigma after one selfcal and after the next differ
by less than `converge_threshold`, 0.01 (1%) by default - or
`converge_maxiter` (20) selfcals have run. The model needs free
parameters. The result adds `converged`, `niter`, `fit_change`, the last
`modelfit` result and a per-iteration `history`, which also records how
much each selfcal moved the gains:

```python
sc = obs.selfcal(amp=True, phase=True, solint="scan", converge=True,
                 quiet=False)
sc["converged"], sc["niter"], sc["fit_change"]
```

With no model at all, `modelfit` seeds itself with a circular Gaussian of
zero width at the peak of the residual map, so `obs.modelfit()` on a
freshly loaded dataset already does something sensible.

### Flagging

Flags are held in an explicit FLAG array and every edit is reversible:

```python
obs.flag(station="EF", if_index=2)                 # all EF baselines, IF 3
obs.flag(baseline=("EF", "JB"), tmin=0, tmax=3600)
obs.unflag(station="EF", if_index=2)
print(obs.flagged_fraction)

obs.save_flags()        # write FLAG (+FLAG_ROW) back into the source MS
```

`save_flags()` also works on data that were averaged in time or
frequency (on load or with `uvaver`/`chanaver`): a flagged averaged
sample flags every sample of the MS that went into it. Since an average
cannot tell which of its inputs were good, unflagged ones are left as
the file has them - from averaged data, flags are only ever added.

### Flag tables for AIPS and CASA

`obs.wflags(path, outformat=...)` writes the flags *added in the
session* as a list of selections - station or baseline, IFs, channels,
time range - so they can be applied to the original data or to other
data of the same observation:

* **AIPS** (the default for UVFITS data): an FG table in a TASAV FITS
  file. `FITLD` it, `TACOP` with `INEXT 'FG'` onto the UV data, and it
  applies wherever `FLAGVER` selects it.
* **CASA** (the default for a Measurement Set): a flag-command list,
  applied with `flagdata(vis=..., mode='list', inpfile=path)`.

The list is kept short: consecutive integrations become one time range,
consecutive IFs one entry, and a station flagged on all its baselines
one station entry (data the file already has flagged never break a
run). After averaging on load, a time range is the whole averaging bin
and channels are the original ones. Flags already in the file are not
repeated, and samples you *un*flagged cannot be expressed in such a list
- `save_flags()` writes the exact state into a Measurement Set for that.
Both formats are checked against the packages themselves: AIPS (`SPLIT`
with the table) and CASA (`flagdata`) end up flagging exactly the
samples difmapy has.

### What `save()` writes

`obs.save("prefix")` keeps the whole session, and prints the list of
files (and returns it, with `quiet=False`):

| file | when | what |
|---|---|---|
| `prefix.uvf`, `.mod`, `.win`, `.par.json` | always | calibrated UV data, model, CLEAN windows, imaging parameters - what `get()` restores |
| `prefix.ms` | data from a Measurement Set | unaveraged: a copy of the original with `CORRECTED_DATA` and `FLAG` filled in. Averaged: a new MS built on the original's structure and subtables, with the averaged rows (`DATA` as loaded and averaged, `CORRECTED_DATA` calibrated), flags, weights and, after channel averaging, rewritten spectral windows |
| `prefix.G` or `prefix.TASAV.FITS` | once self-calibration has been applied | the calibration table, in the data's own format (CASA / AIPS) |
| `prefix.flagcmd` or `prefix.FG.TASAV.FITS` | once flags have been added | the session's flags, in the data's own format (see below) |
| `prefix.fits` | once there is a model | the restored CLEAN map, in the weighting in use |
| `prefix.robust-2.fits` ... `prefix.robust+2.fits` | once there is a model | the restored map for each robustness mapplot offers (-2, -1, 0, +1, +2), each with its own beam |

`ms=`, `caltable=`, `flags=` and `image=` take `False` to skip that file
or `True` to make its absence an error. The averaged MS drops rows that hold no
data at all and does not carry autocorrelations or `MODEL_DATA`.

Interactive flagging (`radplot`, `uvplot`, `vplot`): **Shift+drag**
sweeps a box to flag, **Ctrl+drag** unflags, `f`/`F` act on the nearest
point, **Ctrl+Z** / **Ctrl+Shift+Z** (or Ctrl+Y) undo and redo the last
edit, and `x` shows or hides the flagged points (hidden by default).
A box acts only on what is drawn: IFs switched off in the legend are
left alone. **Shift+S**, then a drag (no modifier needed, orange box),
*smart-flags* the box instead: every point in it is taken as an outlier
and flagged, and `difmapy.outliers`, run on the whole stream, looks for
the antenna behind them - of the two of a selected baseline, the one
whose other baselines depart with it; an antenna most of whose baselines
are in the box, outright - and flags that antenna on every baseline over
the time range of the fault, its rising and decaying edges included. A
point no antenna explains is flagged on its own. On a phase panel the
phases are tested too, elsewhere the amplitudes only. One Ctrl+Z takes
it back; Esc (or Shift+S again) cancels an armed selection.
`obs.smartflag()` (the dashboard's **Smart flag**) runs the same
flagger over all the data instead, flagging the antennas whose baselines
depart together beyond `antenna_sigma` (5) and single baselines beyond
`baseline_sigma` (5); a box lowers the antenna threshold towards
`sigma` (3) as it shrinks, keeping the expected number of wrongly
blamed antennas no higher than such a search makes.
Plain drag/wheel keep pyqtgraph's pan/zoom, and `h` shows the full key
legend of whichever plot is in front. In `vplot` the space bar switches
flagging between the displayed baseline and every baseline of its first
antenna; each baseline's amplitude and phase panels are framed together
by a heavy border, and the time axis (and `u`) always spans the whole
observation. `tplot` marks an integration blue when all of a station's
baselines are unflagged and orange when some are flagged, as difmap
does; Shift+drag (Ctrl+drag) over it flags (unflags) every baseline of
the stations whose rows the box covers, at the integrations inside it,
with the same Ctrl+Z undo.

Plots against time (`vplot`, `tplot`, `corplot`, `cpplot`) cut out any
gap between integrations longer than 10% of the observation, so scans
hours apart sit side by side instead of leaving most of the axis empty.
The cuts are shaded, and the axis still reads real times. Every plot
opens scaled to show all of its data, except the map (see below).

Undo is exact: each edit stores the affected rows of the FLAG column
before and after, so it restores what was there even where the edit
overlapped data that was already flagged.

Three keys mean the same thing in **every** plot, as they do in difmap:

| key | action |
| --- | --- |
| `z` | restore the y axis range (difmap's `Z`); phase panels return to +-180 |
| `u` | restore the x axis range (difmap's `U`) |
| `r` | reload the plot from the data, after editing it from the prompt |

`r` matters because a window does not know when the data behind it
changes: flag, calibrate, `ignore` a station or re-image from the
prompt, then press `r` to catch up.

Open windows are held for you, so `mapplot()` at the prompt stays alive
without having to keep the returned object, and they are destroyed when
the session ends. `difmapy.plots.open_windows()` lists them and
`close_all_windows()` shuts them all.

Data that are absent from the file (zero weight) count as permanently
flagged and cannot be unflagged, matching difmap's deleted-data flag.

### Two things worth knowing

**Only the inner quarter of a map is valid.** As in difmap, the grid is
padded: outside the central quarter the gridding correction amplifies
pixels without bound, so values there are meaningless (a dirty beam
can even exceed 1 out there). `clean` and `imstat` already restrict
themselves to that area; when working with the arrays directly use
`obs.valid()`, `obs.peak_offset()` or `obs.valid_slice` rather than
scanning the whole image.

**Weighting defaults follow difmap**, i.e. uniform with a 2-pixel bin
and no amplitude-error weighting (`invdef` in difmap.c), so a first
image reproduces what difmap would give. Use `obs.uvweight(0, -1)` for
natural weighting that uses the data weights - it roughly doubles the
beam size on typical VLBI data.

**Briggs robust weighting** is available as a single number,
`obs.uvweight(robust=R)` with R from -2 (uniform, sharpest beam) to +2
(natural, lowest noise); it supersedes `binwid`/`errpow` while set, and
`mapplot(uvweight=R)` - or the "Weighting" box at the top of the
mapplot window, which offers difmap's own scheme and R = -2, -1, 0, +1,
+2 - is the same knob. The two ends reproduce difmap's
own uniform and natural weighting.

**Map dimensions no longer have to be powers of two** - any multiple of
four works, since the FFTs handle arbitrary lengths - but powers of two
(or products of small primes) are still much the fastest.

### Setting a station aside

```python
obs.ignore("ef")                  # case-insensitive; several names allowed
obs.ignored                       # ['EF']
...                               # image, self-cal, fit, plot without it
obs.unignore()                    # or unignore("EF"); no argument = all
```

`ignore` flags every baseline of those stations, so imaging, model
fitting, self-calibration and the plots all skip them - but unlike
`flag` it remembers their exact flag state first, and `unignore` puts
that back rather than unflagging wholesale. That is the difference:
everyone else's data can be flagged and calibrated in the meantime, and
the station still comes back with its own history intact. An `unflag`
does not resurrect an ignored station either, whether it comes from the
prompt or from a rubber-band in a plot.

Two consequences worth knowing. Flag edits made to an ignored station's
own baselines while it is away are discarded by `unignore`, since it
restores the remembered state. And self-calibration solved while a
station is ignored has no solution for it, so it returns uncalibrated
for those intervals - self-calibrate again, or `selfant` to hold it
fixed. `selfant()` with no arguments lists every antenna's constraints;
`selfant("all", weight=...)` (or `"*"`) sets them for the whole array,
and `fix`/`weight` left out keep their current values.

### Units, and solutions per scan

Every argument that carries a time takes a string with its unit as well
as a bare number:

```python
obs.selfcal(phase=True, solint="30s")      # seconds
obs.selfcal(phase=True, solint="1min")     # 1 minute
obs.selfcal(amp=True, solint="1.5 hours")
obs.uvaver("2min")                         # averaging interval
obs.flag(station="EF", tmin="1h", tmax="1.5h")
obs.spectrum(tmax="30min")
```

Units are `s`/`sec`/`second(s)`, `m`/`min`/`minute(s)`,
`h`/`hr`/`hour(s)` and `d`/`day(s)`. A **bare number keeps the unit that
argument has always had** - minutes for `selfcal`'s `solint`, as in
difmap, seconds for time ranges and for `uvaver` - so existing scripts
are unaffected; a string is how you ask for something else.

A solution interval also accepts scans:

```python
obs.selfcal(phase=True, solint="scan")     # exactly one solution per scan
obs.selfcal(phase=True, solint="2scan")    # one per two scans
```

`"scan"` bins by whole scans rather than by a duration, so each scan
gets one and only one solution however long it is - which a fixed
interval cannot guarantee, since its bins are aligned to the clock and
straddle the gaps. Scans are difmap's definition: two integrations more
than a gap apart belong to different scans. The default gap is five
times the median integration spacing (difmap's own default is a flat
hour, which suits breaking a plot axis rather than self-calibrating),
and `scangap=` overrides it:

```python
obs.scans()                                # [{'first':…, 'tmin':…, 'nint':…}, …]
obs.default_scangap                        # the gap scans() used, in seconds
obs.selfcal(phase=True, solint="scan", scangap="4min")
```

With a finite interval the solutions are not applied as steps. As
difmap does, each bin's solution is smoothed and interpolated onto the
integrations with a Gaussian of `sigma = 0.375 * solint` truncated at
2.5 sigma, each bin weighted by the area under that Gaussian within it,
so `corplot` shows the corrections evolving smoothly rather than
jumping from one bin to the next. Per-integration solving (`solint=0`)
has nothing to interpolate, `gscale` is one solution by definition, and
a scan-based interval is a step per scan by construction - blending
across a slew gap would undo the point of solving per scan. Where a
station's data gap is wider than the interpolation can reach, those
integrations get no solution at all and are left out of the plot.

`selfcal` reports the interval it used and how many solution bins came
out, so a per-scan solution can be checked at a glance:

```
selfcal: phase per scan; 8 solution bins, 0 unusable, 0 bad telescope solutions
```

### Exporting calibration to CASA and AIPS

difmapy never rewrites an MS's visibilities: `DATA`/`CORRECTED_DATA` are
only ever read, corrections live in a separate gain table in memory, and
the only column written back is `FLAG` (see `save_flags`). That is the
same separation CASA and AIPS make, so the gains can be handed over as a
calibration table. `savecaltable(path, outformat=...)` writes a CASA
table (`"CASA"`), an AIPS SN table in a TASAV FITS file (`"AIPS"`), or
both (`"both"`; case does not matter). By default it writes the one that
matches the data: CASA for a Measurement Set, AIPS for UVFITS (or, if
you pass only `ms=` or only `uvfits=`, the one that file is for). With
`"both"`, `path` names the CASA table and the AIPS file is
`<path>.TASAV.FITS` (or give a `.fits` path, and the CASA table drops
the extension).

```python
obs.selfcal(phase=True)
obs.selfcal(amp=True, phase=True, solint=30)
obs.savecaltable("mysource.G")            # CASA "G Jones" table
```

```python
# in CASA, on the same or another MS with the same stations:
applycal(vis='other.ms', gaintable=['mysource.G'], interp=['nearest'])
```

The table is a snapshot of everything accumulated so far. To keep one
table per self-cal round, in the usual CASA style, mark a point and
export the increment - applying the chain is equivalent to applying the
cumulative table:

```python
mark = obs.gain_snapshot()
obs.selfcal(amp=True, phase=True)
obs.savecaltable("round2.G", since=mark)
# applycal(..., gaintable=['round1.G', 'round2.G'])
```

difmapy stores the *correction* it applies to the data
(`V_corr = V·c_p·conj(c_q)`) whereas CASA divides by antenna *gains*
(`CORRECTED = DATA/(G_p·conj(G_q))`), so the exported table holds
`G = 1/c`. This is verified against CASA in the test suite: `applycal`
reproduces difmapy's visibilities to float32 precision.

Notes and limits:

* an MS is needed for the antenna/spw/field metadata a caltable refers
  to; it defaults to the one loaded, and `ms=` accepts another. Antennas
  are matched by **name**, so gains derived from an averaged dataset can
  be applied to the full-resolution MS.
* the gains are polarization-independent (they are solved on the
  total-intensity stream) and are written to both parallel hands.
* `resoff` baseline corrections and `shift` cannot be expressed in a
  G table; `savecaltable` reports them rather than dropping them
  silently. Use `wobs()` to write data with everything applied.
* exporting from UVFITS-loaded data works with `ms=`, but timestamps in
  a UVFITS file can differ from the MS's by a fraction of an
  integration, so prefer exporting from the MS-loaded observation.

#### AIPS

```python
obs = difmapy.load("mysource.uvfits")
obs.selfcal(amp=True, phase=True, solint=30)
obs.savecaltable("mysource.TASAV.FITS")   # AIPS SN table (the default here)
```

```
FITLD  the TASAV file                      -> MYSRC.TASAV.1
TACOP  inext 'SN' from it onto the UV data
single-source data: DOCAL 1, GAINUSE <that SN version> (SPLIT, IMAGR...)
multi-source data:  CLCAL first, to turn it into a new CL table
```

The file is laid out as AIPS 31DEC24's own TASAV/FITTP output: one dummy
visibility plus the FQ, AN and SN (revision 11) tables. An SN table
refers to AIPS **station numbers** and counts time in days from the
file's reference date, so both are taken from the UV file the table is
meant for: the one loaded, or another given as `uvfits=` (antennas
matched by name). For data loaded from an MS, antennas are numbered in
ANTENNA-table order from 1, as CASA's `exportuvfits` does. `SOURCE ID`
is 0, so the table applies to every source once copied onto a
multi-source file.

AIPS multiplies the data by `conj(g_p)·g_q` - the same amplitude
convention as difmapy but the opposite phase sign - so the SN table
holds `g = conj(c)`. The test suite checks this in AIPS itself when it
is installed: FITLD, TACOP and SPLIT with `DOCAL 1` reproduce difmapy's
corrected visibilities to float32 precision.

### Bayesian amplitude calibration

`gscale` finds one amplitude correction per station against a model -
but that model was built from the same data, so a station whose
amplitude scale is wrong has already pulled the model towards its error.
`gscale(bayes=True)` breaks that circle and puts error bars on the result:

```python
r = obs.gscale(bayes=True, prefix="3C345_bayes", quiet=False)  # runs, applies, writes report
print(r)                                    # the summary again
r.plot()                                    # the diagnostic figure
r.factors                                   # [IF, station] corrections applied
```

Like `gscale`, it solves every IF separately (`per_if=True`, the
default): the summary has one column per IF with the correction, its
1-sigma uncertainty and a mark where it is needed (`*`, P >= 0.95) or
probably needed (`?`, P >= 0.75), the findings name the IFs, and the
figure shows each station's IFs side by side. `per_if=False` combines
them into one correction per station. With `if_sigma` (e.g. 0.1) each
station's level is decided once on its IFs together, and every IF
follows its own estimate around it, shrunk by a Gaussian prior of that
width: well-measured subband steps are levelled, a weak station's
per-IF noise collapses to one level. `fixed` stations (already right: e-MERLIN
antennas set against 3C286, say) get no correction and hold the flux
scale of every IF, so the others are scaled to them.

1. **Leave one station out.** For each station (and once for the full
   array) the source model is rebuilt with that station ignored, phase
   self-calibrating as it goes. The station is then brought back, phased
   up against that fixed model, and the whole array `gscale`d, so its
   correction comes from a model it had no say in. The runs that leave
   out the *other* stations give a jackknife spread. Where leaving a
   station out moves its own estimate a lot, that shift counts as
   systematic uncertainty too: it may mean the full-array model had
   absorbed the station's error, or just that the station's baselines
   reach spatial frequencies nobody else constrains.
2. **Compare source models** (`models=`, default one to three
   Gaussians; also `clean`, `pointN`, `cleanN` and `current` - CLEAN is
   not in the default because the comparison often favoured it where it
   should not have) by the Bayesian
   information criterion on the full array, with the chi-squared
   rescaled by the best model's reduced chi-squared (VLBI weights are
   rarely absolute). The corrections are averaged over models by their
   posterior probabilities.
3. **Shrink to the prior**: a Gaussian on each log-amplitude correction
   of width `prior_sigma` (default 10%, the a-priori calibration
   accuracy). The Bayes factor between "a correction is needed" and "it
   is not" gives `P(needed)` for every station, and what is applied is
   the posterior average over both, so corrections the data do not
   demand are left out.

Every run works on its own copy of the observation and releases the GIL
in the heavy steps, so the runs go in parallel threads (`workers=`; 36
runs on the 3C345 test data take 2 s on 10 cores). `timeavg=` averages
the working copy first for long tracks. `prefix` writes
`<prefix>.json` (settings, per-model evidence, per-station and per-IF
corrections with uncertainties and probabilities, the influence matrix,
every run, and the findings in words), `<prefix>.png` (the diagnostics:
corrections against the prior, `P(needed)`, model evidence, the
leave-one-out influence matrix, per-station fit before/after) and a
calibration table of the constant corrections. The table goes to
`<prefix>.G` and/or `<prefix>.TASAV.FITS` (`outformat=`, `ms=` and
`uvfits=` as for `savecaltable`), ready to apply to the other sources.
The figure needs matplotlib.

### Notebooks and pipelines

Every plot also works without a window. In a Jupyter notebook - or
anywhere without a display, such as a server or a CI job - plots are
drawn off-screen and shown in the cell output, and every plot command
returns an object that can be saved:

```python
obs.radplot()                              # appears in the notebook
p = obs.vplot(3)
p.savefig("plots/vplot_{page}.png")        # every page, numbered from 1
obs.mapplot().savefig("map.png", width=1400, height=1000)
p.set_page(2); p                           # show page 3 inline
```

`difmapy.plots.set_mode("window")` switches a notebook to interactive Qt
windows instead (the Qt event loop is hooked in, as `%gui qt` does, so
the kernel stays responsive); `"inline"` forces off-screen plots
anywhere, and `"auto"` is the default. `$DIFMAPY_PLOT_MODE` sets the
same from outside, and `difmapy --batch` always draws inline. Paged
plots (`vplot`, `cpplot`, `corplot`, `fplot`) take `set_page(n)` in
place of the `n`/`p` keys, and radplot's antenna highlight and
projplot's angle have `cycle_antenna()` and `rotate_projection()`.

### What gets written out

`wobs` applies the antenna gains and baseline corrections to the data
it writes. Following difmap, accumulated `shift`s are *not* frozen in
unless you ask (`wobs(..., freeze_shift=True)`); `save()` records the
shift in its parameter file and `get()` re-applies it, so a saved
session round-trips exactly.

### Model fitting

```python
obs.addcmp(1.5, 2.0, -1.0, type="gauss", major=3.0, ratio=0.7, phi=30,
           free=["flux", "pos", "shape"])
res = obs.modelfit(quiet=False)  # niter=-1: run until it converges
print(res["rchisq"], res["converged"], obs.model, res["errors"])
```

The fit prints its statistics and then each fitted component, numbered
as in `res["components"]`:

```text
Component 0 (gauss):
  Flux density:      1.5021 ± 0.0034 Jy
  Centroid position: 2.0031 ± 0.0042 mas East, -1.0012 ± 0.0051 mas North
  Position (ICRS):   RA 16:42:58.81014044 ± 0.0042 mas, Dec +39:48:36.9929848 ± 0.0051 mas
  Size:              3.012 ± 0.021 mas FWHM, axial ratio 0.702 ± 0.008, PA 30.14 ± 0.83 deg
```

A flux density is given in whichever of Jy, mJy and µJy puts the number
between 0.1 and 100, and a parameter that was not fitted is marked
`(fixed)`. The absolute position is the phase centre plus the offset
(whatever `shift` there is), with the offsets' errors as those of RA and
Dec; `res["positions"]` returns it for every fitted component (`ra`,
`dec`, `ra_deg`, `dec_deg`, `ra_err_mas`, `dec_err_mas`, `frame`,
`equinox`). The FITS images say `RADESYS = 'ICRS'` (FK4 for B1950 data).
These are the fit's formal errors: the phase centre's own uncertainty is
not included.

`niter=-1` (the default) iterates until successive Levenberg-Marquardt
steps stop improving the reduced chi-squared; pass a positive `niter`
for a fixed number of steps. With no model at all, `seed_model()` is
called first: a circular Gaussian of zero width carrying the peak flux,
placed at the peak of the residual map.

What `addcmp`, `clean`, `rmodel` and `modelfit` produce is part of the
model straight away: `obs.model` is always the whole model, and there is
no `keep` step. Components keep their free parameters, so a fit can
simply be run again to iterate. As in difmap (`obvarmod`), components
without free parameters - CLEAN components above all - are held fixed,
their visibilities subtracted before the fit so that it does not absorb
their flux a second time. `modelfit(free=...)` overrides the masks: a
list gives one spec per model component; a single spec sets which
parameters vary on the components that already have free parameters (or
on every component, if none has).

Like difmap's, this is a local optimizer: it converges from a sensible
starting guess but can settle in a local minimum from a far-off one, so
start from something like the map peak. The reported `errors` are
first-order estimates from the inverse Hessian and ignore parameter
covariances.

### The interactive map display

`obs.mapplot()` (or `maplot()`) takes `mapsize=`, `cellsize=` and
`uvweight=` (a Briggs robustness), which override the current imaging
setup. With none given and `mapsize()` never called, it images 4096
pixels of a tenth of the estimated resolution (lambda / B_max), and it
prints the beam it is showing. The "Weighting" box above the image
switches between difmap's `uvweight` scheme and Briggs robust -2 ... +2
and re-images straight away (the choice stays set, as `uvweight()`
would leave it). Beside it, the UV range (min, max) and Taper (value,
radius) fields set `uvrange` and `uvtaper` on Enter;
`mapplot(uvrange=(5, 100), uvtaper=(0.5, 20))` sets them on opening.

The window opens on a field **ten beams across** (the beam's major
axis), not on the whole map, which at the automatic size is hundreds of
beams wide: around the phase centre, or around the source when it lies
further out - the brightest model component, or without a model the
map peak if it reaches 6 times the noise. It never reaches past the
valid inner quarter. The mouse wheel zooms out, `z` or `u` come back to
it, and a CLEAN or re-image keeps whatever zoom you chose. A
double-click window is a tenth of the displayed field across.

`uvtaper(value, radius)` multiplies every visibility's gridding weight
by `value ** ((r / radius) ** 2)` - 1 at the centre of the UV plane,
`value` at `radius` - and `uvrange(uvmin, uvmax)` images only the
visibilities between the two radii (`uvmax` 0: no limit). Both take
**M-lambda** as bare numbers, or a number with a unit (`"500k"`,
`"20M"`, `"2e7 lambda"`); bare numbers used to be wavelengths, so a
taper radius beyond 100 G-lambda is refused with a hint.

The image is shown as difmap shows it: in its pseudo-colour table
(`rainbow`: dark blue through cyan, green and yellow to red) or, with
`g`, its grey scale, with the colours spanning the displayed map from
its minimum to its peak - so the noise stays dark and the source stands
out. `mapplot(cmap="grey")` starts in black and white, and
`cmap="viridis"` gives the previous colours. `l` redistributes the same
colours logarithmically for faint structure, and the colour-bar handles
set any other range.

The restored map (`3`) is drawn with contours: solid from 3 times the
noise of the residual map upwards in factors of sqrt(2), dashed for the
negative levels from -3 sigma down. Each is drawn light or dark,
whichever stands out against the colour scale at its level (a contour in
the scale's own colour would be invisible on the image), and follows
the colour bar when its range changes.

| key | action |
| --- | --- |
| double-click | add a CLEAN window (drag to move/resize) |
| `d` | delete the window under the cursor |
| `c` / `i` | CLEAN / re-invert |
| `1` `2` `3` `4` | residual map, dirty beam, restored map, model |
| `m` | add a component: click the centre, then any two points on it |
| `d` (while adding) | point source, then circular Gaussian |
| `f` | fit the placed components to the UV data (modelfit) |
| `C` | clear every model component |
| `l` | logarithmic or linear colour scale |
| `g` | difmap's pseudo-colour table or its grey scale (black and white) |
| `k` | contours on the restored map on / off |
| `z` / `u` | back to the default view (ten beams across) |
| `r` | reload the plot from the data |
| `x` | close and report the image properties |
| `h` / `q` | key legend / close |

The same list runs along the bottom of the window as a footnote, and a
heading over the image names what is being displayed (residual map,
dirty beam, restored map or model) with its peak.

A component placed with `m` is only *drawn*: the flux it starts from is
a guess read off the map, so it is held out of the image until `f` fits
it; closing the window adds any still unfitted. Placing one therefore
never changes the map underneath it, and `f` never invents a component
of its own - place one first.

### Amplitude and phase against frequency

`obs.fplot()` is `vplot`'s frequency counterpart: amplitude and phase
per baseline, every channel of every IF averaged over the whole
observation (or over `tmin`..`tmax`), `nplot` baselines to a page with
`n`/`p` to page through them and `reftel=` to keep one station's.
Amplitudes are scalar-averaged so they do not decorrelate as the fringe
turns; phases come from the vector average, which is what makes a slope
across the band visible. `specplot()` shows the same average over all
baselines at once.

`obs.possm()` is the AIPS POSSM view: a grid of baselines, nine to a
page and three across (`nplot=`, `ncols=`), each an amplitude panel
above a phase panel, both from the *vector* average over time, so a
phase slope or ripple across the band shows and decorrelates the
amplitudes too. `n`/`p` page in the same order as `vplot`, `reftel=`
keeps one station's, and each baseline is framed as in `vplot`. Only the
left column has y labels and only the bottom row x labels, and the
amplitude panels of a page share one scale.

All of them draw on `obs.spectrum()`, which averages *all* channels - the
unselected ones too, so it can be used to choose them - with the
accumulated calibration applied; `calibrated=False` averages the data
as it was loaded.

### The dashboard

`obs.dashboard()` (`dashboard()` at the prompt, `difmapy --dashboard
file.ms` from the shell, `difmapy.dashboard()` with no data yet) puts
every view of the session in one window: `vplot`/`tplot`/`possm` in tabs
top left, `radplot`/`projplot`/`corplot` top right, `mapplot` bottom
left, and the controls and a Python session bottom right. The plots are the usual
interactive ones, embedded; whatever changes the data, the model or the
imaging - a flag edit, a CLEAN, a fit, a command typed in the Python tab
or at the prompt - reloads those it leaves out of date, as `r` would
(plots in hidden tabs when they are next shown). The button at the right
of a panel's tabs (or F11) gives that panel the whole window, and gives
the window back (or Esc).

**Main** is a column of cards, each command's options under its
button: **File...** (the platform's own open dialog: a UVFITS file, or a
Measurement Set - entering its folder picks it) with optional
`timeavg`/`freqavg` and **Load**; **Selfcal** (phase and/or amplitude,
at a solution interval; by default converging with `modelfit`, as
`selfcal(converge=True)`, when the model has components to fit),
**Gscale** (float scale off by default, as for the command; with **Bayes** ticked it runs
`gscale(bayes=True)` over the source models ticked under it, the
Gaussians by default) and **Smart flag** (`smartflag` over all the data, testing the
phases unless unticked, at the antenna sigma typed); **UV range**,
**Taper** and **Map size** (pixels and cell size; an empty field is
chosen from the data). **Python** is an interactive IPython session on
the observation shown: `obs`, and difmap's commands (`clean(200)`,
`selfcal()`, `addcmp(...)`, loops of them), with history, Tab completion
and `clean?`. Opened from the `difmapy` prompt, it is that same session.
**Output** shows everything the
session prints, and under **Save:** buttons for the restored and dirty
maps, the dirty beam, the model, the visibilities, the calibration and
flag tables, and the whole session. A file loaded from the dashboard
becomes the prompt's `obs`. From a terminal (GNU/Linux or macOS) every
difmapy window is drawn in a web-like style - a clean typeface, rounded
fields with a focus ring, blue action buttons, underlined tabs, lighter
field captions - following the system's light or dark appearance; the
macOS app keeps the native controls (`$DIFMAPY_STYLE=web|native`
overrides).

### Editing self-calibration solutions

`corplot()` edits solutions as `vplot` edits data (Shift+drag flags,
Ctrl+drag restores, `f`/`F`, Ctrl+Z undo, `x` shows the flagged ones as
red crosses), and so do `obs.flag_solutions(station, tmin, tmax,
if_index)` / `obs.unflag_solutions(...)` from the prompt. A flagged
solution is replaced by interpolating the remaining ones of its antenna
and IF in time (amplitude linearly, phase through the unit phasor), and
the data are re-calibrated from the raw visibilities at once - which are
never modified, for Measurement Sets and UVFITS alike, so no copy is
needed. With no solution left, the data behind it are flagged. A new
`selfcal`/`gscale`/`uncalib` supersedes the edits.

### The macOS app

`python packaging/macos/build_app.py` builds `dist/difmapy.app` and a
drag-to-Applications disk image, `dist/difmapy-<version>.dmg`. The app is
a native SwiftUI program: its window, toolbar, menus, inspector of
commands (data, self-calibration, gain scale with its Bayes switch,
flagging, imaging, map size), open/save panels and Settings window are the
system's own.
Of its four panes, three host difmapy's interactive plots
(vplot/tplot/possm, radplot/projplot/corplot, mapplot), keys and mouse
flagging included, and the fourth shows the session's output or the same
Python session as the dashboard's. The button at the end of a pane's bar
gives it the whole window. Loading, calibrating and saving run in the
background while the window stays live. It embeds its own Python (a
copy of uv's relocatable CPython with difmapy, PySide6-Essentials,
casatools and the rest installed into it) and on first launch offers to
link `/usr/local/bin/difmapy` to the `difmapy` command inside it (macOS
asks for the password). Building needs Xcode. `--dev` builds
`dist/difmapy-dev.app` on the current venv and checkout in seconds, for
working on the app. `--no-ms` leaves out casatools (and with it the
macOS 15 minimum; the app needs 14); the default ad hoc signature runs on
the Mac that built it, and `--sign "Developer ID Application: ..."
--notarize <profile>` makes a disk image other Macs accept.

### The colour bar

Drag the two handles on the colour bar to set the displayed range.
`l` (or `mapplot(scale="log")`) switches the colours to a logarithmic
scale: the stretch is a redistribution of the colour map, not of the
pixel values, so the levels and the bar's axis stay in Jy/beam and the
negative half of a residual map keeps its place.

Beside the colour bar is a histogram of the displayed pixel values with
a Gaussian fitted to the residual noise, which shows the noise
distribution and any emission standing above it at a glance. Closing
with `x` prints (and leaves in `plot.result`) the `mapinfo()` dict: beam,
peak position and flux, model components, total flux, residual rms.

### Other commands

`shift`/`unshift`, `resoff`/`clroff`, `uvaver`, `uvtaper`, `uvrange`,
`uvzero`, `gscale`, `station_gains`, `uncalib`, `selfant`, `smartflag`,
`clrmod`, `clearmodel`, `auto_mapsize`, `estimated_resolution`,
`mapinfo`, `noise_stats`, `wmodel`/`rmodel`, `wwins`/`rwins`, `wobs`,
`wdmap`, `wbeam`, `imstat`, `spectrum`, `closure_phases`, `specplot`,
`fplot`, `tplot`, `scans`, `ignore`/`unignore`.

## Layout

```
crates/difmap-core   pure-Rust engine (no Python): data model, stream
                     selection, gridding/FFT, clean, restore, selfcal,
                     modelfit, models, closure, editing, geometry
crates/difmap-py     PyO3 bindings (module difmapy._core)
python/difmapy       Python API, UVFITS/MS I/O, pyqtgraph plots
tests/               pytest suite: synthetic data with analytic truth
                     plus real EVN data (3C345, UVFITS and MS)
difmap-master/       reference: original difmap C sources (not built)
```

## Validation

The test suite checks against analytic ground truth and real data:

* the **same EVN observation in UVFITS and MS** loads to identical
  visibilities, weights, flags and uvw, and images identically
* a **point source** inverts to the right pixel with the right flux;
  CLEAN recovers its flux; restore reproduces the peak
* **self-cal** recovers injected antenna gain errors to <2%
* **closure phases** change by <1e-4 degrees under full amplitude+phase
  self-calibration (they are gain-invariant by construction), and a
  full clean/selfcal session ends with a model reproducing them to a
  few degrees on high-SNR triangles
* **modelfit** recovers all six parameters of an elliptical gaussian
  injected into the real uv coverage (reduced chi-squared ~1e-11)
* **shift** translates the map rigidly by exactly the requested pixels
* **MS flag write-back** is bit-exact and provably leaves DATA and
  WEIGHT untouched

## Performance

Release build, 16.6M visibilities (10 antennas, 12 h, 8 IFs x 32
channels x 2 pols, 1024² maps), best of three runs on one desktop:

| operation | time |
|---|---|
| select (average 16.6M vis to 259k) | 8 ms |
| invert 1024² | 40 ms |
| clean 100 iterations | 43 ms |
| selfcal (phase, per integration) | 15 ms |
| flag/unflag a station | 13 ms |
| restore | 39 ms |

Bulk operations are slower but one-shot: loading the data and
`uvaver` are dominated by moving the full cube (~0.9 s each here).

## Documentation

The site is built with [Zensical](https://zensical.org) from `docs/` and
`zensical.toml`; the API reference is generated from the docstrings.

```sh
pip install -r docs/requirements.txt
zensical serve                 # live preview at http://localhost:8000
zensical build --clean         # writes site/
```

Pushing to `main` publishes it to GitHub Pages through
`.github/workflows/docs.yml` (set Pages' source to "GitHub Actions" in
the repository settings).

## Testing

```sh
cargo test                 # Rust core tests
maturin develop && pytest  # Python end-to-end tests
```
