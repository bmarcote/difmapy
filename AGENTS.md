# difmapy development notes

## Build & test

- `python build_native.py` builds the release extension for an existing editable checkout and publishes it with an atomic inode replacement, so processes already using the old extension remain safe. On macOS the build supplies Python's dynamic-lookup linker arguments. Restart a process to pick up the new binary. It does not refresh the editable install's metadata, which is why `difmapy.__version__` reads the checkout's `pyproject.toml` when there is one. macOS and Linux only - no Windows support. The macOS app is built by `packaging/macos/build_app.py`, not by this script.
- Högbom CLEAN parallelizes row-wise peak searches and beam subtraction with Rayon for areas of at least 65,536 pixels. Iterations and window priority remain serial; peak ties retain first-pixel ordering. `cargo test -p difmap-core --release --test clean_parallel` checks bit-identical results; add `clean_thread_scaling -- --ignored --nocapture` for the 8192-pixel scaling benchmark.

- If pytest dies at start-up with ``numpy.dtypes has no attribute
  'StringDType'``, it is `zarr`'s auto-loaded pytest plugin against an
  older numpy, nothing to do with difmapy: run with
  ``PYTEST_DISABLE_PLUGIN_AUTOLOAD=1``.

- Python venv: `/home/marcote/.venv313` on Linux, `/Users/hawky/.venv`
  on the macOS box (both uv-managed, no pip module — use
  `uv pip install --python <venv>/bin/python3 ...`)
- Build the extension: `VIRTUAL_ENV=<venv> maturin develop --uv`
  (add `--release` for anything where speed matters — the debug build
  is ~10x slower, which shows on 4096-pixel maps)
- Rust tests: `cargo test -p difmap-core`
- On macOS (2026-12) one `pytest tests/` process segfaults in Qt
  rendering (`plots/base.py` `render`) once the plot/dashboard tests run
  after the rest - with or without local changes. Each GUI file
  (`test_plots`, `test_plot_output`, `test_dashboard`, `test_macapp`)
  passes on its own: run those separately and the rest with them
  `--ignore`d and `-k "not dashboard"`.
- Gain table: `used` says a correction was ever applied at an entry,
  `nsol` (`gains_solved()`) how many. An export `since=` a snapshot
  marks as used only `nsol > snapshot["nsol"]`, so a gscale applied to
  every integration before a self-cal does not make the times the
  self-cal had no data look solved (`flag_uncalibrated` flags them).
- Python tests: `<venv>/bin/python3 -m pytest tests/ -q`
  (plot tests self-configure offscreen Qt; the user environment sets
  `QT_QPA_PLATFORMTHEME=gtk3` which aborts without a display, so the
  tests override it)
- **Beware a stale non-editable install.** `maturin develop` leaves an
  editable install pointing at `python/`, but a plain
  `pip install .` copies the sources into site-packages, and then
  editing the repo changes nothing at the prompt. Check
  `python -c "import difmapy; print(difmapy.__file__)"` before
  believing a bug report about the Python layer.

## Documentation site

`docs/` + `zensical.toml`, built with Zensical (`pip install -r
docs/requirements.txt`, then `zensical build --clean` -> `site/`, which
is gitignored) and published to GitHub Pages by
`.github/workflows/docs.yml`.

- The reference pages (`docs/reference/*.md`) are `:::` directives:
  mkdocstrings reads the **sources** with griffe, statically. Nothing is
  imported, so the build needs no Rust toolchain - and a docstring that
  is assembled at import time (a decorator filling in a placeholder)
  shows up unassembled. Keep docstrings literal.
- griffe parses numpy-style sections: prose placed after a `Parameters`
  block is read as more parameters ("Parameter 'Returns' does not appear
  in the function signature"). Put it under `Returns`/`Notes` headings.
  A clean build prints only "No issues found".
- Zensical does not check image paths. Pages in `docs/guide/` reach the
  figures as `../images/...`.
- No MathJax is configured; write formulas as code.
- The figures in `docs/images/` are rendered from the 3C345 test data
  (`savefig` on the plot windows, `BayesGainResult.plot`). Regenerate
  them when a plot's look changes.
- To look at the built site without a browser: serve `site/` and grab
  pages with the `QWebEngineView` of `PySide6-Addons` (difmapy itself
  only installs `PySide6-Essentials`) under
  `QT_QPA_PLATFORM=offscreen` and
  `QTWEBENGINE_CHROMIUM_FLAGS="--disable-gpu --disable-gpu-compositing"`
  (without those flags the capture is blank).
- A user-facing change needs its guide page updated as well as the
  README.

## Test data

`tests/rsm07_3C345.uvfits` and `tests/rsm07_3C345.ms` are the same real
EVN observation of 3C345 (14 antennas, 4 IFs x 1 channel, full pol,
~83% flagged) in both formats. They are gitignored but the tests use
them when present and skip otherwise. Cross-format agreement is a
regression test (`tests/test_realdata.py`) — keep it exact.

Note the MS contains autocorrelations; both loaders drop them.

## Architecture invariants

- The raw visibility cube (`Observation.vis`) and its weights are never
  modified. Flags live in the separate boolean `Observation.flag` array
  (the MS FLAG column convention); weights are always >= 0, and
  weight == 0 means deleted/absent data, which stays permanently
  flagged (difmap FLAG_DEL) — `unflag` must never clear it.
- Calibration lives in `GainTable` (antenna gains) and `bcor`
  (per-baseline resoff corrections), plus the accumulated `geom`
  phase-center shift. All three are composed in
  `Stream::apply_calibration_rows`, which is the single place data
  corrections are applied. Anything that must survive re-averaging of
  edited rows (`Stream::rebuild_rows`) belongs there, not in a
  one-shot mutation of the stream.
- `uncalib` must remain a pure gain-table reset.
- The *derived* stream keeps difmap's signed-weight convention
  internally (wt < 0 = flagged) as a compact per-point display state;
  do not confuse it with the raw store's representation.
- Stream semantics (channel averaging, pol combination, weight signs)
  are exact ports of difmap's ob_select()/obpol.c — see comments in
  `crates/difmap-core/src/stream.rs`. Do not "fix" them without
  checking the difmap sources in `difmap-master/`. The one exception is
  how flagged/deleted channels enter the IF average (see "Deliberate
  deviations from difmap").
- Briggs robust weighting (`InvertPars.robust`) supersedes
  `binwid`/`errpow` when set: it reuses difmap's own UV bin array, but
  sums the natural weights per bin instead of counting points. R = -2
  reproduces difmap's uniform weighting to ~15% (the binning is
  difmap's, not a true single-cell grid) and R = +2 reproduces its
  natural weighting to <2%; the tests pin both ends.
- Map dimensions must be multiples of 4 (nx/2+1 half-plane grid, nx/4
  bin and inner-quarter arrays); powers of two are no longer required
  because rustfft/realfft take any length, but are still much faster.
- `fit_uvmodel(niter)` takes an i64: negative means "iterate to
  convergence", capped at `modelfit::MAX_ITER`. `FitResult` reports
  `niter` and `converged`.
- difmap numeric conventions: uvw stored in light-seconds (multiply by
  frequency in Hz for wavelengths); phases in radians; weights =
  1/variance with sign encoding flag state (>0 good, <0 flagged,
  ==0 deleted); model phase convention V = A·exp(+2πi(ux+vy)).
- Map pixel (ix, iy) ↔ sky: x = (ix−nx/2)·xinc east, y = (iy−ny/2)·yinc
  north; FITS output flips the x axis (RA decreases with pixel).
- User-facing units in the Python API: mas for positions/sizes,
  degrees for angles, wavelengths for uv radii - **except** `uvtaper`
  and `uvrange`, which take M-lambda as bare numbers (the user's
  choice, 2026-10-30) or strings with a unit via
  `units.parse_uvdist` ("500k", "2e7 lambda"). They are still *stored*
  in wavelengths (`_gauval`/`_gaurad`, `_uvmin`/`_uvmax`), `save()`
  writes wavelengths and `get()` reads them back as "... lambda"
  strings. A taper radius > 100 G-lambda is refused (old wavelength
  spelling). `_uvmax == 0` means no upper limit; `invert` passes
  `NO_UVMAX` then, because the core swaps (uvmin, 0) into a max cut.
  `tests/test_uvtaper.py` checks the tapered beam against a direct
  Fourier sum with Gaussian weights.

## Reference

`difmap-master/` holds the original C sources; ported algorithms map:
uvinvert.c/uvtrans.c/costran.c → grid.rs; mapclean.c/mapres.c →
clean.rs; modvis.c/besj.c → model.rs; modfit.c/lmfit.c → modelfit.rs;
slfcal.c → selfcal.rs; obutil.c/obpol.c → stream.rs; obedit.c →
edit.rs; obshift.c/resoff.c → geom.rs; clphs.c → closure.rs.

## Python-layer invariants

- `Observation._mapsize_set` records whether the user chose a map size.
  `mapplot()` calls `auto_mapsize()` (4096 pixels of
  `estimated_resolution()/10`) only when they did not; `invert()` keeps
  its 256 x 1 mas default so the test suite stays fast and
  deterministic.
- Interactive flag undo (`plots.base.EditHistory`) stores before/after
  snapshots of the FLAG column rows an edit touched, via the
  `flags_rows`/`set_flags_rows` bindings. Do not replace it with an
  inverse `edit_rows` call: that would wrongly unflag channels inside a
  block that were already flagged before the edit.
- `gscale()` reports the corrections *this call* applied, by diffing the
  gain table before and after (unsolved entries read as 1.0 before, NaN
  after), so a gscale following a selfcal is not confused by the
  calibration already in the table. `station_gains()` instead reports
  the accumulated state, with 1.0 for stations with no solution.
- Plot flag edits (box, nearest point) act only on drawn points:
  `FlagPlotBase._shown_mask` drops colour groups switched off in the
  legend (a hidden IF in vplot). `tplot` box-flags too (Shift/Ctrl+drag,
  `TPlot.box_rows`): every baseline of the stations whose row centre is
  in the box, all selected IFs, with its own `EditHistory`.
- `FlagPlotBase` subclasses supply `_collect()` returning parallel
  arrays keyed by panel quantity (`amp`, `phase`, ...), plus `wt`,
  `row`, `cif` and, for paged plots, `group` (which panel row a point
  belongs to). Flag edits are index-based and shared across panels.
- Stacked panels share one x axis: `_share_x_axis()` links them all to
  the first and strips the tick labels from every panel but the bottom
  one. pyqtgraph's link matches the *data* across panels of different
  widths, so the linked view ranges are close but not equal - do not
  assert equality on them.
- `mapplot` keeps hand-placed components in `MapPlot._placed`, drawn
  (dashed) but not in `obs.model`, because their flux is only a guess
  and anything in the model is imaged at once. `run_modelfit` adds them
  (`_commit_placed`) and restores the previous model if the fit fails;
  closing the window adds any still unfitted. `run_modelfit` refuses to
  seed a component of its own, unlike `Observation.modelfit`; it fits
  whenever something is placed or `obs.nvariable` is non-zero.
- Point plots draw with `plots.base.FastScatter`, not pyqtgraph's
  `ScatterPlotItem`: the latter builds a per-point record costing
  seconds per refresh at ~2M points (a 28-station, 16-IF VLBI run).
  Use `FastScatter` for anything that can have many points; it keeps
  `getData()` for tests.
- `cpplot` lists triangles up front but calls `closure_phases` one
  triangle at a time for the page shown; computing all triangles of a
  large array takes seconds.
- Plot presentation goes through `run_if_needed` and the mode in
  `plots.base` (`set_mode`/`get_mode`: auto/window/inline). Inline
  renders off-screen (`render`/`to_png`/`savefig`) and is the default in
  Jupyter and without a display; window mode hooks IPython's Qt loop
  instead of blocking. Every `refresh()` bumps `_revision` (wrapped in
  `PlotWindow.__init_subclass__`), which is how a notebook avoids
  showing an unchanged plot twice.
- `vplot` takes difmap's argument order: `vplot(nplot, reftel, ...)`.
- mapplot **updates its CLEAN-window ROIs in place** on refresh
  (`_sync_rois_from_obs`) and detaches an ROI's handles before removing
  it (`_retire_roi`). Rebuilding them on every refresh left cyclic
  garbage that owns child items; when Python's collector ran while
  pyqtgraph was constructing the next ROI, Qt segfaulted
  ("Garbage-collecting" in the faulthandler trace). Whether it fired
  depended on allocation counts, so it appeared out of nowhere when the
  venv's numpy changed. Do not go back to remove-all/add-all for any
  item with children or signal connections.
- mapplot shows maps as difmap does: its `rainbow` table (stops
  copied from color.c, clipped to 0..1) or its grey scale, toggled with
  `g` (difmap's `c`/`g`; `c` is CLEAN here), and levels from the
  **minimum to the maximum of the valid area** (difmap's setcmpar). The
  earlier 2-99.9 percentile cut put the top of the scale inside the
  noise on a big field with a compact source - the display then showed
  noise and hid the source. Do not go back to percentiles.
- The restored map is contoured from 3 sigma (residual `noise_stats`)
  in factors of sqrt(2), negatives dashed, toggled with `k`.
  `plots/contours.py` has its own marching squares because pyqtgraph's
  `isocurve` costs ~0.35 s per level on a 2048-pixel map whatever the
  level; ours works only on crossed cells (16 levels in 0.2 s) and
  matches it point for point, apart from pyqtgraph's built-in half
  pixel. Contours are penned light or dark for contrast against the
  colour scale at their level - a contour in the scale's own colour is
  invisible - and re-penned when the colour-bar levels change.
- Stacked panels get one fixed left-axis width (`LEFT_AXIS_WIDTH`) and
  no right axis, so amplitude and phase plot areas coincide exactly; a
  right axis on one panel only narrows it.
- mapplot opens on `MapPlot.default_view()`: `VIEW_BEAMS` (10) x the
  beam's major axis, around the phase centre or, when it lies outside,
  the brightest model component / a >= 6-sigma residual peak, clipped to
  the valid quarter (the user asked for it, 2026-11-11: the auto-sized
  map is ~400 beams wide). `refresh()` never touches the view. Its
  `reset_ranges` restores *both* axes whichever of `z`/`u` is pressed:
  with the aspect locked, pyqtgraph keeps the axis just set and fits the
  other to it, so a one-axis reset cannot bring the field back.
- mapplot's "Weighting" box (difmap uvweight / robust -2..2) has
  `NoFocus`: with keyboard focus a combo box eats the single-key
  shortcuts and changes the weighting on "c", "i", ... It re-syncs on
  every `refresh()`, so a `uvweight()` typed at the prompt shows up.
- The loaders write the same parameter text out in each docstring
  (literally, so the static API reference can read it); tests check the
  copies are identical and that
  every parameter of every loader appears in its docstring, so a new
  one must be added there.
- `ignore(station)` is a flag edit with a memory: it snapshots the FLAG
  rows of that station's baselines (as they would be with *nothing*
  ignored - see `_flags_without_ignores`, which matters for a baseline
  between two ignored stations) and flags them, and `unignore` restores
  the snapshot. Every path that edits flags calls `_reapply_ignores()`
  afterwards - `flag`, `unflag` and `EditHistory.apply` - so an unflag
  cannot resurrect an ignored station. Ignores are session state: they
  are not written by `save()` and do not survive `get()`.
- `z`, `u` and `r` are reserved in **every** plot (difmap's `Z`, `U` and
  `L`): restore the y range, restore the x range, reload. That is why
  flag undo/redo moved to Ctrl+Z/Ctrl+Shift+Z and unflag-nearest to
  `F`. A subclass adding keys must not take z/u/r, and must fall through
  to `super().keyPressEvent`. Plots expose their panels through
  `view_boxes()`, and a panel whose default view is fixed (phase, or
  fplot's floored amplitude range) reports it from `default_y_range`.
- **Never let Python garbage-collect a live plot window.**
  `plots.base` keeps a strong reference to every window it creates and
  destroys them from an `atexit` handler (`close_all_windows`). Left to
  the interpreter, a window still alive at shutdown has its wrappers
  freed first and Qt then walks `~QGraphicsScene` -> `~QGraphicsItem`
  over items whose Python halves are gone, which aborts the process
  with SIGTRAP ("zsh: trace trap" after exiting the CLI). It reproduced
  in about half of the runs of
  `printf 'mapplot(block=False)\nexit\n' | difmapy file.uvf`;
  `tests/test_plots.py` keeps a subprocess regression test, repeated,
  because of that. A *closed* window is still a live QMainWindow, so it
  stays in the registry until its deferred deletion has actually
  happened - entries are pruned by `_alive()` when the next window is
  created, not by `closeEvent`. Our handler must also be registered
  after `pyqtgraph` is imported so that it runs before Qt's own module
  shutdown (atexit is last-registered-first).
- Windows open at `PlotWindow.DEFAULT_SIZE`, clipped by
  `fit_to_screen()`; the offscreen test platform reports an 800x600
  virtual screen, so tests must compare against `fit_to_screen(...)`
  rather than the raw constant.
- `gscale` **does** apply its solutions. With `float_scale=False`
  (difmap's default) the gains are renormalised to preserve the data's
  flux scale, so the map peak barely moves and it can look like a
  no-op; that is why it reports `fit_before`/`fit_after` like `selfcal`.
- Time arguments go through `difmapy.units.parse_time` /
  `parse_interval`, which accept "30s"/"1min"/"2h" strings but leave a
  bare number in that argument's historical unit - **minutes** for
  `selfcal`'s solint (difmap's unit), seconds everywhere else. Do not
  "unify" those base units: `solint=30` means half an hour in every
  existing difmap script and test.
- `solint="scan"`/`"Nscan"` sets `SelfcalPars.nscan`, and the selfcal
  bin loop then ends each bin on a scan boundary instead of at a fixed
  duration, which is the only way to guarantee one solution per scan.
  Scan numbers come from `scans::scan_index` (difmap's rule: a gap
  bigger than the threshold starts a new scan) and are global, so every
  subarray breaks its bins in the same places. The default threshold is
  five times the median integration spacing, *not* difmap's flat hour -
  that default is for breaking plot axes and would merge a whole track
  into one "scan".
- `spectrum()` (and so `specplot`/`fplot`) averages the *raw*
  channel-resolved cube, which the stream's calibration never touches,
  so it applies the gains, baseline corrections and shift itself, per
  channel - the same composition as `Stream::apply_calibration_rows`,
  but with the channel's own frequency for the shift phase. It read the
  cube uncalibrated until 2026-09-10, which made a vector average of
  self-calibrated data meaningless. `tests/test_diagnostics.py` pins it
  against the stream's own average.
- pyqtgraph's `ColorBarItem` rounds every level to a multiple of
  `rounding` (default **1**) and refuses a narrower span, so on a map in
  Jy/beam the first drag of a handle snapped the levels to (0, 1) and
  the bar died. `MapPlot._tune_rounding()` keeps it at a thousandth of
  the displayed span, on every refresh and after every drag. The log
  colour scale is a re-positioning of the colour map's stops
  (`log_stretch`), never a transform of the pixel values: the levels and
  the bar axis must stay in Jy/beam, and residual maps have negatives.
- modelfit's `positions` (and the report's "Position (ICRS)" line) are
  absolute: `Observation._sky_position` takes the accumulated `shift`
  off the offset and deprojects it exactly (SIN direction cosines) from
  the phase centre; the errors are those of x and y (mas on the sky),
  `units.format_ra`/`format_dec` round the digits to them. The FITS
  images put CRPIX on the phase centre, wherever the shift moved it (it
  stayed at the map centre until 2026-11-11, off by the shift). They say
  `RADESYS = 'ICRS'` (the user, 2026-11-11: VLBI positions are ICRF; an
  MS says "J2000" and a UVFITS file usually nothing, meaning the same),
  `observation._frame` gives FK4/1950 for B1950 data only. Without it,
  `EQUINOX 2000` alone reads as FK5 in astropy, ~30 mas off ICRS.
- The printed modelfit report goes through `units.format_value` (error
  to two significant figures, value to the same decimal place) and
  `format_flux` (Jy, mJy or µJy, whichever puts the number in 0.1-100).
  Component headings are bold only on a terminal or in a Jupyter cell
  (`observation._bold`), so captured or redirected output has no escape
  codes. "(fixed)" comes from the component's `freepar` bits, not from
  a NaN error - a fitted parameter can have a NaN error too.
- **Return/print convention** (asked for by the user, 2026-10-30):
  every command takes `quiet=True` by default and then returns None, so
  the IPython prompt does not echo `Out[n]: {...}` under the report it
  printed; `quiet=False` returns the dict/count/observation (setters
  return `self`, so chaining needs `quiet=False`). Printing is a
  separate switch, `verbose=True`. Internal callers that want the
  value silently pass `quiet=False, verbose=False` - never `quiet=True`,
  whose meaning changed (it used to mean "print nothing"). Queries
  (`imstat`, `mapinfo`, `scans`, `spectrum`, ...) and plot commands
  always return. `Observation._done` is the one place that decides.
  vlbipy (`backends/difmap.py`) calls these and must follow the same
  convention.
- Docstrings are numpy-style with typed parameters (`name : type,
  default X`), and each paragraph is **one line**: the user wants the
  terminal to wrap them, not hard wraps at 70 columns.
- **Every plot has one look**, set by `plots.base.frame_panels`: heavy
  outer frame, no grid (the user asked to remove it), inward major and
  minor ticks on all four sides (top/right mirrored, no labels; time
  plots get a `TimeGapAxis` on top too, so the ticks line up), except
  tplot's y axis (station names, no ticks). A new plot calls it on each
  group of panels; phase axes are exactly +-180 (`padding=0`).
- `vplot` frames each baseline's panels with `plots.base.frame_panels`
  (heavy left/right axes on every panel, top on the first, bottom on
  the last); every panel then has a label-less right axis of
  `RIGHT_AXIS_WIDTH`, so the plot areas still line up. `u` ranges the
  shared x axis over the data of *every* linked panel
  (`PlotWindow.reset_ranges`, `default_x_range`; vplot: the whole
  observation): ranging on the first panel alone left a page whose
  first baseline was all flagged at pyqtgraph's empty 0..1 view.
- `tplot` colours: C0 when every baseline of the station is unflagged
  at that integration, C1 when some are flagged; a flagged baseline
  counts only if the station at its other end has data then (a station
  that is out altogether would otherwise turn every row C1).
- **Solution editing** (`flag_solutions`, corplot): `_sol_orig` is the
  gain table before the first flag and `_sol_flags` the mask; every edit
  re-derives the whole table from `_sol_orig` (`set_solution_flags`:
  amplitude interpolated in time, phase through the unit phasor; no
  remaining solution -> `bad`, i.e. the data flagged) and writes it with
  the `set_gains` binding, which re-applies calibration to the raw data.
  Any new calibration (`selfcal`, `gscale`, `uncalib`, bayes apply) calls
  `_forget_solution_flags()` first - the edits are then committed.
- **pyqtgraph's `mkQApp` forces Fusion and its own icon on every Qt 6
  app.** `ensure_app` installs difmapy's application style sheet
  (`plots/style.py`, `style.apply`) and drawn icon (`plots/icon.py`).
  The user wants the Qt dashboard to **look like the macOS app**
  (2026-12-23; before, a web page): the same four panes, segmented
  controls and right sidebar (`plots/sidebar.py`: groups of rows), with
  the groups, buttons and labels of `Views.swift` in its order and words
  - `test_all_the_commands_are_in_the_sidebar` compares the two. Inside
  the app the Qt controls (only those in the hosted plots now) keep the
  native "macos" style -
  `style.native_controls()` decides, by `$DIFMAPY_APP_BUNDLE` (set by
  the SwiftUI app) or `$DIFMAPY_STYLE`. In native mode never style
  QPushButton/QLineEdit/QTabBar, nor *any* rule matching a QScrollArea
  (Qt then draws its scroll bars non-natively, with arrows); the window
  is one surface, `palette(base)` in the sheet (not an app palette, which
  would stop dark mode following the system). Light and dark follow `styleHints().colorSchemeChanged` (connected once in
  `apply`) - not a palette-change event handler, which re-fires on the
  palette the sheet itself sets.
- **The plots' colours follow the appearance** (the user, 2026-12-23:
  dark background and white fonts in dark mode, the window's own
  background in light mode): only through `style.plot_colors()` - as
  `self._colors` in a `PlotWindow`, whose canvas is `self._canvas()` -
  and `gradient_colors`, never a literal colour that depends on the
  background. `recolor()` switches an open plot without touching its
  view, colour range or `_revision`; one that keeps its panels across a
  `refresh` recolours them in `_redraw`. Image files and notebooks are
  drawn on white inside `_on_paper()`.
- **In the macOS app Python's garbage collector runs on the main thread
  only** (`Session.start`, pyqtgraph's `GarbageCollector`): set off on
  the worker thread it destroyed discarded plot items there, and Qt
  crashed later in `activateTimers`.
- **Both graphical interfaces run `difmapy/commands.py`** (2026-12-23):
  the fields as text in, `UserError` for a refusal, the method, and what
  it prints; also `SAVERS`, `fields()` (the imaging setup as text) and
  the `Tee`. A new control goes there first, then into the dashboard's
  sidebar and the SwiftUI inspector (`macapp.OBS_COMMANDS`).
- **Lines that only run on a Mac are not covered by the suite here**:
  `for k in QStyleFactory` (a linter's rewrite of `.keys()`, 2026-12-23)
  stopped the app at its start and passed every test.
  `test_the_whole_session_as_the_mac_runs_it` now runs `macapp` in a
  process that takes itself to be the app; a new Mac-only branch in the
  Python belongs under it. The Swift can only be type-checked on Linux.
- **`input()` in the Python tab** (`Console.read_line`: help(), %debug,
  y/n questions) waits in a nested `QEventLoop` with the window live.
  The console must not be stored in its `Shell` (bound method and all):
  in a reference cycle it is freed by whichever thread the garbage
  collector runs in, and a QWidget freed off the GUI thread crashes.
- **The Terminal command** (`app_main`): the app asks when there is no
  link to it yet, and remembers only a "no", per app path; not from a
  read-only volume (disk image, App Translocation). `--dev` builds have
  the command too.
- **Plots know when they are out of date**: `PlotWindow.outdated()`
  compares `_state()` - the core's `revision`, which every binding that
  changes the data or the model bumps (`CoreObservation::changed`); for
  the map also `Observation._IMAGING`, the windows and `_images` - with
  what was drawn. The dashboard reloads those (`sync`) after every
  action, every cell of the Python tab, and twice a second, which is how
  it follows the prompt. A new `&mut self` binding must bump `revision`;
  something new a plot depends on goes into its `_state()`. Do not go
  back to lists of which command reloads which panel.
- **The Python tab** uses the running IPython when the dashboard was
  opened with that shell's own namespace (the `difmapy` prompt), else an
  `InteractiveShell` of its own on `cli.make_namespace`. While a cell
  runs `get_ipython()` must find it (`_hosted`): `__IPYTHON__` is set
  then, and astropy, imported for the first time in a cell, dies on
  None. It is not left registered, or IPython could not be started
  later. `run_if_needed` never enters `exec()` inside a running event
  loop, or a plot command would keep its cell from ending.
- **Printing must never fail a computation.** The stdout tee
  writes to the Output tab first and escapes what the real stream cannot
  encode: an ASCII stdout (app from Finder; the isolated embedded Python
  had no UTF-8 mode until the app's bridge set it) made a modelfit report's
  "±" raise UnicodeEncodeError, a ValueError, which mapplot's fit took
  for a failed fit and undid.
- **Never use the static QFileDialog helpers** (`getOpenFileName` ...).
  They run a nested modal loop, and under IPython's Qt input hook on
  macOS the native panel is closed the moment the hook exits its loop
  for terminal input (reproduced: closed after 0.67 s). Open a
  `QFileDialog` with `.open()` and connect `fileSelected`; keep the
  native dialog (the user wants it).
- The window glass background is **off by default** (the user asked for
  an opaque window, 2026-10-30); `$DIFMAPY_GLASS=1|glass|material` turns
  it on. It is `_glass.dylib` (`packaging/macos/glass.m`,
  built by `build_native.py` and the app build), loaded by ctypes in
  `plots/macglass.py` - no PyObjC. It needs WA_TranslucentBackground set
  before the native window exists. It is for Qt windows from the
  Terminal; the macOS app has no use for it.
- `packaging/macos/build_app.py` makes `dist/difmapy.app` + DMG: a copy
  of the standalone CPython with deps installed via `uv pip --target`
  resolved by the bundled interpreter (casatools has macOS 15+ wheels
  only), PySide6-Essentials (not PySide6: the add-ons are ~1 GB),
  difmapy copied in with a minimal dist-info. `--selftest` runs it;
  `--dev` makes `dist/difmapy-dev.app` on the current venv in seconds
  (`Contents/Resources/python-dev.json` names that Python).
  `DIFMAPY_APP_SELFTEST=<s> DIFMAPY_APP_SNAPSHOT=<png>` prints what the
  app found, saves what it draws (plots included) and quits; a file
  given on the command line is loaded first.
- **The macOS app is SwiftUI** (the user asked for fully native windows,
  2026-11-11): `packaging/macos/app/*.swift` (window, toolbar, menus,
  inspector Form of commands, four panes - three plots and an
  NSTextView output, bottom right, as the user asked -
  NSOpenPanel/NSSavePanel, Settings) plus `pybridge.c`, which embeds Python (isolated config,
  UTF-8 mode, unbuffered stdio) and exposes `dpy_call(name, json)` ->
  `difmapy.macapp.dispatch`. Only the plots and the Python session stay
  Qt, hosted in the panes. Load-bearing details:
  - Qt is a **guest**: `ensure_app(plugin=True)` sets
    `AA_PluginApplication` (Qt leaves the menu bar and the app delegate
    alone; its events arrive through the app's run loop, no `exec()`)
    and creates the QApplication itself - `pg.mkQApp` would put
    pyqtgraph's icon on the Dock tile.
  - Each pane is a dashboard `_PlotPanel` (tab bar hidden; the SwiftUI
    segmented control calls `select`) in Qt's **embedded** mode: the
    panel stays a top-level Qt window, `attach` returns its NSView
    (`winId()`), Swift adds that as a subview of the pane's
    `QtContainerView` and only *then* calls `show`. **The panel must be
    a `Qt.SubWindow`** (set in `Session._panel` before `winId()`; Qt
    Widgets makes a parentless one SubWindow | Window, still a top
    level): from Qt 6.12, `QCocoaWindow::recreateWindowIfNeeded` puts
    the view of any other parentless top level back into an NSWindow
    of its own on every `show()`, so each plot came up in a separate
    window and the panes stayed blank. 6.11 still honoured the view's
    foreign window, so the dev app (venv Qt) looked right while the
    bundled app (Qt 6.12 resolved at build time) did not - check the
    app build, not only `--dev`. A sub-window gets no NSWindow in
    either version. The container keeps Qt's view at its bounds
    (autoresizing + `layout`), and Qt follows the frame. **Never parent
    the panel to `QWindow.fromWinId(pane view)`** (the first version
    did): QNSView sends every key to `topLevelWindow`, which for a
    widget window walks up its QWindow parents to the foreign window -
    no widgets there, so no plot key worked, and the focus/active
    window was the foreign one (checked with a synthetic NSEvent
    keyDown through a plain NSWindow via ctypes/libobjc: foreign
    parent, no keys; embedded, keys and `activeWindow()` right -
    repeated for the SubWindow panel on Qt 6.11 and 6.12; Qt activates
    the panel only if the NSWindow is key when the view becomes first
    responder, so such a script must activate its NSApp first).
    `detach` (hide, then Swift removes the view) must run before
    SwiftUI drops the NSView (`dismantleNSView`); at quit Swift detaches
    every live container, then calls `shutdown`.
  - The inspector's command order is Data, Self-calibration, Gain scale
    (Bayes is a switch in it: `gscale(bayes=True, models=...)`, with
    the same `float_scale`), Flagging, Imaging -
    the Qt dashboard's calibration row is likewise Selfcal | Gscale |
    Smart flag (the user's request, 2026-11-11). **Float scale is off**
    by default in both, as `gscale`'s own default (the user, 2026-11-11):
    with a model made from the same data, a floating scale lets missing
    flux pull the data down. No status text or
    Reload button in the toolbar (asked for); a running command shows a
    spinner beside its button (`Session.busyCommand`).
  - `macapp.WORKER_COMMANDS` (load, calibrate, save, the Terminal
    command) run on a GCD worker so the window stays live and must
    never touch Qt; `dispatch` refuses any other command off the main
    thread. The app brackets each with `begin` (plots disabled) and
    `finish` (new observation adopted, plots reloaded, state returned).
  - The Python session (`plots/console.py`, pane name `"python"`) is
    hosted exactly like the plots: one implementation for both
    interfaces, with the keys, history and completion the tests can
    type into. It runs cells on the **main thread**, not the worker:
    a cell may make plots (matplotlib too), which Qt allows nowhere
    else. The price is a window that waits, and no way to stop a cell
    (`processEvents` excludes user input there, or a click on a
    SwiftUI button would start a command inside the cell).
  - **One pane in the whole window**: `Session.expandedPane`; the four
    panes stay in place (invisible) under a second view of that pane,
    so the split sizes survive. A pane then has two `QtContainerView`s
    and one Qt view: the `active` one has it. SwiftUI does not say in
    which order it updates them, so `detach` lets go only of a view
    that is still its own (`superview === self`) - otherwise the plots
    would be hidden again right after the other container took them.
  - Without a Mac, `swiftc -typecheck` on Linux with stand-in modules
    for AppKit and SwiftUI (only the declarations used) catches typing
    errors; it says nothing about behaviour.
  - Python talks back through a C function pointer handed to
    `macapp.connect`: `output` (a tee of stdout and stderr) and
    `changed` (a hosted plot edited the data); Swift hops to the main
    queue, never `main.sync` (the worker may hold the GIL).
  - `NSTreatUnknownArgumentsAsOpen` is false: otherwise a file named
    on the command line makes it an "open document" launch and SwiftUI
    shows no window. It must be **registered** (`register(defaults:)`),
    never stored: saved in the app's preferences it stops NSOpenPanel
    from appearing at all ("listener 'com.apple.view-bridge': Connection
    interrupted", the panel service is out of process) - which shipped
    once, so the app also deletes a stored copy at launch. Files from
    the Finder go through `application(_:open:)`, which brings the
    `Window` scene up with an `openWindow` action captured in the
    Commands.
  - Give the inspector a header over its Form (`PaneHeader`): a Form at
    the top of the inspector scrolls under the toolbar, and a
    `DIFMAPY_APP_SNAPSHOT` of it is solid black (the glass is drawn by
    the window server). No screen capture is possible from the agent's
    terminal, so the snapshot is the only check of the look.
- `selfcal` reports difmap's `moddif` fit before and after the solution,
  and the residual-map statistics too when a map already exists. The
  extra invert that costs is the one the next `clean` would have done,
  since self-cal invalidates the map anyway.

## Deliberate deviations from difmap

- `load()`/`observe()` selects Stokes I on load; difmap's `observe`
  selects nothing. `stokes=None` restores the old behaviour, and the
  CLI's `--stokes none` goes through the same path.
- The channel average that forms each stream IF (`stream.rs`
  `average_row`) is over the *unflagged* channels only (the user's
  request, 2026-11-10): the IF is good while any selected channel is,
  flagged (mean of the flagged channels, negative weight) only when all
  channels with data are, deleted only when none has data. difmap's
  ob_select flags the IF on one flagged channel and deletes it on one
  deleted channel. `tests/synthetic.rs::flagged_channels_average` pins it.
- `select("I")` uses difmap's permissive `pi` combination
  (`PolOp::PseudoI`), not strict (RR+LL)/2: a visibility survives when
  only one parallel hand is usable. `Stokes::PI` is a legacy alias and
  is canonicalised to `I` in `Stream::select`, so headers and FITS
  output report Stokes I. Q/U/V stay strict.
- Weighting defaults are difmap's, but the map-area, flag-storage and
  write-path differences are listed in the README.

## CASA calibration tables

`python/difmapy/io/caltable.py` writes a NewCalTable ("G Jones") from
the accumulated gains. Hard-won details, all of them load-bearing:

- CASA identifies a caltable by the table **info** (`type='Calibration'`,
  `subType='G Jones'`), not by keywords. Without it applycal reports
  `type found = ""`.
- The conformance check also requires `QuantumUnits=['s']` on TIME and
  INTERVAL, and TIME carries `MEASINFO` (UTC epoch).
- `ANTENNA2 = -1` marks an antenna-based table. `CPARAM` etc. are
  `[ncorr, nchan, nrow]`; `WEIGHT` is left unwritten, as in CASA's own
  tables.
- Subtables (ANTENNA/FIELD/OBSERVATION/SPECTRAL_WINDOW/HISTORY) are deep
  copies of the MS's.
- **Convention**: difmapy multiplies data by corrections, CASA divides by
  gains, so `CPARAM = 1/(amp·exp(i·phs))`. The test suite verifies this
  by running CASA's applycal and comparing CORRECTED_DATA with
  difmapy's own corrected cube - do not "simplify" the reciprocal away.
- When comparing against CASA output, exclude flagged samples: this
  file has flagged junk at |V| ~ 2000 where float32 rounding dwarfs
  physical tolerances.

## AIPS SN tables (TASAV)

`python/difmapy/io/aips.py` writes an SN table inside a TASAV FITS file;
`savecaltable(outformat=...)` picks CASA/AIPS/both, defaulting to the
loaded file's native format. Established against AIPS 31DEC24 itself:

- **Convention**: AIPS multiplies the data by `conj(g_p)·g_q`, difmapy
  by `c_p·conj(c_q)`, so `SN = conj(c)` - same amplitude, phase negated.
  Not the reciprocal (that is CASA). `tests/test_aips_sntable.py` runs
  FITLD/TACOP/SPLIT(DOCAL 1)/FITTP in AIPS and compares with difmapy's
  corrected cube; it needs `/opt/aips/LOGIN.SH` (or
  `$DIFMAPY_AIPS_LOGIN`) and empties AIPS user 7301's catalog.
- The layout copies what AIPS's own CALIB -> TASAV -> FITTP writes: one
  all-zero dummy group whose data axes match the target UV file, then
  FQ, AN, SN (REVISION 11, with the DISP/DDISP columns).
- SN antennas are AIPS station numbers and times are days from the
  target file's reference date (AN `RDATE`), so both come from a UVFITS
  file (`uvfits=`, default the one loaded) matched by name. UVFITS
  loading therefore keeps the NOSTA numbers.
- Driving AIPS from a script: `aips notv < cmds`, first line the user
  number, POPS lines short (a long line fails with "LINE SIZE"), file
  names in upper case (AIPS upper-cases what it writes), and it exits
  through signal 11 after `kleenex` - judge success from the log.

Calibration provenance lives in `core._cal_origin` (format, path, spw
ids, field, AIPS antenna numbers, and for an MS the DATA_DESC, ANTENNA
and ARRAY ids). Unlike `_ms_origin`, which maps rows and so is dropped
by averaging, it survives `uvaver`/`chanaver`/`copy`, which is why
averaged data can still export tables.

## Averaged data and Measurement Sets

- `save()` on averaged MS data writes a *new* MS (`save_averaged_ms`):
  the main-table structure is copied with `norows=True` - which empties
  the subtables too, so each is then copied over in full - and the rows
  are rebuilt from the observation. Scan/observation/state/feed ids come
  from the source row nearest in time. Write each column in one
  `putcol` when all IFs have the same channel count: going through
  per-window `query` views took 24 s instead of 1 s on em163 (the
  `by_window` path remains for unequal channel counts, and a test
  checks both give the same MS).
- `DATA` gets the averaged data without the session's calibration (a
  copy with `uncalib` + `clroff`), `CORRECTED_DATA` the calibrated.
  Rows with no data in any IF are not written, so the reloaded MS can
  have fewer rows than the session.
- The averages are made in the core (`difmap-core/src/average.rs`,
  2026-12-23), row by row as they are calibrated, with no temporary the
  size of the data. `CoreObservation.uvaver`/`chanaver` return the new
  core and where each row or channel went, which
  `Observation._trace_averaging` composes into `_ms_avg_origin`. `save_flags` uses it to OR a flagged averaged
  sample onto every MS sample behind it. It never unflags: an average
  cannot say which inputs were good.
- `save()` also writes the caltable (native format, once any gain is
  `used`), the flag table (once flags were added) and the restored
  image (once there is a model); each of `ms`/`caltable`/`flags`/`image`
  is None (when applicable) / False / True.

## Flag tables (`wflags`)

`io/flags.py::flag_entries` turns the flags *added since load*
(`Observation._flags_at_load` is the reference; it is shared, not
copied, by `copy()`) into selections, written as an AIPS FG table
(`io/aips.py::save_fgtable`, same TASAV frame as the SN table) or a
CASA flag-command list. Both are verified in the packages themselves.

- Samples already flagged in the file, or with no data, are "don't
  care". Without that, each baseline's time run breaks wherever the
  file's own flags do and nothing merges.
- Stations are detected first, per integration and IF ("everything of
  this station that could be flagged, is"), counting against *all* new
  flags - not what earlier stations left - or a baseline between two
  flagged stations stops the second from being recognised.
- Time ranges of averaged data are the whole bin (`_aver_time`), not
  timestamp +- integration/2: the averaged time is a weighted mean and
  the summed integration time need not reach the bin's edge samples.
  Channels map back through `_chan_origin`.
- FG columns/values are those AIPS's own UVFLG writes (SOURCE 0,
  FREQ ID -1, ANTS sorted with 0 = any, CHANS (1,0) = all, TIME RANGE
  float32 days - rounded outwards with nextafter).
- `ignore()`d stations are not exported; un-flagging cannot be.

## Bayesian gain calibration

`gscale(bayes=True)` (there is no `bayes_gscale` any more: merged into
`gscale` at the user's request, 2026-11-11; the engine is the private
`bayescal._run`, and its options are refused without `bayes=True`)
runs one job per (source model, station left
out), each on `Observation.copy()` (a Rust clone), in threads - the
heavy bindings release the GIL, and the result must not depend on the
number of workers (a test pins it). Things that look odd but are meant:

- The per-station estimate is the *leave-own-out* gscale; its variance
  adds the jackknife over the other exclusions, a floor, and
  `(loo - full)^2 / 4`. That last term is what stops a station with
  unique uv coverage (T6 on the 3C345 data: x1.9 when left out) from
  being "corrected" by an extrapolated model.
- Model evidence is BIC on the full-array runs with chi-squared
  rescaled by the best model's reduced chi-squared; CLEAN counts three
  parameters per distinct component position.
- What is applied is `P(needed) * posterior mean` in log amplitude, so
  on noiseless test data the applied value is the gscale value times
  `tau^2/(tau^2 + sigma^2)`, not the gscale value itself.
- Everything is per (IF, station) when `per_if=True`, and the report
  must show it that way: a station-level median hid opposite
  corrections in two IFs (x0.76 and x1.25 read as "x0.98"). Medians over
  IFs exist in `station_table()` only for sorting; the summary, the
  findings and the figure go per IF.
- The figure (`bayesplot.py`) is matplotlib, not pyqtgraph, and is drawn
  inside an `rc_context` that turns `text.usetex` off: with LaTeX on,
  every "%" in a label starts a comment and truncates it.

## Lessons from the vlbipy AI mode (EB104G, 2026-10-30)

vlbipy's AI mode (`vlbipy.ai`, see vlbipy's `docs/usage/ai.md`) reduced the EVN experiment EB104G end to end and
traced every residual amplitude problem of the calibrated calibrators to its cause. What it means for difmapy:

- **difmap gains are per station, not per hand.** `selfcal`/`gscale` (Bayesian or not) solve one gain for RR and
  LL together (Stokes I), so an RCP/LCP amplitude offset (EB104G after the a-priori calibration: UR -12%, O8
  -6%, SR -5%, from a wrong DPFU/Tsys of one receptor) is invisible to them and survives every self-cal round.
  It has to be corrected before the data reach difmapy (vlbipy levels the hands in its scalar bandpass,
  `level_hands`). Do not "fix" difmapy to solve per hand: the model is Stokes I.
- **`gscale(bayes=True, per_if=True)` on a weak station is noise.** T6 on a fringe finder with 5 scans got 5.3-7.6
  across 8 IFs; carried to every field, that is up to 18% subband steps. When the subbands are levelled
  upstream at high SNR (vlbipy's scalar bandpass), call it with `per_if=False` (vlbipy's default since this
  date, `[selfcal].bayes_per_if`).
- **"As calibrated" means small, not zero.** The Bayesian `gscale` once applied nothing under the "as calibrated"
  hypothesis, only P(off) x the estimate: with `prior_sigma = 0.1` and `outlier_sigma = 1` the "off" hypothesis
  only wins past x1.24 even for a perfect measurement, so a 15-25% offset measured to 1-2% kept 10-13% of its error
  (a GG087A injection: DA, KN, PI 14-23% off, applied x1.02-1.08). Each hypothesis now shrinks the estimate by its
  own prior, so a well-measured offset is corrected whichever wins and a noisy one within `prior_sigma` is still
  left alone. Do not go back to a zero correction under "as calibrated".
- **`set_gains` does not mark entries solved.** `gscale` measures what it did as after/before, so `before` must be
  the table's own amplitudes; reading unsolved entries as unity made a gscale after `set_gains` report (and the
  Bayesian one multiply on) the table's total again.
- **`selfcal(amp=True)` with the default `float_scale=False` breaks on one far-off station.** The scale is held
  by the *mean* gain of each IF (`norm_cors`), the same flaw the Bayesian `gscale` works around (median norm) for the plain one: on EB104G
  T6 asked for x2.8 (up to x12.7) and pulled every other station to x0.65-0.8 - the weighted chi-squared went up
  60x, at any solint, amp-only or amp+phase. With `float_scale=True` the same solve lowers it by 46%. Anything that
  solves time-dependent amplitudes and normalises per station afterwards should float the scale.
- **The Bayesian `gscale` is constant in time.** A station whose sensitivity changes during the run (EB104G: T6 fell x4
  on both calibrators, JB +-30% with 9-11% scan-to-scan jumps, both with nominal Tsys) keeps that time
  dependence. vlbipy now follows it with `selfcal(amp=True, phase=False, solint="scan")` against the converged
  model, accepted when the fit improves by 1%, reduced to one curve per station (median over IFs) divided by its
  median over time, and written through `savecaltable(..., solutions=sol)` with
  `sol = io.solutions.from_gain_table(obs, since=snapshot)` - so the Bayesian level stays and only the shape is
  added (`vlbipy.backends.difmap.time_amplitude_selfcal`).
- SFXC channels are correlated (adjacent-channel noise correlation 0.50, windowed FFT): a noise estimate from
  channel-to-channel differences is ~3x too small in variance, and a channel average is sqrt(2) noisier than
  `sigma / sqrt(nchan)`. Anything in difmapy that estimates noise across channels of unaveraged SFXC data must
  account for it (difmapy averages channels per IF on load, so its weights are not affected).

## Known behaviour worth remembering

- **Only the inner quarter of a map is meaningful.** Outside it the
  gridding correction (dividing by the kernel's transform) grows
  without bound, so a dirty beam can exceed 1.0 there. difmap defines
  `maparea` the same way; `clean` and `map_stats` honour it, and the
  Python API exposes `valid_slice`/`valid()`/`peak_offset()`. Never
  `argmax` a whole map in tests or examples.
- **Weighting defaults are difmap's** (`invdef`: uvbin=2, errpow=0,
  i.e. uniform weighting ignoring the data weights). Tests that assert
  weighting-dependent numbers (beam size, peak flux) must set the
  weighting explicitly.
- Time-averaging real data smears emission far from the phase centre:
  240 s bins on the 3C345 file lose ~30% of the cleaned flux. Use
  coherence/weight-budget invariants in tests, not flux preservation.
- `uvaver` must give every baseline in a bin *exactly* the same
  timestamp; the core identifies integrations by equal times, so
  per-baseline float noise would split each baseline into its own
  integration and quietly break per-integration self-cal.
- `SelfcalResult.nbins` counts solution bins per (subarray, IF), not
  per integration.
- With a finite `solint`, self-cal does **not** apply a bin's solution
  as a step: `apply_solns` (a port of the same function in slfcal.c)
  smooths and interpolates the bins onto the integration grid with a
  Gaussian of `sigma = 0.37478125 * solint` minutes, truncated at
  2.5 sigma, weighting each bin by the area under that Gaussian inside
  its [begut, endut] times the solution's own weight. That is why
  difmap's corplot shows a smooth evolution, and the give-away that it
  is working is that the corrections vary *within* a bin
  (`tests/test_calibration_paths.py` pins that). `solint=0` (per
  integration) and `doone`/`gscale` skip it, as in difmap, and so does
  scan binning (`nscan > 0`): one solution per scan is a step by
  construction, and blending across a slew gap would undo the point of
  it.
- A gap in a station's data wider than the 2.5-sigma reach leaves
  integrations with *no* solution: their gain-table entries read
  1.0 / 0 deg and `gains_used()` is false. Plots must mask on
  `gains_used()`, not just on the `bad` flag - drawing those entries
  made an interpolated, perfectly smooth run of corrections look like
  it jumped to unity and back, which is what `corplot` did until
  2026-09-11.
- An identically zero visibility counts as deleted (difmap behaviour),
  which bites when constructing test data: if RR == LL then V == 0 and
  the sample is reported deleted rather than flagged.
- The CLI (`difmapy.cli`) binds observation methods into the IPython
  namespace, and prints its banner itself because IPython's
  `display_banner=False` also suppresses `banner1`. `--batch` runs
  `-c` code without a prompt, which is how the CLI is tested.
- `modelfit` is a local optimizer (as in difmap): it converges to the
  truth from a reasonable starting guess but can settle in a local
  minimum (often at the `ratio -> 0` limit) from a far-off start. This
  is expected, not a bug.
- There is no user-visible tentative model and no `keep`: every
  binding that adds or fits components (`add_component`, `clean`,
  `modelfit`) merges `ob.newmod` into `ob.model` before it returns, so
  `newmod` is only ever non-empty inside `modelfit`. Do not reintroduce
  a step to establish the model (removed 2026-09-14 at the user's
  request).
- `modelfit` partitions the model first (`partition_variable_model`,
  difmap's obvarmod): components with no free parameter stay in the
  stream model so the fit sees the residuals after them, components
  with one are moved to `newmod` and fitted, then merged back. Do not
  "simplify" it away - dropping the fixed components from the fit (what
  the port did until 2026-09-10) makes the fit absorb their flux a
  second time, and merging the result then doubles it.
  `ncomp` in the result counts the components actually fitted;
  `total_ncomp` the whole model.
- On the real 3C345 data the map peak lies outside the inner quarter at
  1024 x 1 mas, so `imstat` (which only scans the cleanable inner
  quarter) reports a different peak from `np.argmax(obs.dmap)`.
- `tplot` has labelled its y axis with antenna names since b8919f7;
  a report of numbers there means a stale install, not a bug.
- `selfcal`/`gscale` against an empty model produce NaN gains and
  poison the stream.
- CASA writes correlations as RR, RL, LR, LL, which is not a regular
  FITS STOKES axis; `save_uvfits` reorders them (see the test in
  `tests/test_realdata.py`).
- `PlotWindow._repr_png_` returns None outside a Jupyter kernel. Recent
  IPython (`IPython.core.kitty`) renders image/png in the *terminal*
  when it detects kitty-graphics support (iTerm2, kitty, WezTerm), so
  every plot returned at the difmapy prompt also dumped a picture under
  it. `IPYTHON_KITTY_GRAPHICS=0` turns that IPython feature off globally.

## Smart outlier flagging (`outliers.py`, `smartflag.py`, 2026-11-11)

- `outliers.find_outliers(VisGrid, OutlierSettings)` is shared with vlbipy (`vlbipy flag smart-outliers`,
  `solvers/smart_outliers.py`, which bins the MS into the grid). numpy, with the medians in the core (`difmap-core/src/medians.rs`; they were
  optional numba kernels beside a numpy version until 2026-12-23, with identical flags).
- Model per series (baseline x IF x channel block x hand): a bin against the median of linear estimators from the
  other bins of its scan (amplitude from their plain median, so slews stand out, phase from the drift); a scan
  level against a robust local-linear trend of the *other* scans (tricube, `trend_minutes`, leverage-normalised).
  Excluding the cell under test from its own reference is essential: with 5-10 bins a self-inclusive median
  under-estimates the noise and flags pure noise by the percent.
- Antenna statistic: medians over its baselines of the amplitude and sign-turned phase parts x `sqrt(2n/pi)`,
  blamed beyond `antenna_sigma` (5: ~1 false seed per million antenna cells, so the refits converge); greedy, a
  blamed antenna's baselines leave its partners' statistics. Growth by hysteresis (`edge_sigma`), so a strong
  fault also takes about one bin either side.
- Each departure is split along the reference (the projection: unbiased and Gaussian at any SNR) and across it,
  and EACH PART HAS ITS OWN robust noise (`_parts`, `_bin_noise`, two spreads in `_local_trend`): raw or
  phase-referenced phases scatter more than their amplitudes (atmosphere), and one shared noise let that hide
  3/4 of a 20% amplitude drop. So raw data are tested on the complex values too (vlbipy's precal pass).
  `use_phases=False` (phases that cannot be followed even within a scan; vlbipy's target pass by default, an
  amplitude panel here): the radial part is `|V| - |M|` and the noise its MAD; results unchanged bit for bit.
  Checks and numbers: vlbipy `docs/smart_outliers_appendix.md`.
- `floor` (5%), `phase_floor` (10 deg), `scan_floor` (20%) keep bright sources' residual calibration errors out;
  noise-free data (noise 0) are judged by the floors alone.
- `Observation.smartflag()` (dashboard: Smart flag) searches the whole stream as one grid (one bin per
  integration, scans from gaps) and applies the result with `smartflag.apply_ops` - no undo history, like `flag`.
  Its results are bit for bit those of the search before selections existed.
- GUI: `_VisPlot` (radplot/vplot/projplot) Shift+S arms `SelectViewBox.armed`; the next drag (any modifier) goes
  to `smartflag.smart_flag_ops` with the box as `VisGrid.selected`; one `EditHistory.apply`, so one undo.
  The user's rule (2026-11-11): **everything in the box is an outlier and is flagged**; the flagger only decides
  which antenna is behind it. An earlier version let the box merely seed a normal search, and on real data it
  usually reported "no outlier among the selected points". Selected cells are treated as flagged in `_scores` (out
  of every reference, level and noise: their own scores, against a scan-median fallback, were unreliable and
  once blamed the wrong end of a baseline), and `_blame(known=...)` counts each as a departure without bound on
  the side the antenna's other baselines lean to - so the other baselines decide between the two ends, and an
  antenna with most baselines selected is blamed outright. Only antennas of a still-unexplained selected baseline
  may be blamed, at `outliers.selection_sigma` (from `antenna_sigma` for a box over everything down to `sigma`
  for a small one, at the same expected number of false blames); growth uses the unselected baselines only.
  Selected cells left unexplained become baseline flags at the end. Tests: `test_smartflag.py` (source at the
  phase centre: the default 4.7 mas offset turns the phases so fast that the noise-free file scores 2-3.6 sigma
  on clean baselines) and the selection tests on noisy grids in `test_outliers.py`.

## Measurement Set tables (2026-12-19)

- `io/tables.py` decides who reads and writes the tables: what was given to `tables.use()` (vlbipy's dask-ms backend gives
  its native tool), else casatools, else vlbipy's native tool. `io/ms.py` and `io/caltable.py` never import casatools.
- Beyond casatools' `table`, a tool may have `rows_first` (on a query), `getrows`, `putrows`, `new_like` and
  `parallel_reads`; each is used when present, with the casatools calls as the other branch. Both branches must write
  the same files: `tests/test_native_tables.py` compares every column, for an MS and a Multi-MS.
- `save_ms`: a CORRECTED_DATA it adds starts as a copy of DATA. Rows difmapy does not load (autocorrelations, other
  fields) were undefined before, and CASA could not read the column at all.
