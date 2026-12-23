# The dashboard

```python
obs.dashboard()          # every view of the session in one window
difmapy.dashboard()      # the same, empty: open a file in it
```

At the `difmapy` prompt it is `dashboard()`, and `difmapy --dashboard
file.ms` opens it straight away.

The window holds four panels, with all the commands and their options in
a sidebar at the right, as in the macOS app:

| part | shows |
| --- | --- |
| top left | `vplot`, `tplot` and `possm`, one tab each |
| top right | `radplot`, `projplot` and `corplot`, one tab each |
| bottom left | `mapplot` |
| bottom right | what the session prints (**Output**), or a **Python** session |
| sidebar | the **commands**: data, self-calibration, gain scale, flagging, imaging, map size |
| bar at the top | **Open** (++ctrl+o++), reload all the plots (++ctrl+r++), **Save**, and the button that hides the sidebar |

A file, or the folder of a Measurement Set, can also be dropped on the
window.

The plots are the ordinary interactive ones, embedded: click into one
and its keys, mouse flagging and status line work as in its own window
(++h++ there lists them; ++q++ does not close an embedded plot).

The button at the right of a panel's tabs gives that panel the whole
window, whichever of its tabs is shown; the same button gives the window
back, with all four panels at the sizes they had. ++f11++ does the same for
the panel in use, and ++esc++ goes back; ++ctrl+alt+1++ to ++ctrl+alt+4++
pick the panel. The sidebar steps aside meanwhile (its button still brings
it), and the panels out of sight are not drawn, and catch up when they
return.

## The panels follow each other

Whatever changes the data or the model in one panel - a flag edit in
`vplot` or `radplot`, a CLEAN (++c++) or a fit (++f++) in the map -
reloads the plots on show in the others, as ++r++ would in each. A plot
in a tab that is not shown is reloaded when its tab is next opened, so
the cost is only paid for what is on the screen. The buttons do the same,
and so do commands typed in the Python tab or at the prompt the dashboard
was opened from: every plot knows what it was drawn from, and only those
out of date are drawn again (a new map size reloads the map alone).
The reload button (++ctrl+r++, or ++r++ on the dashboard itself) reloads
everything regardless.

## The commands

| group | does |
| --- | --- |
| **Data** | **Choose...** opens the platform's own dialog for the file, a UVFITS file or a Measurement Set (entering the MS folder picks it, as does its `table.dat`), or its path can be typed; **Load** loads it and rebuilds every plot. The averages are optional, as `load(timeavg=, freqavg=)` takes them: a time with a unit (`10s`, `2min`), and a channel count or `all`. At the prompt the new data becomes `obs`. Below, a line on the data and one on the model there is |
| **Self-calibration** | `selfcal` with phase and/or amplitude (phase by default), at the solution interval typed: minutes as a bare number, a string with a unit (`30s`), `scan`, or empty for one solution per integration. With **Converge with modelfit** (on by default) it alternates with `modelfit` until the fit stops improving, as `selfcal(converge=True)`; a model of CLEAN components alone has nothing to fit, and gets one selfcal round |
| **Gain scale** | `gscale`, with a **Float scale** or not (off by default, as the command's own default: only for a model whose flux density you trust more than the a-priori calibration). With **Bayes** on (off by default) it runs `gscale(bayes=True)` instead, over the source models chosen under it: CLEAN, and one, two or three Gaussians (the Gaussians by default) |
| **Flagging** | [`smartflag`](flagging.md#smart-flagging) over all the data: testing the phases too unless **Test phases** is off, at the antenna sigma typed (5 when empty). A box in a plot after ++shift+s++ does the same for a selection |
| **Imaging** | `uvrange` between min and max (an empty max is no limit), and `uvtaper` with value and radius (an empty value is no taper); each re-images |
| **Map size** | [`mapsize`](imaging.md#map-size-and-cell): the pixels a side (`2048`, or `2048x1024`), a multiple of four, and their size in mas, and re-image. An empty field is chosen from the data: 4096 pixels, a tenth of the resolution each. It prints the field that gives, and warns of pixels too large for the beam or for the longest baselines |

UV distances are in M-lambda, or a number with a unit (`500k`). Enter in
a field applies its row too. The fields always show what is in effect,
also when it was set in the map panel or typed as a command.

Selfcal and Gscale (Bayes or not) cannot be used before there is a model -
self-calibrating against nothing would fill the gain table with NaN.
CLEAN or fit one in the map first.

## Output and saving

Everything the session prints - the reports of `clean`, `modelfit`,
`selfcal`, `gscale`, the dashboard's own messages, and
whatever is typed at the prompt meanwhile - also goes to the Output tab;
the button beside its tabs clears it. **Save**, in the bar at the top,
writes one product of the session to a file it asks for with the
platform's own dialog:

| product | written by |
| --- | --- |
| Restored map | `wmap`: the restored CLEAN map, FITS |
| Dirty map | `wdmap`: the residual map, FITS |
| Dirty beam | `wbeam`, FITS |
| Model | `wmodel`: a Difmap `.mod` file |
| Visibilities | `wobs`: the calibrated, edited data, UVFITS |
| Calibration table | `savecaltable`, in the data's own format (CASA or AIPS) |
| Flags | `wflags`: the flags added in the session, in the data's own format |
| Whole session | `save`: everything above under one prefix, including the restored map in every weighting |

## Python

An interactive session, for what has no button. It is IPython, on the
observation shown: `obs` is there, and difmap's commands (`clean`,
`selfcal`, `modelfit`, `select`, `flag`, ...) act on it, as at the
[`difmapy` prompt](../reference/cli.md). When the dashboard was opened
from that prompt it is the same session: a variable made in one is there
in the other.

```python
In [1]: add_window(-2, 2, -2, 2)

In [2]: for i in range(5):
            clean(100)
            selfcal()

In [3]: obs.noise_stats()["rms"]
```

The plots follow after every cell. A file loaded there (`load("x.uvf")`),
or another observation put in `obs` (`obs = obs.uvaver("30s")`), is taken
over by the whole dashboard, and one loaded from the sidebar becomes
`obs`.

| key | does |
| --- | --- |
| ++enter++ | runs what is typed, or goes on with an unfinished block |
| ++shift+enter++ | a new line in any case |
| ++up++ / ++down++ | the history (IPython's own, so earlier sessions too), of what starts like the text before the cursor |
| ++tab++ | completes names, attributes and file names; at the beginning of a line, indents |
| `clean?`, `help(clean)` | the documentation of a command; `help()` asks what about, `q` leaves it |
| ++ctrl+c++ | gives up the line; while a cell runs, stops it at the next thing it prints |
| ++ctrl+l++ | clears the tab |

What is typed runs in the window's own thread, as its buttons do: plots
of your own work (matplotlib included), and the window waits for a long
command, showing what it prints as it comes. When a cell asks for
something to be typed (`input()`, `help()`, `%debug`), it is typed there,
and the window can be used meanwhile; ++ctrl+c++ stops the cell and
++ctrl+d++ ends the input. A cell that never prints can be stopped with ++ctrl+c++ in the terminal the dashboard was started from.

## Look

The dashboard is laid out and drawn as the window of the macOS app is, on
GNU/Linux and from a terminal on macOS: segmented controls over the
panels, and a sidebar of grouped rows with switches, fields and buttons.
Every difmapy window follows the system's light or dark appearance
(`$DIFMAPY_APPEARANCE=dark` or `light` fixes it), in a clean sans-serif
typeface (Inter, or the first of Cantarell, Ubuntu, Noto Sans... that is
installed). `$DIFMAPY_STYLE=native` leaves the controls to the platform's
own style, and `$DIFMAPY_GLASS=1` puts the window on a glass background on
macOS. The UV range and taper are set in the sidebar only: the map panel
goes without the fields a standalone `mapplot()` has above its image.

The plots have the background of the window they are in: in the dark
appearance a dark one, with white labels, light frames and the darkest
data colours lightened. They change with the system while they are open.
What is written by `savefig()` or shown in a notebook is always drawn dark
on white, whatever the appearance of the window.

## The macOS app

```sh
python packaging/macos/build_app.py            # dist/difmapy.app and dist/difmapy-<version>.dmg
python packaging/macos/build_app.py --dev      # dist/difmapy-dev.app on this venv, in seconds
```

The disk image holds `difmapy.app` beside a link to Applications: drag
one onto the other. The app is the dashboard as a native macOS program,
written in SwiftUI: the window, its toolbar (Open, Save, the
inspector), the menus, the inspector on the right with the commands and
their options, the open and save panels and the Settings window are all
the system's own, and follow its appearance. The inspector has the
commands of the sidebar above, in the same groups and words, and a spinner
beside a command's button shows it at work. It keeps the four panes:
three hold the same interactive plots as above - a segmented control
over each picks the plot - with their keys, mouse flagging and status
lines, and the bottom-right one shows everything the session prints or,
at the other side of its own segmented control, the same Python session
as above. The button at the end of a pane's bar gives it the whole window
(the inspector steps aside meanwhile) and back, as does View > Expand
Pane (++cmd+opt+1++ to ++cmd+opt+4++).
Long commands (loading, calibrating, saving) run in the background, and the window stays live meanwhile;
View > Reload All Plots (++cmd+r++) reads the data again. What is typed
in the Python session is the exception: it runs in the window's own thread,
where plots can be made, so the window waits for it, and there is no
stopping it.

The app carries its own Python (nothing else needs installing). If there
is no `difmapy` command for the Terminal when it is opened, it offers to
link `/usr/local/bin/difmapy` to the one inside it, so that the Terminal
session runs on the same Python (macOS may ask for the password). Told
**Not Now** it does not ask again; its Settings window (or
`difmapy.app_main.install_command()`) does it later. An app opened from
its disk image does not ask: it has to be in Applications first, or the
link would go with the disk image. Files dropped on its icon or on its
window are loaded.

`--dev` builds `difmapy-dev.app`, the same app running this checkout with
the Python that runs the build script (a venv with difmapy installed
editable) instead of a bundled copy: it takes seconds, for working on
the app, and runs on that Mac only; so does the command it offers. Building needs Xcode (`swiftc`).

Built as above the app is signed ad hoc, which is enough on the Mac that
built it. For other Macs, sign it with a Developer ID certificate and
notarize it: `--sign "Developer ID Application: <name> (<team>)"
--notarize <notarytool keychain profile>`. `--no-ms` leaves casatools
out, which also lowers the minimum macOS from 15 (casatools' wheels) to 14.
