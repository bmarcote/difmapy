"""Random-groups UVFITS reader.

Loads a single-source UVFITS file (as written by AIPS FITTP, difmap, CASA exportuvfits, ...) into the arrays expected by the Rust core: all IFs/channels/polarizations in RAM.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.io import fits

from difmapy._core import CoreObservation

__all__ = ["load_uvfits", "save_uvfits"]

#: Rows read or written at a time.
_CHUNK = 4096


def _group_parameter(hdu, names):
    """Sum all group parameters whose name matches one of `names` (UVFITS allows split parameters, e.g. two DATE entries)."""
    parnames = [p.upper().rstrip("-") for p in hdu.data.parnames]
    total = None
    for i, pname in enumerate(parnames):
        base = pname.split("--")[0].split("---")[0]
        if base in names or pname in names:
            par = hdu.data.par(i).astype(np.float64)
            total = par if total is None else total + par
    if total is None:
        raise ValueError(f"UVFITS file lacks required group parameter {names[0]}")
    return total


def _axis_index(header, ctype):
    """1-based FITS axis number whose CTYPE starts with `ctype`."""
    for i in range(1, header["NAXIS"] + 1):
        if header.get(f"CTYPE{i}", "").upper().startswith(ctype):
            return i
    return None


def load_uvfits(path, wtscale=1.0):
    """Read a random-groups UVFITS file and return a CoreObservation.

    Parameters
    ----------
    path : str
        Path of the UVFITS file.
    wtscale : float
        Optional scale factor applied to the raw visibility weights.
    """
    with fits.open(path, memmap=True) as hdul:
        ghdu = hdul[0]
        if not isinstance(ghdu, fits.GroupsHDU) or ghdu.data is None:
            raise ValueError(f"{path} is not a random-groups UVFITS file")
        hdr = ghdu.header

        parnames = [p.upper() for p in ghdu.data.parnames]
        basenames = [p.split("--")[0].split("---")[0] for p in parnames]
        if "SOURCE" in basenames:
            src = _group_parameter(ghdu, ("SOURCE",))
            if len(np.unique(src.astype(int))) > 1:
                raise ValueError(
                    "multi-source UVFITS files are not supported; "
                    "split the file into single sources first"
                )

        # ---- axes ----
        iax_complex = _axis_index(hdr, "COMPLEX")
        iax_stokes = _axis_index(hdr, "STOKES")
        iax_freq = _axis_index(hdr, "FREQ")
        iax_if = _axis_index(hdr, "IF")
        if iax_complex is None or iax_stokes is None or iax_freq is None:
            raise ValueError("UVFITS file lacks COMPLEX/STOKES/FREQ axes")
        nchan = hdr[f"NAXIS{iax_freq}"]
        npol = hdr[f"NAXIS{iax_stokes}"]
        nif = hdr[f"NAXIS{iax_if}"] if iax_if is not None else 1

        # Stokes codes (AIPS convention).
        crval_s = int(hdr[f"CRVAL{iax_stokes}"])
        cdelt_s = int(hdr.get(f"CDELT{iax_stokes}", -1 if crval_s < 0 else 1))
        crpix_s = hdr.get(f"CRPIX{iax_stokes}", 1.0)
        pols = [int(crval_s + (i + 1 - crpix_s) * cdelt_s) for i in range(npol)]

        # Reference frequency / channel width.
        ref_freq = float(hdr[f"CRVAL{iax_freq}"])
        cdelt_f = float(hdr.get(f"CDELT{iax_freq}", 0.0))
        crpix_f = float(hdr.get(f"CRPIX{iax_freq}", 1.0))

        # ---- FQ table: per-IF frequency offsets ----
        if_offset = np.zeros(nif)
        if_chwidth = np.full(nif, cdelt_f)
        for hdu in hdul[1:]:
            if hdu.name in ("AIPS FQ", "FQ"):
                if len(hdu.data) > 1:
                    raise ValueError("multiple FQ frequency setups are not supported")
                row = hdu.data[0]
                if_offset = np.atleast_1d(np.asarray(row["IF FREQ"], dtype=np.float64))
                chw = np.atleast_1d(np.asarray(row["CH WIDTH"], dtype=np.float64))
                if chw.size == nif and np.all(chw != 0):
                    if_chwidth = chw
                break
        if if_offset.size != nif:
            raise ValueError(f"FQ table has {if_offset.size} IFs, header has {nif}")
        # Frequency of channel 0 of each IF.
        if_freq = ref_freq + if_offset + (1.0 - crpix_f) * if_chwidth
        if_df = if_chwidth
        if_nchan = [nchan] * nif

        # ---- AN tables: antennas per subarray ----
        an_tables = sorted(
            (h for h in hdul[1:] if h.name in ("AIPS AN", "AN")),
            key=lambda h: h.header.get("EXTVER", 1),
        )
        if not an_tables:
            raise ValueError("UVFITS file lacks an AIPS AN antenna table")
        ant_names, ant_xyz, ant_sub, ant_nosta = [], [], [], []
        for isub, an in enumerate(an_tables):
            nosta = np.asarray(an.data["NOSTA"], dtype=int)
            names = [str(n).strip() for n in an.data["ANNAME"]]
            xyz = np.asarray(an.data["STABXYZ"], dtype=np.float64)
            for k in range(len(nosta)):
                ant_names.append(names[k] or f"ANT{int(nosta[k])}")
                ant_xyz.append(xyz[k])
                ant_sub.append(isub)
                ant_nosta.append(int(nosta[k]))
        ant_xyz = np.asarray(ant_xyz, dtype=np.float64)

        # ---- group parameters ----
        uu = _group_parameter(ghdu, ("UU",))
        vv = _group_parameter(ghdu, ("VV",))
        ww = _group_parameter(ghdu, ("WW",))
        baseline = _group_parameter(ghdu, ("BASELINE",))
        jd = _group_parameter(ghdu, ("DATE",))
        try:
            inttim = _group_parameter(ghdu, ("INTTIM",)).astype(np.float32)
        except ValueError:
            inttim = np.zeros(len(uu), dtype=np.float32)

        # Decode baseline numbers: 256*a1 + a2 + (subarray-1)/100.
        ibl = np.floor(baseline + 0.005).astype(int)
        sub0 = np.clip(np.rint((baseline - ibl) * 100).astype(int), 0, None)
        a1n = ibl // 256
        a2n = ibl % 256

        # Drop autocorrelations (difmap uses cross-correlations only), and
        # sort the rows by (time, subarray, baseline).
        mjd = jd - 2400000.5
        cross = np.flatnonzero(a1n != a2n)
        ref_mjd = np.floor(mjd[cross].min())
        tsec = (mjd - ref_mjd) * 86400.0
        rows = cross[np.lexsort((a2n[cross], a1n[cross], sub0[cross], tsec[cross]))]
        tsec, inttim = tsec[rows], inttim[rows]
        uvw = np.column_stack([uu[rows], vv[rows], ww[rows]])

        # Global antenna indices.
        index = np.full((max(ant_sub) + 1, max(256, max(ant_nosta) + 1)), -1, dtype=np.int64)
        index[ant_sub, ant_nosta] = np.arange(len(ant_names))
        sub = np.minimum(sub0[rows], len(index) - 1)
        ant1, ant2 = index[sub, a1n[rows]], index[sub, a2n[rows]]
        unknown = np.flatnonzero((np.minimum(ant1, ant2) < 0) | (sub != sub0[rows]))
        if unknown.size:
            k = rows[unknown[0]]
            raise ValueError(f"baseline {a1n[k]}-{a2n[k]} of subarray {sub0[k] + 1} references an unknown antenna")

        # ---- visibilities ----
        # Group data shape: (ngroups, ..., IF, FREQ, STOKES, COMPLEX), the
        # last axis being real, imaginary and (usually) weight.
        gdata = ghdu.data.data
        gdata = gdata.reshape(gdata.shape[0], nif * nchan, npol, gdata.shape[-1])
        shape = (len(rows), nif * nchan, npol)
        vis = np.empty(shape, dtype=np.complex64)
        wt = np.empty(shape, dtype=np.float32)
        flag = np.empty(shape, dtype=bool)
        parts = vis.view(np.float32).reshape(*shape, 2)

        def read(start):
            at = slice(start, start + _CHUNK)
            block = gdata[rows[at]]
            parts[at] = block[..., :2]
            # UVFITS encodes flags as negative weights; convert to an
            # explicit FLAG column (MS convention) and keep weights >= 0.
            w = block[..., 2] * np.float32(wtscale) if block.shape[-1] >= 3 else np.float32(wtscale)
            flag[at] = w <= 0.0
            wt[at] = np.abs(w)

        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            list(pool.map(read, range(0, len(rows), _CHUNK)))

        # ---- source ----
        source = str(hdr.get("OBJECT", "unknown")).strip()
        iax_ra = _axis_index(hdr, "RA")
        iax_dec = _axis_index(hdr, "DEC")
        ra = np.deg2rad(float(hdr[f"CRVAL{iax_ra}"])) if iax_ra else 0.0
        dec = np.deg2rad(float(hdr[f"CRVAL{iax_dec}"])) if iax_dec else 0.0
        epoch = float(hdr.get("EQUINOX", hdr.get("EPOCH", 2000.0)))

        core = CoreObservation(
            source,
            ra,
            dec,
            epoch,
            ant_names,
            ant_xyz,
            [int(s) for s in ant_sub],
            [float(f) for f in if_freq],
            [float(d) for d in if_df],
            if_nchan,
            pols,
            tsec,
            inttim,
            ant1.astype(np.uint32),
            ant2.astype(np.uint32),
            uvw,
            vis,
            wt,
            float(ref_mjd),
            flag=flag,
        )
    # What a calibration table needs to refer back to this file: the
    # AIPS station numbers (an SN table is keyed by them, not by name).
    core._cal_origin = {
        "format": "uvfits",
        "path": path,
        "ant_numbers": ant_nosta,
    }
    return core


def save_uvfits(core, path, overwrite=True, freeze_shift=False):
    """Write a CoreObservation to a random-groups UVFITS file (difmap wobs). Antenna gains and baseline corrections are applied to the data; flags are preserved as negative weights.

    As in difmap, accumulated phase-center shifts are *not* written unless `freeze_shift` is true - `Observation.save()` instead records the shift so that `get()` re-applies it.
    """
    if not overwrite and os.path.exists(path):
        raise OSError(f"{path} exists already")
    time, ant1, ant2, us, vs, ws = core.rows()
    inttim = core.inttimes()
    ifs = core.ifs
    nif = len(ifs)
    nchan = max(n for (_, _, n) in ifs)
    npol = core.npol
    nrow = core.nrow

    # The FITS STOKES axis must be a regular sequence, but MS
    # correlations may come in another order (CASA uses RR, RL, LR, LL),
    # so sort the polarization axis into a FITS-expressible order.
    pols = list(core.pols)
    if all(p < 0 for p in pols):
        porder = np.argsort(np.abs(pols))  # RR, LL, RL, LR ...
    else:
        porder = np.argsort(pols)  # I, Q, U, V
    pols = [pols[i] for i in porder]
    if len(pols) > 1:
        steps = np.diff(pols)
        if not np.all(steps == steps[0]):
            raise ValueError(f"cannot express polarizations {pols} on a FITS axis")
        cdelt_s = int(steps[0])
    else:
        cdelt_s = -1 if pols[0] < 0 else 1

    # Antennas: renumber per subarray (1-based NOSTA).
    names = core.antenna_names
    subs = core.antenna_subarrays
    nsub = max(subs) + 1
    per_sub = [[g for g, sub in enumerate(subs) if sub == s] for s in range(nsub)]
    station = np.zeros(len(subs))  # number of each antenna in its subarray
    for members in per_sub:
        station[members] = np.arange(1, len(members) + 1)
    baseline = 256 * station[ant1] + station[ant2] + 0.01 * np.asarray(subs)[ant1]

    # Each group: its parameters, then its data [1, 1, nif, nchan, npol, 3].
    parameters = np.column_stack([us, vs, ws, baseline, np.full(nrow, core.ref_mjd + 2400000.5),
                                  time / 86400.0, inttim])
    parnames = ["UU", "VV", "WW", "BASELINE", "DATE", "DATE", "INTTIM"]
    shape = (1, 1, nif, nchan, npol, 3)
    # The header of a file with one group; the groups are written below.
    one = fits.GroupData(np.zeros((1, *shape), dtype=np.float32), parnames=parnames,
                         pardata=[np.zeros(1)] * len(parnames), bitpix=-32)
    hdr = fits.GroupsHDU(one).header
    hdr["GCOUNT"] = nrow
    hdr["OBJECT"] = core.source_name
    hdr["EQUINOX"] = 2000.0
    hdr["BUNIT"] = "JY"
    hdr["OBSRA"] = np.rad2deg(core.ra)
    hdr["OBSDEC"] = np.rad2deg(core.dec)
    hdr["ORIGIN"] = "difmapy"
    for i, (ctype, crval, cdelt) in enumerate(
        [
            ("COMPLEX", 1.0, 1.0),
            ("STOKES", float(pols[0]), float(cdelt_s)),
            ("FREQ", ifs[0][0], ifs[0][1]),
            ("IF", 1.0, 1.0),
            ("RA", np.rad2deg(core.ra), 1.0),
            ("DEC", np.rad2deg(core.dec), 1.0),
        ],
        start=2,
    ):
        hdr[f"CTYPE{i}"] = ctype
        hdr[f"CRVAL{i}"] = crval
        hdr[f"CRPIX{i}"] = 1.0
        hdr[f"CDELT{i}"] = cdelt

    hdus = []
    ant_xyz = np.asarray(core.antenna_xyz)
    for s in range(nsub):
        idx = per_sub[s]
        an = fits.BinTableHDU.from_columns(
            [
                fits.Column(name="ANNAME", format="8A",
                            array=np.array([names[g] for g in idx])),
                fits.Column(name="STABXYZ", format="3D", unit="METERS",
                            array=ant_xyz[idx]),
                fits.Column(name="NOSTA", format="1J",
                            array=np.arange(1, len(idx) + 1, dtype=np.int32)),
                fits.Column(name="MNTSTA", format="1J",
                            array=np.zeros(len(idx), dtype=np.int32)),
            ]
        )
        an.name = "AIPS AN"
        an.header["EXTVER"] = s + 1
        an.header["ARRAYX"] = 0.0
        an.header["ARRAYY"] = 0.0
        an.header["ARRAYZ"] = 0.0
        an.header["FREQ"] = ifs[0][0]
        hdus.append(an)

    fq = fits.BinTableHDU.from_columns(
        [
            fits.Column(name="FRQSEL", format="1J",
                        array=np.array([1], dtype=np.int32)),
            fits.Column(name="IF FREQ", format=f"{nif}D", unit="HZ",
                        array=np.array([[f - ifs[0][0] for (f, _, _) in ifs]])),
            fits.Column(name="CH WIDTH", format=f"{nif}E", unit="HZ",
                        array=np.array([[df for (_, df, _) in ifs]],
                                       dtype=np.float32)),
            fits.Column(name="TOTAL BANDWIDTH", format=f"{nif}E", unit="HZ",
                        array=np.array([[abs(df) * n for (_, df, n) in ifs]],
                                       dtype=np.float32)),
            fits.Column(name="SIDEBAND", format=f"{nif}J",
                        array=np.array([[1 if df >= 0 else -1
                                         for (_, df, _) in ifs]],
                                       dtype=np.int32)),
        ]
    )
    fq.name = "AIPS FQ"
    fq.header["NO_IF"] = nif
    hdus.append(fq)

    # Bit by bit, so that no other copy of the data is held.
    group = np.dtype([("par", ">f4", parameters.shape[1:]), ("data", ">f4", shape)])
    with open(path, "wb") as f:
        f.write(hdr.tostring().encode("ascii"))
        for start in range(0, nrow, _CHUNK):
            end = min(start + _CHUNK, nrow)
            vis, wt = core.calibrated_cube(apply_shift=freeze_shift, rows=(start, end))
            groups = np.zeros(end - start, dtype=group)
            groups["par"] = parameters[start:end]
            coff = 0
            for i, (_, _, nch) in enumerate(ifs):  # an IF with fewer channels than nchan ends in zero weights
                for k, p in enumerate(porder):
                    out = groups["data"][:, 0, 0, i, :nch, k]
                    v = vis[:, coff:coff + nch, p]
                    out[..., 0], out[..., 1], out[..., 2] = v.real, v.imag, wt[:, coff:coff + nch, p]
                coff += nch
            groups.tofile(f)
        f.write(bytes(-f.tell() % 2880))
    with fits.open(path, mode="append") as hdul:
        hdul.extend(hdus)
