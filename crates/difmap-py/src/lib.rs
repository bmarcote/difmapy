//! Python bindings for difmap-core.
//!
//! Exposes a single `CoreObservation` class that owns the in-memory
//! visibility data, the current selection stream, the gain table, the
//! models, and the latest map/beam. The Python package `difmapy`
//! wraps this in a friendlier high-level API.

use difmap_core::average::{chanaver, uvaver, RowCalibrator};
use difmap_core::clean::{clean, clipped_moments, map_stats, restore, Window};
use difmap_core::closure::{closure_phases, sampling, spectrum};
use difmap_core::edit::{edit, edit_rows, EditSelection};
use difmap_core::geom::{clroff, resoff, shift, unshift};
use difmap_core::grid::{invert, InvertPars, MapBeam, MapGeom};
use difmap_core::medians::{self, Estimators};
use difmap_core::model::{
    add_to_stream_model, clear_models, full_model_vis, merge_model, partition_variable_model,
    recompute_stream_model, CmpType, ModComp,
};
use difmap_core::modelfit::fit_uvmodel;
use difmap_core::obs::{Antenna, IfBand, Observation, Source};
use difmap_core::selfcal::{selfcal, SelfcalPars};
use difmap_core::stokes::{Cvis, Stokes};
use difmap_core::stream::Stream;
use numpy::{
    Complex32, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArray3,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;

fn val_err<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}
fn run_err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// `dict` lets the Python layer attach provenance (e.g. which MS the
/// data came from, for writing flags back).
#[pyclass(dict)]
struct CoreObservation {
    ob: Observation,
    mb: Option<MapBeam>,
    /// Counts the changes of the data or the model.
    revision: u64,
}

impl CoreObservation {
    fn around(ob: Observation) -> Self {
        CoreObservation { ob, mb: None, revision: 0 }
    }

    /// The data or the model changed: the current map is out of date.
    fn changed(&mut self) {
        self.mb = None;
        self.revision += 1;
    }

    /// Bring the selected data up to date with the gain table.
    fn recalibrate(&mut self) {
        let mut stream = self.ob.stream.take();
        if let Some(s) = stream.as_mut() {
            s.apply_calibration(&self.ob);
        }
        self.ob.stream = stream;
    }
}

fn comp_to_tuple(c: &ModComp) -> (i32, f32, f32, f32, f32, f32, f32, f32, f32) {
    (
        c.ctype.code(),
        c.flux,
        c.x,
        c.y,
        c.major,
        c.ratio,
        c.phi,
        c.freq0,
        c.spcind,
    )
}

#[allow(clippy::too_many_arguments)]
fn comp_from_args(
    ctype: i32,
    flux: f32,
    x: f32,
    y: f32,
    major: f32,
    ratio: f32,
    phi: f32,
    freq0: f32,
    spcind: f32,
) -> PyResult<ModComp> {
    Ok(ModComp {
        ctype: CmpType::from_code(ctype)
            .ok_or_else(|| PyValueError::new_err(format!("bad component type {ctype}")))?,
        flux,
        x,
        y,
        major,
        ratio,
        phi,
        freq0,
        spcind,
        freepar: 0,
    })
}

fn parse_windows(windows: Vec<(f64, f64, f64, f64)>) -> Vec<Window> {
    windows
        .into_iter()
        .map(|(xmin, xmax, ymin, ymax)| Window {
            xmin,
            xmax,
            ymin,
            ymax,
        })
        .collect()
}

#[pymethods]
impl CoreObservation {
    /// Assemble an observation from arrays (see the Python loader).
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (source_name, ra, dec, epoch, ant_names, ant_xyz, ant_subarray,
                        if_freq, if_df, if_nchan, pols, time, inttime, ant1, ant2,
                        uvw, vis, wt, ref_mjd, flag=None))]
    fn new(
        source_name: &str,
        ra: f64,
        dec: f64,
        epoch: f64,
        ant_names: Vec<String>,
        ant_xyz: PyReadonlyArray2<f64>,
        ant_subarray: Vec<u32>,
        if_freq: Vec<f64>,
        if_df: Vec<f64>,
        if_nchan: Vec<usize>,
        pols: Vec<i32>,
        time: PyReadonlyArray1<f64>,
        inttime: PyReadonlyArray1<f32>,
        ant1: PyReadonlyArray1<u32>,
        ant2: PyReadonlyArray1<u32>,
        uvw: PyReadonlyArray2<f64>,
        vis: PyReadonlyArray3<Complex32>,
        wt: PyReadonlyArray3<f32>,
        ref_mjd: f64,
        flag: Option<PyReadonlyArray3<bool>>,
    ) -> PyResult<Self> {
        let xyz = ant_xyz.as_array();
        if xyz.shape() != [ant_names.len(), 3] {
            return Err(PyValueError::new_err("ant_xyz must be [nant, 3]"));
        }
        if ant_subarray.len() != ant_names.len() {
            return Err(PyValueError::new_err("ant_subarray length mismatch"));
        }
        let antennas: Vec<Antenna> = ant_names
            .into_iter()
            .enumerate()
            .map(|(i, name)| Antenna {
                name,
                xyz: [xyz[[i, 0]], xyz[[i, 1]], xyz[[i, 2]]],
                subarray: ant_subarray[i],
                fixed: false,
                weight: 1.0,
            })
            .collect();
        if if_freq.len() != if_df.len() || if_freq.len() != if_nchan.len() {
            return Err(PyValueError::new_err("IF array length mismatch"));
        }
        let mut coff = 0usize;
        let ifs: Vec<IfBand> = if_freq
            .iter()
            .zip(&if_df)
            .zip(&if_nchan)
            .map(|((&freq, &df), &nchan)| {
                let band = IfBand {
                    freq,
                    df,
                    nchan,
                    coff,
                };
                coff += nchan;
                band
            })
            .collect();
        let visarr = vis.as_array();
        let wtarr = wt.as_array();
        if visarr.shape() != wtarr.shape() {
            return Err(PyValueError::new_err("vis and wt shapes differ"));
        }
        let (nrow, nctotal, npol) = (visarr.shape()[0], visarr.shape()[1], visarr.shape()[2]);
        if nctotal != coff || npol != pols.len() {
            return Err(PyValueError::new_err(format!(
                "vis shape [{nrow},{nctotal},{npol}] does not match IFs/pols"
            )));
        }
        let sample = |(v, w): (&Complex32, &f32)| Cvis { re: v.re, im: v.im, wt: *w };
        let cvis: Vec<Cvis> = match (visarr.as_slice(), wtarr.as_slice()) {
            (Some(v), Some(w)) => v.par_iter().zip(w).map(sample).collect(),
            _ => visarr.iter().zip(wtarr.iter()).map(sample).collect(),
        };
        // Explicit FLAG column; if absent, negative weights are taken
        // to mean "flagged" (legacy difmap/UVFITS convention).
        let flags: Vec<bool> = match &flag {
            None => Vec::new(),
            Some(f) => {
                let f = f.as_array();
                if f.shape() != visarr.shape() {
                    return Err(PyValueError::new_err("flag shape differs from vis"));
                }
                f.iter().cloned().collect()
            }
        };
        let ob = Observation::new(
            Source {
                name: source_name.to_string(),
                ra,
                dec,
                epoch,
            },
            antennas,
            ifs,
            pols,
            time.as_array().to_vec(),
            inttime.as_array().to_vec(),
            ant1.as_array().to_vec(),
            ant2.as_array().to_vec(),
            uvw.as_array().iter().cloned().collect(),
            cvis,
            flags,
            ref_mjd,
        )
        .map_err(val_err)?;
        Ok(CoreObservation::around(ob))
    }

    // ---------------- header/introspection ----------------

    #[getter]
    fn source_name(&self) -> String {
        self.ob.source.name.clone()
    }
    #[getter]
    fn ra(&self) -> f64 {
        self.ob.source.ra
    }
    #[getter]
    fn dec(&self) -> f64 {
        self.ob.source.dec
    }
    /// How many times the data or the model have been changed: the same
    /// number again means that nothing has.
    #[getter]
    fn revision(&self) -> u64 {
        self.revision
    }
    /// Equinox of `ra`/`dec` (2000.0 for J2000).
    #[getter]
    fn epoch(&self) -> f64 {
        self.ob.source.epoch
    }
    #[getter]
    fn nrow(&self) -> usize {
        self.ob.nrow
    }
    #[getter]
    fn nif(&self) -> usize {
        self.ob.nif()
    }
    #[getter]
    fn npol(&self) -> usize {
        self.ob.npol()
    }
    #[getter]
    fn nsub(&self) -> usize {
        self.ob.nsub
    }
    #[getter]
    fn nctotal(&self) -> usize {
        self.ob.nctotal
    }
    #[getter]
    fn ntimes(&self) -> usize {
        self.ob.ntimes
    }
    #[getter]
    fn ref_mjd(&self) -> f64 {
        self.ob.ref_mjd
    }
    #[getter]
    fn pols(&self) -> Vec<i32> {
        self.ob.pols.clone()
    }
    /// The recorded polarizations as names ("RR", "LL", ...), in the
    /// order they appear on the data's polarization axis. Codes with no
    /// AIPS meaning are reported as e.g. "?(-12)".
    #[getter]
    fn pol_names(&self) -> Vec<String> {
        self.ob
            .pols
            .iter()
            .map(|&c| match Stokes::from_code(c) {
                Some(s) => s.name().to_string(),
                None => format!("?({c})"),
            })
            .collect()
    }
    #[getter]
    fn antenna_names(&self) -> Vec<String> {
        self.ob.antennas.iter().map(|a| a.name.clone()).collect()
    }
    #[getter]
    fn antenna_subarrays(&self) -> Vec<u32> {
        self.ob.antennas.iter().map(|a| a.subarray).collect()
    }
    #[getter]
    fn antenna_xyz<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let mut xyz = Vec::with_capacity(self.ob.antennas.len() * 3);
        for a in &self.ob.antennas {
            xyz.extend_from_slice(&a.xyz);
        }
        Ok(PyArray1::from_vec(py, xyz).reshape([self.ob.antennas.len(), 3])?)
    }

    /// Per-IF (freq of first channel, channel width, nchan).
    #[getter]
    fn ifs(&self) -> Vec<(f64, f64, usize)> {
        self.ob
            .ifs
            .iter()
            .map(|b| (b.freq, b.df, b.nchan))
            .collect()
    }

    /// Per-antenna self-calibration constraints, in antenna order:
    /// (name, subarray, fixed, weight).
    #[getter]
    fn antenna_constraints(&self) -> Vec<(String, u32, bool, f32)> {
        self.ob
            .antennas
            .iter()
            .map(|a| (a.name.clone(), a.subarray, a.fixed, a.weight))
            .collect()
    }

    fn set_antenna_constraints(&mut self, name: &str, fixed: bool, weight: f32) -> PyResult<()> {
        let mut found = false;
        for a in self.ob.antennas.iter_mut() {
            if a.name.eq_ignore_ascii_case(name) {
                a.fixed = fixed;
                a.weight = weight;
                found = true;
            }
        }
        if found {
            Ok(())
        } else {
            Err(PyValueError::new_err(format!("unknown antenna {name}")))
        }
    }

    // ---------------- selection ----------------

    /// Select a polarization and (optional) inclusive channel ranges
    /// over the global channel axis.
    #[pyo3(signature = (stokes, chlist=vec![]))]
    fn select(&mut self, py: Python<'_>, stokes: &str, chlist: Vec<(usize, usize)>) -> PyResult<()> {
        let st = Stokes::from_name(stokes)
            .ok_or_else(|| PyValueError::new_err(format!("unknown polarization {stokes}")))?;
        py.detach(|| -> PyResult<()> {
            let stream = Stream::select(&self.ob, st, &chlist).map_err(val_err)?;
            self.ob.stream = Some(stream);
            recompute_stream_model(&mut self.ob);
            Ok(())
        })?;
        self.changed();
        Ok(())
    }

    /// Stokes name and per-IF effective frequency of the selection.
    fn selection<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self
            .ob
            .stream
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("no selection"))?;
        let d = PyDict::new(py);
        d.set_item("stokes", s.stokes.name())?;
        // AIPS/FITS code of the selection, for output image headers.
        d.set_item("stokes_code", s.stokes.code())?;
        d.set_item("chlist", s.chlist.clone())?;
        d.set_item("if_freq", s.if_freq.clone())?;
        d.set_item("if_used", s.if_used.clone())?;
        Ok(d)
    }

    // ---------------- stream data access (for plots) ----------------

    /// Calibrated stream visibilities as (vis[nrow, nif] complex64,
    /// wt[nrow, nif] float32).
    fn stream_vis<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray2<Complex32>>, Bound<'py, PyArray2<f32>>)> {
        let s = self
            .ob
            .stream
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("no selection"))?;
        let nif = self.ob.nif();
        let mut v = Vec::with_capacity(s.vis.len());
        let mut w = Vec::with_capacity(s.vis.len());
        for c in &s.vis {
            v.push(Complex32::new(c.re, c.im));
            w.push(c.wt);
        }
        Ok((
            PyArray1::from_vec(py, v).reshape([self.ob.nrow, nif])?,
            PyArray1::from_vec(py, w).reshape([self.ob.nrow, nif])?,
        ))
    }

    /// Established-model visibilities as complex64 [nrow, nif].
    fn stream_model<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<Complex32>>> {
        let s = self
            .ob
            .stream
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("no selection"))?;
        let m: Vec<Complex32> = s.model.iter().map(|&(re, im)| Complex32::new(re, im)).collect();
        Ok(PyArray1::from_vec(py, m).reshape([self.ob.nrow, self.ob.nif()])?)
    }

    /// Complete-model visibilities - established plus tentative - as
    /// complex64 [nrow, nif].
    ///
    /// Outside `modelfit` every component is in the stream model, so
    /// this equals `stream_model`; it stays right even mid-fit, when the
    /// components being fitted are held apart.
    fn full_model<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<Complex32>>> {
        if self.ob.stream.is_none() {
            return Err(PyRuntimeError::new_err("no selection"));
        }
        let m: Vec<Complex32> = py
            .detach(|| full_model_vis(&self.ob))
            .iter()
            .map(|&(re, im)| Complex32::new(re, im))
            .collect();
        Ok(PyArray1::from_vec(py, m).reshape([self.ob.nrow, self.ob.nif()])?)
    }

    /// Row metadata: (time[s], ant1, ant2, u[sec], v[sec], w[sec]).
    fn rows<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<u32>>,
        Bound<'py, PyArray1<u32>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    ) {
        let n = self.ob.nrow;
        let mut u = Vec::with_capacity(n);
        let mut v = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        for r in 0..n {
            u.push(self.ob.uvw[r * 3]);
            v.push(self.ob.uvw[r * 3 + 1]);
            w.push(self.ob.uvw[r * 3 + 2]);
        }
        (
            self.ob.time.clone().into_pyarray(py),
            self.ob.ant1.clone().into_pyarray(py),
            self.ob.ant2.clone().into_pyarray(py),
            u.into_pyarray(py),
            v.into_pyarray(py),
            w.into_pyarray(py),
        )
    }

    // ---------------- imaging ----------------

    /// Grid + FFT the current stream into a residual map and beam.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (nx, ny, xinc, yinc, uvmin=0.0, uvmax=0.0, gauval=0.0, gaurad=0.0,
                        dorad=false, errpow=0.0, binwid=0.0, robust=None,
                        uvzero_amp=0.0, uvzero_modamp=0.0, uvzero_wt=0.0))]
    fn invert<'py>(
        &mut self,
        py: Python<'py>,
        nx: usize,
        ny: usize,
        xinc: f64,
        yinc: f64,
        uvmin: f32,
        uvmax: f32,
        gauval: f32,
        gaurad: f32,
        dorad: bool,
        errpow: f32,
        binwid: f32,
        robust: Option<f32>,
        uvzero_amp: f32,
        uvzero_modamp: f32,
        uvzero_wt: f32,
    ) -> PyResult<Bound<'py, PyDict>> {
        let geom = MapGeom { nx, ny, xinc, yinc };
        let pars = InvertPars {
            uvmin,
            uvmax,
            gauval,
            gaurad,
            dorad,
            errpow,
            binwid,
            robust,
            uvzero_amp,
            uvzero_modamp,
            uvzero_wt,
        };
        // difmap establishes the tentative model before inverting.
        let mb = py.detach(|| -> PyResult<MapBeam> {
            merge_model(&mut self.ob);
            invert(&self.ob, geom, &pars).map_err(run_err)
        })?;
        let d = PyDict::new(py);
        d.set_item("e_bmaj", mb.e_bmaj)?;
        d.set_item("e_bmin", mb.e_bmin)?;
        d.set_item("e_bpa", mb.e_bpa)?;
        d.set_item("noise", mb.noise)?;
        d.set_item("nused", mb.nused)?;
        d.set_item("nbeyond", mb.nbeyond)?;
        self.mb = Some(mb);
        Ok(d)
    }

    /// The residual dirty map [ny, nx] (after the last invert/clean).
    fn map<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let mb = self
            .mb
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("no map; run invert first"))?;
        Ok(PyArray1::from_slice(py, &mb.map).reshape([mb.geom.ny, mb.geom.nx])?)
    }

    /// The dirty beam [ny, nx].
    fn beam<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let mb = self
            .mb
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("no beam; run invert first"))?;
        Ok(PyArray1::from_slice(py, &mb.beam).reshape([mb.geom.ny, mb.geom.nx])?)
    }

    /// Statistics of the residual map inner quarter.
    fn map_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mb = self
            .mb
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("no map; run invert first"))?;
        let s = map_stats(&mb.map, mb.geom.nx, mb.geom.ny);
        let d = PyDict::new(py);
        d.set_item("min", s.min)?;
        d.set_item("max", s.max)?;
        d.set_item("mean", s.mean)?;
        d.set_item("rms", s.rms)?;
        d.set_item("minpos", s.minpos)?;
        d.set_item("maxpos", s.maxpos)?;
        Ok(d)
    }

    /// Högbom CLEAN of the residual map. Windows are
    /// (xmin, xmax, ymin, ymax) tuples in radians; empty = whole area.
    #[pyo3(signature = (niter=100, gain=0.05, cutoff=0.0, windows=vec![]))]
    fn clean<'py>(
        &mut self,
        py: Python<'py>,
        niter: i32,
        gain: f32,
        cutoff: f32,
        windows: Vec<(f64, f64, f64, f64)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mb = self
            .mb
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("no map; run invert first"))?;
        let wins = parse_windows(windows);
        let res =
            py.detach(|| clean(mb, &wins, niter, gain, cutoff).map_err(run_err))?;
        // The components are part of the model straight away. The
        // residual map already has them subtracted (CLEAN works in the
        // image plane), so it stays valid for the next clean.
        self.ob.newmod.extend(res.comps.iter().cloned());
        py.detach(|| merge_model(&mut self.ob));
        self.revision += 1;
        let d = PyDict::new(py);
        d.set_item("niter", res.niter)?;
        d.set_item("cleaned_flux", res.cleaned_flux)?;
        d.set_item("ncomp", res.comps.len())?;
        d.set_item("hit_cutoff", res.hit_cutoff)?;
        d.set_item("hit_negative", res.hit_negative)?;
        Ok(d)
    }

    /// Restore: convolve model with the restoring beam and add the
    /// residuals. Returns the restored map [ny, nx].
    #[pyo3(signature = (bmaj, bmin, bpa, no_residual=false, do_smooth=false, freq=0.0))]
    fn restore<'py>(
        &mut self,
        py: Python<'py>,
        bmaj: f64,
        bmin: f64,
        bpa: f64,
        no_residual: bool,
        do_smooth: bool,
        freq: f64,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        // Establish the tentative model first, as difmap does.
        merge_model(&mut self.ob);
        let mb = self
            .mb
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("no map; run invert first"))?;
        let comps = &self.ob.model;
        let cln = py.detach(|| {
            restore(mb, comps, bmaj, bmin, bpa, no_residual, do_smooth, freq)
        });
        Ok(PyArray1::from_vec(py, cln).reshape([mb.geom.ny, mb.geom.nx])?)
    }

    // ---------------- model ----------------

    /// Model components as tuples
    /// (type, flux, x, y, major, ratio, phi, freq0, spcind), returned as
    /// (model, pending). Every binding leaves `pending` empty: it only
    /// holds components while `modelfit` is working on them.
    fn get_models<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyList>)> {
        let old = PyList::new(py, self.ob.model.iter().map(comp_to_tuple))?;
        let new = PyList::new(py, self.ob.newmod.iter().map(comp_to_tuple))?;
        Ok((old, new))
    }

    /// Add a component to the model (difmap addcmp), with its
    /// visibilities in the stream model at once: there is no separate
    /// step to establish it. `freepar` is the bitmask of parameters
    /// that modelfit may vary.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (ctype, flux, x, y, major=0.0, ratio=1.0, phi=0.0, freq0=0.0,
                        spcind=0.0, freepar=0))]
    fn add_component(
        &mut self,
        py: Python<'_>,
        ctype: i32,
        flux: f32,
        x: f32,
        y: f32,
        major: f32,
        ratio: f32,
        phi: f32,
        freq0: f32,
        spcind: f32,
        freepar: u32,
    ) -> PyResult<()> {
        let mut c = comp_from_args(ctype, flux, x, y, major, ratio, phi, freq0, spcind)?;
        c.freepar = freepar;
        self.ob.newmod.push(c);
        py.detach(|| merge_model(&mut self.ob));
        self.changed();
        Ok(())
    }

    /// The free-parameter bitmask of every model component, in
    /// get_models() order.
    #[getter]
    fn freepars(&self) -> Vec<u32> {
        self.ob
            .model
            .iter()
            .chain(self.ob.newmod.iter())
            .map(|c| c.freepar)
            .collect()
    }

    /// How many components modelfit would vary: those with at least one
    /// free parameter.
    #[getter]
    fn nvariable(&self) -> usize {
        self.ob
            .model
            .iter()
            .chain(self.ob.newmod.iter())
            .filter(|c| c.is_variable())
            .count()
    }

    /// Clear models (difmap clrmod).
    #[pyo3(signature = (do_old=true, do_new=true))]
    fn clear_models(&mut self, py: Python<'_>, do_old: bool, do_new: bool) {
        py.detach(|| clear_models(&mut self.ob, do_old, do_new));
        self.revision += 1;
    }

    /// Fit the free parameters of the model to the visibilities (difmap
    /// modelfit). `freepars`, if given, replaces the free-parameter
    /// bitmask of every component, one per component in get_models()
    /// order. The fitted components are back in the model when this
    /// returns - also when the fit fails - at its end, after the fixed
    /// ones; "nfitted" says how many there are.
    /// Returns a summary dict including per-component uncertainties.
    #[pyo3(signature = (niter=-1, freepars=vec![], uvmin=0.0, uvmax=0.0))]
    fn modelfit<'py>(
        &mut self,
        py: Python<'py>,
        niter: i64,
        freepars: Vec<u32>,
        uvmin: f32,
        uvmax: f32,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ncomp = self.ob.model.len() + self.ob.newmod.len();
        if !freepars.is_empty() && freepars.len() != ncomp {
            return Err(PyValueError::new_err(format!(
                "freepars has {} entries for {} components",
                freepars.len(),
                ncomp
            )));
        }
        for (c, &fp) in self
            .ob
            .model
            .iter_mut()
            .chain(self.ob.newmod.iter_mut())
            .zip(freepars.iter())
        {
            c.freepar = fp;
        }
        // difmap's obvarmod(): everything with no free parameter stays
        // in the stream model, so the fit works on the residuals after
        // it, and everything with one is taken out of it to be fitted.
        py.detach(|| partition_variable_model(&mut self.ob));
        self.changed(); // the stream model moved between the two halves
        if self.ob.newmod.is_empty() {
            return Err(PyRuntimeError::new_err(
                "no model component has a free parameter to fit; \
                 use add_component(freepar=...)",
            ));
        }
        let mut comps = std::mem::take(&mut self.ob.newmod);
        let res = py.detach(|| fit_uvmodel(&self.ob, &mut comps, niter, uvmin, uvmax));
        // Always put the (possibly updated) components back into the
        // model, so that no failure leaves part of it out.
        let nfitted = comps.len();
        self.ob.newmod = comps;
        py.detach(|| merge_model(&mut self.ob));
        let res = res.map_err(run_err)?;
        let d = PyDict::new(py);
        d.set_item("rchisq", res.rchisq)?;
        d.set_item("chisq", res.chisq)?;
        d.set_item("ndfree", res.ndfree)?;
        d.set_item("nvis", res.nvis)?;
        d.set_item("nfree", res.nfree)?;
        d.set_item("niter_better", res.nbetter)?;
        d.set_item("niter", res.niter)?;
        d.set_item("converged", res.converged)?;
        d.set_item("nfitted", nfitted)?;
        let errs = PyList::new(
            py,
            res.errors.iter().map(|e| {
                (e.flux, e.x, e.y, e.major, e.ratio, e.phi, e.spcind)
            }),
        )?;
        d.set_item("errors", errs)?;
        Ok(d)
    }

    /// Replace the established model with the given components and
    /// recompute the stream model.
    fn set_model(&mut self, py: Python<'_>, comps: Vec<(i32, f32, f32, f32, f32, f32, f32, f32, f32)>) -> PyResult<()> {
        let mut model = Vec::with_capacity(comps.len());
        for (t, f, x, y, maj, r, p, f0, si) in comps {
            model.push(comp_from_args(t, f, x, y, maj, r, p, f0, si)?);
        }
        py.detach(|| {
            // Remove old model contribution, install the new one.
            let old = std::mem::take(&mut self.ob.model);
            add_to_stream_model(&mut self.ob, &old, true);
            add_to_stream_model(&mut self.ob, &model, false);
            self.ob.model = model;
        });
        self.revision += 1;
        Ok(())
    }

    // ---------------- calibration ----------------

    /// Self-calibration. Returns a summary dict.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (doamp=false, dophs=true, dofloat=false, solint=0.0, doone=false,
                        gauval=0.0, gaurad=0.0, maxamp=0.0, maxphs=0.0,
                        uvmin=0.0, uvmax=0.0, mintel=0, doflag=false,
                        nscan=0, scangap=0.0))]
    fn selfcal<'py>(
        &mut self,
        py: Python<'py>,
        doamp: bool,
        dophs: bool,
        dofloat: bool,
        solint: f32,
        doone: bool,
        gauval: f32,
        gaurad: f32,
        maxamp: f32,
        maxphs: f32,
        uvmin: f32,
        uvmax: f32,
        mintel: usize,
        doflag: bool,
        nscan: usize,
        scangap: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let pars = SelfcalPars {
            doamp,
            dophs,
            dofloat,
            solint,
            nscan,
            scangap,
            doone,
            gauval,
            gaurad,
            maxamp,
            maxphs,
            uvmin,
            uvmax,
            mintel: if mintel == 0 {
                if doamp {
                    4
                } else {
                    3
                }
            } else {
                mintel
            },
            doflag,
        };
        let res = py.detach(|| selfcal(&mut self.ob, &pars).map_err(run_err))?;
        self.changed(); // corrected data invalidate the current map
        let d = PyDict::new(py);
        d.set_item("nbadsol", res.nbadsol)?;
        d.set_item("nbadtel", res.nbadtel)?;
        d.set_item("norms", res.norms)?;
        d.set_item("nbins", res.nbins)?;
        Ok(d)
    }

    /// Undo telescope calibrations (difmap uncalib).
    #[pyo3(signature = (do_amp=true, do_phs=true, do_flags=false))]
    fn uncalib(&mut self, py: Python<'_>, do_amp: bool, do_phs: bool, do_flags: bool) {
        py.detach(|| {
            self.ob.gains.reset(do_amp, do_phs, do_flags);
            self.recalibrate();
        });
        self.changed();
    }

    /// Multiply constant corrections into every integration of the gain
    /// table: `amp[nif, nant]` scales the amplitude corrections and
    /// `phs[nif, nant]` (radians) is added to the phase corrections.
    /// This is how a calibration solved elsewhere (a whole-observation
    /// gain set, as gscale produces) is applied; entries that are not
    /// the identity are marked as solved, as gscale marks its own.
    #[pyo3(signature = (amp, phs=None))]
    fn apply_gain_factors(
        &mut self,
        py: Python<'_>,
        amp: PyReadonlyArray2<f32>,
        phs: Option<PyReadonlyArray2<f32>>,
    ) -> PyResult<()> {
        let (nif, nant) = (self.ob.gains.nif, self.ob.gains.nant);
        let amp = amp.as_array();
        if amp.shape() != [nif, nant] {
            return Err(PyValueError::new_err(format!(
                "amp must be [nif, nant] = [{nif}, {nant}]"
            )));
        }
        if amp.iter().any(|a| !(a.is_finite() && *a > 0.0)) {
            return Err(PyValueError::new_err(
                "amplitude factors must be finite and positive",
            ));
        }
        let phs: Vec<f32> = match &phs {
            None => vec![0.0; nif * nant],
            Some(p) => {
                let p = p.as_array();
                if p.shape() != [nif, nant] {
                    return Err(PyValueError::new_err(format!(
                        "phs must be [nif, nant] = [{nif}, {nant}]"
                    )));
                }
                p.iter().cloned().collect()
            }
        };
        let amp: Vec<f32> = amp.iter().cloned().collect();
        py.detach(|| {
            let g = &mut self.ob.gains;
            for it in 0..g.ntime {
                for cif in 0..nif {
                    for ia in 0..nant {
                        let (a, p) = (amp[cif * nant + ia], phs[cif * nant + ia]);
                        if a == 1.0 && p == 0.0 {
                            continue;
                        }
                        let gi = g.idx(it, cif, ia);
                        g.amp[gi] *= a;
                        g.phs[gi] += p;
                        g.used[gi] = true;
                        g.nsol[gi] = g.nsol[gi].saturating_add(1);
                    }
                }
            }
            self.recalibrate();
        });
        self.changed();
        Ok(())
    }

    /// Replace the gain table's corrections and bad flags, each flat in
    /// `gains()` order [ntimes, nif, nant], and re-apply the calibration
    /// to the raw data (which is never modified, so this can be done
    /// any number of times). The "solved" marks are left as they are; a
    /// solved entry whose correction changes counts as one more
    /// correction there (`gains_solved`), so an export since an earlier
    /// snapshot includes the edit.
    /// This is how solutions edited by hand (corplot) are put back.
    fn set_gains(
        &mut self,
        py: Python<'_>,
        amp: PyReadonlyArray1<f32>,
        phs: PyReadonlyArray1<f32>,
        bad: PyReadonlyArray1<bool>,
    ) -> PyResult<()> {
        let n = self.ob.gains.amp.len();
        let (amp, phs, bad) = (amp.as_array(), phs.as_array(), bad.as_array());
        if amp.len() != n || phs.len() != n || bad.len() != n {
            return Err(PyValueError::new_err(format!(
                "amp, phs and bad must each have {n} entries (ntimes x nif x nant)"
            )));
        }
        if amp.iter().any(|a| !(a.is_finite() && *a > 0.0)) || phs.iter().any(|p| !p.is_finite()) {
            return Err(PyValueError::new_err(
                "gain amplitudes must be finite and positive, and phases finite",
            ));
        }
        let (amp, phs, bad): (Vec<f32>, Vec<f32>, Vec<bool>) = (
            amp.iter().cloned().collect(),
            phs.iter().cloned().collect(),
            bad.iter().cloned().collect(),
        );
        py.detach(|| {
            let g = &mut self.ob.gains;
            for gi in 0..n {
                if g.used[gi] && (g.amp[gi] != amp[gi] || g.phs[gi] != phs[gi]) {
                    g.nsol[gi] = g.nsol[gi].saturating_add(1);
                }
            }
            g.amp = amp;
            g.phs = phs;
            g.bad = bad;
            self.recalibrate();
        });
        self.changed();
        Ok(())
    }

    /// An independent deep copy: data, flags, gains, models, selection
    /// and the current map. Attributes set from Python (the provenance
    /// in `__dict__`) are not copied here; `Observation.copy()` does it.
    fn copy(&self, py: Python<'_>) -> CoreObservation {
        let (ob, mb) = py.detach(|| (self.ob.clone(), self.mb.clone()));
        CoreObservation { ob, mb, revision: self.revision }
    }

    // ---------------- editing / flagging ----------------

    /// Flag or unflag visibilities matching the given criteria
    /// (difmap flag/unflag). Antenna indices are global; time range in
    /// seconds since ref_mjd. Returns the number of rows affected.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (flag, tmin=None, tmax=None, baseline=None, station=None,
                        subarray=None, if_index=None, sel_chan=false))]
    fn edit(
        &mut self,
        py: Python<'_>,
        flag: bool,
        tmin: Option<f64>,
        tmax: Option<f64>,
        baseline: Option<(u32, u32)>,
        station: Option<u32>,
        subarray: Option<u32>,
        if_index: Option<usize>,
        sel_chan: bool,
    ) -> usize {
        let sel = EditSelection {
            time_range: match (tmin, tmax) {
                (None, None) => None,
                (a, b) => Some((a.unwrap_or(f64::MIN), b.unwrap_or(f64::MAX))),
            },
            baseline,
            station,
            subarray,
            if_index,
            sel_chan,
        };
        let n = py.detach(|| edit(&mut self.ob, &sel, flag));
        if n > 0 {
            self.changed();
        }
        n
    }

    /// Flag or unflag explicit row indices (interactive plot editing).
    #[pyo3(signature = (rows, flag, if_index=None, sel_chan=false))]
    fn edit_rows(
        &mut self,
        py: Python<'_>,
        rows: Vec<usize>,
        flag: bool,
        if_index: Option<usize>,
        sel_chan: bool,
    ) -> PyResult<()> {
        if rows.iter().any(|&r| r >= self.ob.nrow) {
            return Err(PyValueError::new_err("row index out of range"));
        }
        py.detach(|| edit_rows(&mut self.ob, &rows, if_index, sel_chan, flag));
        self.changed();
        Ok(())
    }

    /// Integration times per row (seconds).
    fn inttimes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_slice(py, &self.ob.inttime)
    }

    /// The FLAG column as a bool array [nrow, nctotal, npol]
    /// (MS convention: true = flagged). Written back by save_flags().
    fn flags<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<bool>>> {
        let (nrow, nctotal, npol) = (self.ob.nrow, self.ob.nctotal, self.ob.npol());
        Ok(PyArray1::from_slice(py, &self.ob.flag).reshape([nrow, nctotal, npol])?)
    }

    /// Replace the FLAG column wholesale (shape [nrow, nctotal, npol]).
    fn set_flags(&mut self, py: Python<'_>, flag: PyReadonlyArray3<bool>) -> PyResult<()> {
        let f = flag.as_array();
        let (nrow, nctotal, npol) = (self.ob.nrow, self.ob.nctotal, self.ob.npol());
        if f.shape() != [nrow, nctotal, npol] {
            return Err(PyValueError::new_err(format!(
                "flag shape {:?} != [{nrow}, {nctotal}, {npol}]",
                f.shape()
            )));
        }
        py.detach(|| {
            for (dst, src) in self.ob.flag.iter_mut().zip(f.iter()) {
                *dst = *src;
            }
        });
        // Deleted data (zero weight) stays flagged.
        for (i, v) in self.ob.vis.iter().enumerate() {
            if v.wt == 0.0 {
                self.ob.flag[i] = true;
            }
        }
        if let Some(mut stream) = self.ob.stream.take() {
            let rows: Vec<usize> = (0..nrow).collect();
            stream.rebuild_rows(&self.ob, &rows);
            self.ob.stream = Some(stream);
        }
        self.changed();
        Ok(())
    }

    /// The FLAG column restricted to `rows`, as [len(rows), nctotal,
    /// npol]. Cheap snapshot for interactive undo.
    fn flags_rows<'py>(
        &self,
        py: Python<'py>,
        rows: Vec<usize>,
    ) -> PyResult<Bound<'py, PyArray3<bool>>> {
        let (nctotal, npol) = (self.ob.nctotal, self.ob.npol());
        let stride = nctotal * npol;
        let mut out = Vec::with_capacity(rows.len() * stride);
        for &r in &rows {
            if r >= self.ob.nrow {
                return Err(PyValueError::new_err("row index out of range"));
            }
            out.extend_from_slice(&self.ob.flag[r * stride..(r + 1) * stride]);
        }
        Ok(PyArray1::from_vec(py, out).reshape([rows.len(), nctotal, npol])?)
    }

    /// Restore a `flags_rows()` snapshot. Deleted data (zero weight)
    /// stays flagged, and the derived stream is rebuilt for those rows
    /// only.
    fn set_flags_rows(
        &mut self,
        py: Python<'_>,
        rows: Vec<usize>,
        flag: PyReadonlyArray3<bool>,
    ) -> PyResult<()> {
        let (nctotal, npol) = (self.ob.nctotal, self.ob.npol());
        let stride = nctotal * npol;
        let f = flag.as_array();
        if f.shape() != [rows.len(), nctotal, npol] {
            return Err(PyValueError::new_err(format!(
                "flag shape {:?} != [{}, {nctotal}, {npol}]",
                f.shape(),
                rows.len()
            )));
        }
        for &r in &rows {
            if r >= self.ob.nrow {
                return Err(PyValueError::new_err("row index out of range"));
            }
        }
        let src: Vec<bool> = f.iter().copied().collect();
        py.detach(|| {
            for (k, &r) in rows.iter().enumerate() {
                let dst = &mut self.ob.flag[r * stride..(r + 1) * stride];
                dst.copy_from_slice(&src[k * stride..(k + 1) * stride]);
                for (i, v) in self.ob.vis[r * stride..(r + 1) * stride].iter().enumerate() {
                    if v.wt == 0.0 {
                        dst[i] = true;
                    }
                }
            }
            if let Some(mut stream) = self.ob.stream.take() {
                stream.rebuild_rows(&self.ob, &rows);
                self.ob.stream = Some(stream);
            }
        });
        self.changed();
        Ok(())
    }

    /// Number of flagged visibilities in the FLAG column.
    #[getter]
    fn nflagged(&self) -> usize {
        self.ob.flag.iter().filter(|&&f| f).count()
    }

    /// The full raw cube with the current calibrations applied:
    /// (vis[nrow, nctotal, npol] complex64, wt[nrow, nctotal, npol]).
    /// Flag state is preserved in the weight signs. Used by writers.
    ///
    /// Antenna gains and baseline (resoff) corrections are always
    /// applied. The accumulated phase-center shift is applied only if
    /// `apply_shift` is true; difmap's `wobs` likewise excludes shifts
    /// by default and re-applies them on reading a saved session.
    ///
    /// `rows`, (first, last + 1), gives only those rows.
    #[pyo3(signature = (apply_shift=false, rows=None))]
    fn calibrated_cube<'py>(
        &self,
        py: Python<'py>,
        apply_shift: bool,
        rows: Option<(usize, usize)>,
    ) -> PyResult<(
        Bound<'py, PyArray3<Complex32>>,
        Bound<'py, PyArray3<f32>>,
    )> {
        let ob = &self.ob;
        let (first, end) = rows.unwrap_or((0, ob.nrow));
        if first > end || end > ob.nrow {
            return Err(PyValueError::new_err("row index out of range"));
        }
        let (nrow, nctotal, npol) = (end - first, ob.nctotal, ob.npol());
        let ncell = nctotal * npol;
        let (vis, wt) = py.detach(|| {
            let mut vis = vec![Complex32::default(); nrow * ncell];
            let mut wt = vec![0.0f32; nrow * ncell];
            let calibrator = RowCalibrator::new(ob, apply_shift);
            vis.par_chunks_mut(ncell).zip(wt.par_chunks_mut(ncell)).enumerate().for_each(
                |(row, (vis, wt))| {
                    calibrator.row(first + row, |k, v| {
                        vis[k] = Complex32::new(v.re, v.im);
                        wt[k] = v.wt;
                    })
                },
            );
            (vis, wt)
        });
        Ok((
            PyArray1::from_vec(py, vis).reshape([nrow, nctotal, npol])?,
            PyArray1::from_vec(py, wt).reshape([nrow, nctotal, npol])?,
        ))
    }

    // ---------------- averaging ----------------

    /// The calibrated data averaged into integrations of `aver_time`
    /// seconds, as a new observation, and the row of it that each row
    /// went into. The weights add or, with `scatter`, come from the
    /// scatter of the averaged samples.
    #[pyo3(signature = (aver_time, scatter=false))]
    fn uvaver<'py>(
        &self,
        py: Python<'py>,
        aver_time: f64,
        scatter: bool,
    ) -> PyResult<(CoreObservation, Bound<'py, PyArray1<u32>>)> {
        let (ob, rows) = py.detach(|| uvaver(&self.ob, aver_time, scatter)).map_err(val_err)?;
        Ok((CoreObservation::around(ob), PyArray1::from_vec(py, rows)))
    }

    /// The calibrated data with every `nchan` adjacent channels of each
    /// IF averaged into one (0: all of them), using only the channels in
    /// `chlist` (none: all), as a new observation, and the channel of it
    /// that each channel went into (-1: left out).
    #[pyo3(signature = (nchan=0, chlist=vec![]))]
    fn chanaver<'py>(
        &self,
        py: Python<'py>,
        nchan: usize,
        chlist: Vec<(usize, usize)>,
    ) -> PyResult<(CoreObservation, Bound<'py, PyArray1<i64>>)> {
        let (ob, chans) = py.detach(|| chanaver(&self.ob, nchan, &chlist)).map_err(val_err)?;
        Ok((CoreObservation::around(ob), PyArray1::from_vec(py, chans)))
    }

    // ---------------- geometry / baseline corrections ----------------

    /// Shift the phase center by (east, north) radians (difmap shift).
    fn shift(&mut self, py: Python<'_>, east: f64, north: f64) {
        py.detach(|| shift(&mut self.ob, east, north));
        self.changed();
    }

    /// Undo all accumulated shifts (difmap unshift).
    fn unshift(&mut self, py: Python<'_>) {
        py.detach(|| unshift(&mut self.ob));
        self.changed();
    }

    /// The accumulated (east, north) shift in radians.
    #[getter]
    fn shift_total(&self) -> (f64, f64) {
        (self.ob.geom.east, self.ob.geom.north)
    }

    /// Solve for per-baseline amplitude/phase corrections against the
    /// current model (difmap resoff). Returns the number set.
    #[pyo3(signature = (baseline=None))]
    fn resoff(&mut self, py: Python<'_>, baseline: Option<(u32, u32)>) -> usize {
        let n = py.detach(|| resoff(&mut self.ob, baseline));
        if n > 0 {
            self.changed();
        }
        n
    }

    /// Undo all baseline corrections (difmap clroff).
    fn clroff(&mut self, py: Python<'_>) {
        py.detach(|| clroff(&mut self.ob));
        self.changed();
    }

    /// Baseline corrections as (baselines, amp[nbase, nif], phs).
    fn baseline_corrections<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Vec<(u32, u32)>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<f32>>,
    )> {
        match self.ob.bcor.as_ref() {
            None => Ok((
                Vec::new(),
                PyArray1::<f32>::zeros(py, 0, false).reshape([0, 0])?,
                PyArray1::<f32>::zeros(py, 0, false).reshape([0, 0])?,
            )),
            Some(b) => Ok((
                b.baselines().to_vec(),
                PyArray1::from_slice(py, &b.amp).reshape([b.nbase, b.nif])?,
                PyArray1::from_slice(py, &b.phs).reshape([b.nbase, b.nif])?,
            )),
        }
    }

    // ---------------- closure / spectra / sampling ----------------

    /// Closure phases (difmap cpplot). Returns a list of dicts, one per
    /// (triangle, IF), with time/phase/model/error arrays in radians.
    #[pyo3(signature = (triangle=None, if_index=None))]
    fn closure_phases<'py>(
        &self,
        py: Python<'py>,
        triangle: Option<(u32, u32, u32)>,
        if_index: Option<usize>,
    ) -> PyResult<Bound<'py, PyList>> {
        let series = py.detach(|| closure_phases(&self.ob, triangle, if_index));
        let out = PyList::empty(py);
        for s in series {
            let d = PyDict::new(py);
            d.set_item("triangle", s.tri)?;
            d.set_item("if_index", s.cif)?;
            d.set_item("time", PyArray1::from_vec(py, s.time))?;
            d.set_item("phase", PyArray1::from_vec(py, s.phase))?;
            d.set_item("model", PyArray1::from_vec(py, s.model))?;
            d.set_item("error", PyArray1::from_vec(py, s.error))?;
            out.append(d)?;
        }
        Ok(out)
    }

    /// Time-averaged spectrum of the current polarization selection
    /// (difmap specplot data).
    #[pyo3(signature = (baseline=None, tmin=None, tmax=None, calibrated=true))]
    fn spectrum<'py>(
        &self,
        py: Python<'py>,
        baseline: Option<(u32, u32)>,
        tmin: Option<f64>,
        tmax: Option<f64>,
        calibrated: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let range = match (tmin, tmax) {
            (None, None) => None,
            (a, b) => Some((a.unwrap_or(f64::MIN), b.unwrap_or(f64::MAX))),
        };
        let s = py.detach(|| spectrum(&self.ob, baseline, range, calibrated));
        let d = PyDict::new(py);
        d.set_item("chan", s.chan)?;
        d.set_item("freq", PyArray1::from_vec(py, s.freq))?;
        d.set_item("re", PyArray1::from_vec(py, s.re))?;
        d.set_item("im", PyArray1::from_vec(py, s.im))?;
        d.set_item("amp", PyArray1::from_vec(py, s.amp))?;
        d.set_item("wt", PyArray1::from_vec(py, s.wt))?;
        Ok(d)
    }

    /// Per-(integration, antenna) count of unflagged baseline-IFs
    /// (difmap tplot data), shape [ntimes, nant].
    fn sampling<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        let s = py.detach(|| sampling(&self.ob));
        Ok(PyArray1::from_vec(py, s).reshape([self.ob.ntimes, self.ob.antennas.len()])?)
    }

    /// Integration times of the observation (seconds since ref_mjd).
    fn times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.ob.times)
    }

    /// The scans of the observation as (first, last) integration index
    /// pairs, delimited by a gap of `scangap` seconds (0 = default).
    #[pyo3(signature = (scangap=0.0))]
    fn scans(&self, scangap: f64) -> Vec<(usize, usize)> {
        difmap_core::scans::scans(&self.ob, scangap)
    }

    /// The default scan-delimiting gap in seconds.
    #[getter]
    fn default_scangap(&self) -> f64 {
        difmap_core::scans::default_gap(&self.ob)
    }

    /// True where a self-cal solution was actually applied, in the same
    /// [ntimes, nif, nant] order as `gains()` (used when exporting
    /// calibration tables to tell solved from untouched gains).
    fn gains_used<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        PyArray1::from_vec(py, self.ob.gains.used.clone())
    }

    /// How many corrections have been applied at each entry, in the same
    /// [ntimes, nif, nant] order as `gains()`: compared with a snapshot,
    /// where a solution was applied after it.
    fn gains_solved<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.ob.gains.nsol)
    }

    /// Integration index of each row, `[nrow]`.
    fn time_index<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.ob.time_idx)
    }

    /// Gain table (amp[nt, nif, nant], phs, bad) copies.
    fn gains<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
    )> {
        let g = &self.ob.gains;
        Ok((
            PyArray1::from_slice(py, &g.amp),
            PyArray1::from_slice(py, &g.phs),
            PyArray1::from_vec(py, g.bad.clone()),
        ))
    }
}

fn slice<'a, T: numpy::Element, D: numpy::ndarray::Dimension>(
    array: &'a numpy::PyReadonlyArray<'_, T, D>,
) -> PyResult<&'a [T]> {
    array.as_slice().map_err(|_| PyValueError::new_err("the arrays must be C-contiguous"))
}

/// Every index must be below `width` (negative: unused).
fn check_index(index: &[i64], width: usize) -> PyResult<()> {
    match index.iter().any(|&i| i >= width as i64) {
        true => Err(PyValueError::new_err("index out of range")),
        false => Ok(()),
    }
}

/// Medians of picked values, NaN ignored: for every row of `values`
/// `[rows, width]` and every row of `index` `[cells, picks]` (negative:
/// unused), the median (NaN for none) and how many values there were,
/// both `[rows, cells]`. `lower`: the lower one of the middle two.
#[pyfunction]
fn gather_median<'py>(
    py: Python<'py>,
    values: Bound<'py, PyAny>,
    index: PyReadonlyArray2<i64>,
    lower: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyArray2<i64>>)> {
    fn run<'py, T: medians::Real + numpy::Element>(
        py: Python<'py>,
        values: &PyReadonlyArray2<T>,
        index: &PyReadonlyArray2<i64>,
        lower: bool,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyArray2<i64>>)> {
        let (width, picks) = (values.as_array().shape()[1], index.as_array().shape()[1]);
        let shape = [values.as_array().shape()[0], index.as_array().shape()[0]];
        let (values, index) = (slice(values)?, slice(index)?);
        check_index(index, width)?;
        let (mid, counts) = match width * picks {
            0 => (vec![T::NAN; shape[0] * shape[1]], vec![0; shape[0] * shape[1]]),
            _ => py.detach(|| medians::gather_median(values, width, index, picks, lower)),
        };
        let mid = PyArray1::from_vec(py, mid).reshape(shape)?.into_any();
        Ok((mid, PyArray1::from_vec(py, counts).reshape(shape)?))
    }
    match values.extract::<PyReadonlyArray2<f32>>() {
        Ok(values) => run(py, &values, &index, lower),
        Err(_) => run(py, &values.extract::<PyReadonlyArray2<f64>>()?, &index, lower),
    }
}

/// Noise of an image: (mean, rms, number) of its finite pixels, and of
/// those left after dropping, `niter` times at most, what is more than
/// `nsigma` rms from the mean.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn clipped_noise(
    py: Python<'_>,
    pixels: PyReadonlyArray2<f32>,
    nsigma: f64,
    niter: usize,
) -> PyResult<((f64, f64, usize), (f64, f64, usize))> {
    let pixels = slice(&pixels)?;
    let (all, kept) = py.detach(|| clipped_moments(pixels, nsigma, niter));
    Ok(((all.mean, all.rms, all.npix), (kept.mean, kept.rms, kept.npix)))
}

/// Every time bin's reference from the bins around it: the median, by
/// component, of its estimators `a v[first] + b v[second]` (tables
/// `[width, picks]`, negative: unused), and the sum of their inverse
/// variances; `real`, `imag` (NaN: no data) and `count` (samples) are
/// `[rows, width]`.
#[pyfunction]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn reference<'py>(
    py: Python<'py>,
    real: PyReadonlyArray2<f32>,
    imag: PyReadonlyArray2<f32>,
    count: PyReadonlyArray2<f32>,
    first: PyReadonlyArray2<i64>,
    second: PyReadonlyArray2<i64>,
    a: PyReadonlyArray2<f32>,
    b: PyReadonlyArray2<f32>,
) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f64>>)> {
    let (rows, width) = real.as_array().dim();
    let table = first.as_array().dim();
    if imag.as_array().dim() != (rows, width)
        || count.as_array().dim() != (rows, width)
        || table.0 != width
        || [second.as_array().dim(), a.as_array().dim(), b.as_array().dim()] != [table; 3]
    {
        return Err(PyValueError::new_err("array shapes differ"));
    }
    let est = Estimators {
        picks: table.1,
        first: slice(&first)?,
        second: slice(&second)?,
        a: slice(&a)?,
        b: slice(&b)?,
    };
    check_index(est.first, width)?;
    check_index(est.second, width)?;
    let (real, imag, count) = (slice(&real)?, slice(&imag)?, slice(&count)?);
    let (re, im, precision) = match width {
        0 => Default::default(),
        _ => py.detach(|| medians::reference(real, imag, count, width, &est)),
    };
    Ok((
        PyArray1::from_vec(py, re).reshape([rows, width])?,
        PyArray1::from_vec(py, im).reshape([rows, width])?,
        PyArray1::from_vec(py, precision).reshape([rows, width])?,
    ))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Rust crate version, not the difmapy release version: the Python package
    // takes `__version__` from pyproject.toml via importlib.metadata.
    m.add("__core_version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<CoreObservation>()?;
    m.add_function(wrap_pyfunction!(clipped_noise, m)?)?;
    m.add_function(wrap_pyfunction!(gather_median, m)?)?;
    m.add_function(wrap_pyfunction!(reference, m)?)?;
    Ok(())
}
