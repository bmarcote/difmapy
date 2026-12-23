//! Averaging in time and in frequency.
//!
//! What is averaged is the data as calibrated - antenna gains, baseline
//! corrections and the accumulated shift applied - and the result is a
//! new, uncalibrated observation. The rows are calibrated as they are
//! summed, so nothing the size of the data is held besides the result.

use crate::geom::BaselineCor;
use crate::obs::{Antenna, IfBand, ObsError, Observation};
use crate::stokes::Cvis;
use rayon::prelude::*;

/// Applies the current corrections to whole rows of the raw cube.
///
/// The accumulated shift is evaluated at each channel's own frequency,
/// whereas the stream applies it at the IF's effective frequency.
pub struct RowCalibrator<'a> {
    ob: &'a Observation,
    /// IF and frequency of each global channel.
    channels: Vec<(usize, f64)>,
    bcor: Option<&'a BaselineCor>,
    shift: Option<(f64, f64)>,
}

impl<'a> RowCalibrator<'a> {
    pub fn new(ob: &'a Observation, apply_shift: bool) -> Self {
        let mut channels = Vec::with_capacity(ob.nctotal);
        for (cif, band) in ob.ifs.iter().enumerate() {
            channels.extend((0..band.nchan).map(|ch| (cif, band.chan_freq(ch))));
        }
        let (east, north) = (ob.geom.east, ob.geom.north);
        RowCalibrator {
            ob,
            channels,
            bcor: ob.bcor.as_ref().filter(|b| !b.is_identity()),
            shift: (apply_shift && (east != 0.0 || north != 0.0)).then_some((east, north)),
        }
    }

    /// The calibrated samples of `row`, `[nctotal * npol]`, handed to
    /// `sample` as (index in the row, visibility) with difmap's signed
    /// weights: negative where flagged, or where a gain is bad.
    #[inline]
    pub fn row(&self, row: usize, mut sample: impl FnMut(usize, Cvis)) {
        let ob = self.ob;
        let gains = &ob.gains;
        let npol = ob.npol();
        let it = ob.time_idx[row] as usize;
        let (a1, a2) = (ob.ant1[row] as usize, ob.ant2[row] as usize);
        let (us, vs) = (ob.uvw[row * 3], ob.uvw[row * 3 + 1]);
        let base = row * ob.nctotal * npol;
        for (gc, &(cif, freq)) in self.channels.iter().enumerate() {
            let ia = gains.idx(it, cif, a1);
            let ib = gains.idx(it, cif, a2);
            let mut ampcor = gains.amp[ia] * gains.amp[ib];
            let mut phscor = gains.phs[ia] - gains.phs[ib];
            if let Some(bc) = self.bcor {
                if let Some(k) = bc.index(ob.ant1[row], ob.ant2[row], cif) {
                    ampcor *= bc.amp[k];
                    phscor += bc.phs[k];
                }
            }
            if let Some((east, north)) = self.shift {
                phscor += (std::f64::consts::TAU * (us * freq * east + vs * freq * north)) as f32;
            }
            let bad = gains.bad[ia] || gains.bad[ib];
            let corrected = ampcor != 1.0 || phscor != 0.0;
            let (s, c) = if corrected { phscor.sin_cos() } else { (0.0, 1.0) };
            for k in gc * npol..(gc + 1) * npol {
                let mut v = ob.vis[base + k];
                if corrected && v.wt != 0.0 {
                    (v.re, v.im) = (ampcor * (v.re * c - v.im * s), ampcor * (v.re * s + v.im * c));
                    v.wt /= ampcor * ampcor;
                }
                if ob.flag[base + k] || bad {
                    v.wt = -v.wt;
                }
                sample(k, v);
            }
        }
    }
}

/// Running sums over the inputs of one output sample.
#[derive(Clone, Copy, Default)]
struct Sums {
    wt: f64,
    re: f64,
    im: f64,
}

impl Sums {
    #[inline]
    fn add(&mut self, v: Cvis, wt: f32) {
        let wt = f64::from(wt);
        self.wt += wt;
        self.re += wt * f64::from(v.re);
        self.im += wt * f64::from(v.im);
    }

    /// The weighted mean, weighing as much as its inputs together.
    #[inline]
    fn mean(&self) -> Cvis {
        if self.wt > 0.0 {
            Cvis {
                re: (self.re / self.wt) as f32,
                im: (self.im / self.wt) as f32,
                wt: self.wt as f32,
            }
        } else {
            Cvis::default()
        }
    }
}

/// Unweighted sums, for the scatter of the inputs about their mean.
#[derive(Clone, Copy, Default)]
struct Scatter {
    n: u32,
    re: f64,
    im: f64,
    square: f64,
}

impl Scatter {
    #[inline]
    fn add(&mut self, v: Cvis) {
        let (re, im) = (f64::from(v.re), f64::from(v.im));
        self.n += 1;
        self.re += re;
        self.im += im;
        self.square += re * re + im * im;
    }

    /// n / variance about `mean`, or None where that says nothing.
    #[inline]
    fn weight(&self, mean: Cvis) -> Option<f32> {
        let (re, im) = (f64::from(mean.re), f64::from(mean.im));
        let n = f64::from(self.n);
        let sum = self.square - 2.0 * (re * self.re + im * self.im) + n * (re * re + im * im);
        (self.n > 1 && sum > 0.0).then(|| (n * (n - 1.0) / sum) as f32)
    }
}

/// The metadata of one averaged row.
struct RowMean {
    uvw: [f64; 3],
    inttime: f32,
    /// Sums over the row's inputs: data weight, weight x time, time, number.
    wt: f64,
    wt_time: f64,
    time: f64,
    n: usize,
}

/// An observation like `ob` (its source, antennas and polarizations),
/// not calibrated yet, holding other data.
#[allow(clippy::too_many_arguments)]
fn like(
    ob: &Observation,
    ifs: Vec<IfBand>,
    time: Vec<f64>,
    inttime: Vec<f32>,
    ant1: Vec<u32>,
    ant2: Vec<u32>,
    uvw: Vec<f64>,
    vis: Vec<Cvis>,
    flag: Vec<bool>,
) -> Result<Observation, ObsError> {
    let free = |a: &Antenna| Antenna { fixed: false, weight: 1.0, ..a.clone() };
    let antennas = ob.antennas.iter().map(free).collect();
    let (source, pols) = (ob.source.clone(), ob.pols.clone());
    Observation::new(
        source, antennas, ifs, pols, time, inttime, ant1, ant2, uvw, vis, flag, ob.ref_mjd,
    )
}

/// Average the data into integrations of `width` seconds (difmap uvaver).
///
/// Flagged samples stay out of the averages; an output sample without a
/// good input is deleted. The weights add or, with `scatter`, come from
/// the scatter of the averaged samples. Also returns the output row each
/// input row went into.
pub fn uvaver(ob: &Observation, width: f64, scatter: bool) -> Result<(Observation, Vec<u32>), ObsError> {
    if !(width > 0.0) {
        return Err(ObsError::Invalid("aver_time must be positive".into()));
    }
    // The rows of each output row together: by time bin, then baseline.
    let bin = |row: usize| (ob.time[row] / width).floor() as i64;
    let mut order: Vec<usize> = (0..ob.nrow).collect();
    order.par_sort_by_key(|&row| (bin(row), ob.ant1[row], ob.ant2[row]));
    let groups: Vec<&[usize]> = order
        .chunk_by(|&a, &b| (bin(a), ob.ant1[a], ob.ant2[a]) == (bin(b), ob.ant1[b], ob.ant2[b]))
        .collect();

    let calibrator = RowCalibrator::new(ob, true);
    let ncell = ob.nctotal * ob.npol();
    let mut vis = vec![Cvis::default(); groups.len() * ncell];
    let means: Vec<RowMean> = vis
        .par_chunks_mut(ncell)
        .zip(&groups)
        .map_init(
            || (vec![Sums::default(); ncell], vec![Scatter::default(); if scatter { ncell } else { 0 }]),
            |(sums, spread), (out, rows)| {
                sums.fill(Sums::default());
                spread.fill(Scatter::default());
                let mut mean = RowMean { uvw: [0.0; 3], inttime: 0.0, wt: 0.0, wt_time: 0.0, time: 0.0, n: rows.len() };
                let mut plain = [0.0f64; 3];
                for &row in *rows {
                    let mut wt = 0.0f64;
                    calibrator.row(row, |k, v| {
                        if v.wt > 0.0 {
                            wt += f64::from(v.wt);
                            sums[k].add(v, v.wt);
                            if let Some(s) = spread.get_mut(k) {
                                s.add(v);
                            }
                        }
                    });
                    for axis in 0..3 {
                        mean.uvw[axis] += wt * ob.uvw[row * 3 + axis];
                        plain[axis] += ob.uvw[row * 3 + axis];
                    }
                    mean.inttime += ob.inttime[row];
                    mean.wt += wt;
                    mean.wt_time += wt * ob.time[row];
                    mean.time += ob.time[row];
                }
                // By the data weights; a plain mean where all is flagged.
                for axis in 0..3 {
                    mean.uvw[axis] = if mean.wt > 0.0 { mean.uvw[axis] / mean.wt } else { plain[axis] / mean.n as f64 };
                }
                for (k, (out, sum)) in out.iter_mut().zip(sums.iter()).enumerate() {
                    *out = sum.mean();
                    if let Some(wt) = spread.get(k).and_then(|s| s.weight(*out)) {
                        out.wt = wt;
                    }
                }
                mean
            },
        )
        .collect();

    // Every baseline of a bin gets *exactly* the same time: the core
    // identifies integrations by equal times, and a mean per baseline
    // would differ in the last bits, making each baseline an integration
    // of its own (which would quietly break per-integration
    // self-calibration and closure phases).
    let mut time = Vec::with_capacity(groups.len());
    let mut first = 0;
    for same_bin in groups.chunk_by(|a, b| bin(a[0]) == bin(b[0])) {
        let of_bin = &means[first..first + same_bin.len()];
        first += same_bin.len();
        let sum = |f: fn(&RowMean) -> f64| of_bin.iter().map(f).sum::<f64>();
        let wt = sum(|m| m.wt);
        let t = if wt > 0.0 { sum(|m| m.wt_time) / wt } else { sum(|m| m.time) / sum(|m| m.n as f64) };
        time.extend(std::iter::repeat_n(t, same_bin.len()));
    }

    let mut row_map = vec![0u32; ob.nrow];
    for (new, rows) in groups.iter().enumerate() {
        for &row in *rows {
            row_map[row] = new as u32;
        }
    }
    let new = like(
        ob,
        ob.ifs.clone(),
        time,
        means.iter().map(|m| m.inttime).collect(),
        groups.iter().map(|rows| ob.ant1[rows[0]]).collect(),
        groups.iter().map(|rows| ob.ant2[rows[0]]).collect(),
        means.iter().flat_map(|m| m.uvw).collect(),
        vis,
        Vec::new(), // a zero weight is a flag
    )?;
    Ok((new, row_map))
}

/// Average every `nchan` adjacent channels of each IF into one (0: all
/// of them), using only the channels in the inclusive ranges `chlist`
/// (none: all).
///
/// The weights add. A sample is good if any of its inputs was; one whose
/// inputs were all flagged keeps the average of those, flagged, so that
/// unflagging can bring it back. Also returns the output channel each
/// input channel went into, -1 where it was left out.
pub fn chanaver(
    ob: &Observation,
    nchan: usize,
    chlist: &[(usize, usize)],
) -> Result<(Observation, Vec<i64>), ObsError> {
    let mut used = vec![chlist.is_empty(); ob.nctotal];
    for &(a, b) in chlist {
        if a > b || b >= ob.nctotal {
            return Err(ObsError::Invalid(format!(
                "invalid channel range {a}-{b} (there are {} channels)",
                ob.nctotal
            )));
        }
        used[a..=b].fill(true);
    }
    let mut ifs: Vec<IfBand> = Vec::with_capacity(ob.nif());
    let mut chan_map = Vec::with_capacity(ob.nctotal);
    let mut coff = 0;
    for (cif, band) in ob.ifs.iter().enumerate() {
        let n = if nchan == 0 { band.nchan } else { nchan.min(band.nchan) };
        if band.nchan % n != 0 {
            return Err(ObsError::Invalid(format!(
                "IF {} has {} channels, which cannot be averaged in groups of {n}: the averaged channels \
                 must stay equally spaced, so use a divisor of the number of channels",
                cif + 1,
                band.nchan
            )));
        }
        chan_map.extend((0..band.nchan).map(|ch| if used[band.coff + ch] { (coff + ch / n) as i64 } else { -1 }));
        ifs.push(IfBand {
            // The centre of the first output channel, and the new spacing.
            freq: band.freq + 0.5 * (n - 1) as f64 * band.df,
            df: band.df * n as f64,
            nchan: band.nchan / n,
            coff,
        });
        coff += band.nchan / n;
    }

    let calibrator = RowCalibrator::new(ob, true);
    let npol = ob.npol();
    let ncell = coff * npol;
    let mut vis = vec![Cvis::default(); ob.nrow * ncell];
    vis.par_chunks_mut(ncell).enumerate().for_each_init(
        || vec![[Sums::default(); 2]; ncell], // of the good inputs, and of the flagged ones
        |sums, (row, out)| {
            sums.fill([Sums::default(); 2]);
            calibrator.row(row, |k, v| {
                let to = chan_map[k / npol];
                if to >= 0 && v.wt != 0.0 {
                    sums[to as usize * npol + k % npol][usize::from(v.wt < 0.0)].add(v, v.wt.abs());
                }
            });
            for (out, [good, flagged]) in out.iter_mut().zip(sums.iter()) {
                *out = if good.wt > 0.0 {
                    good.mean()
                } else {
                    let mean = flagged.mean();
                    Cvis { wt: -mean.wt, ..mean }
                };
            }
        },
    );
    let new = like(
        ob,
        ifs,
        ob.time.clone(),
        ob.inttime.clone(),
        ob.ant1.clone(),
        ob.ant2.clone(),
        ob.uvw.clone(),
        vis,
        Vec::new(), // the sign of the weights
    )?;
    Ok((new, chan_map))
}
