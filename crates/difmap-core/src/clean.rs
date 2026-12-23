//! Högbom CLEAN, restore and map statistics.
//!
//! Port of difmap's mapclean.c and mapres.c. The cleanable area is the
//! inner quarter of the grid (so that the beam patch always covers it).
//! CLEAN windows are given in map coordinates (radians) and clipped to
//! the clean area.

use crate::grid::MapBeam;
use crate::model::{CmpType, ModComp};
use rayon::prelude::*;
use std::collections::HashMap;

const PARALLEL_PIXELS: usize = 256 * 256;

/// A rectangular CLEAN window in map coordinates (radians).
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub xmin: f64,
    pub xmax: f64,
    pub ymin: f64,
    pub ymax: f64,
}

/// Pixel-range window (inclusive).
#[derive(Clone, Copy, Debug)]
struct PixWin {
    xa: usize,
    xb: usize,
    ya: usize,
    yb: usize,
}

#[derive(thiserror::Error, Debug)]
pub enum CleanError {
    #[error("ridiculous clean gain: {0}")]
    BadGain(f32),
    #[error("invalid dirty beam supplied - run invert first")]
    BadBeam,
    #[error("all CLEAN windows lie outside the CLEAN area")]
    NoWindows,
}

pub struct CleanResult {
    /// Number of components subtracted.
    pub niter: usize,
    /// Total flux cleaned (Jy).
    pub cleaned_flux: f64,
    /// New delta components (also appended to the caller's tentative
    /// model). Components at the same pixel are merged.
    pub comps: Vec<ModComp>,
    /// True if stopped because the cutoff was reached.
    pub hit_cutoff: bool,
    /// True if stopped at the first negative component.
    pub hit_negative: bool,
}

/// Convert world-coordinate windows to pixel windows clipped to the
/// clean area; with no windows, the whole clean area is used.
fn pixel_windows(mb: &MapBeam, windows: &[Window]) -> Vec<PixWin> {
    let (nx, ny) = (mb.geom.nx, mb.geom.ny);
    let (ixmin, iymin) = (nx / 4, ny / 4);
    let (ixmax, iymax) = (nx - nx / 4 - 1, ny - ny / 4 - 1);
    if windows.is_empty() {
        return vec![PixWin {
            xa: ixmin,
            xb: ixmax,
            ya: iymin,
            yb: iymax,
        }];
    }
    let (xinc, yinc) = (mb.geom.xinc, mb.geom.yinc);
    let (xcent, ycent) = ((nx / 2) as f64, (ny / 2) as f64);
    let mut out = Vec::new();
    for w in windows {
        let (wxa, wxb) = if w.xmin <= w.xmax {
            (w.xmin, w.xmax)
        } else {
            (w.xmax, w.xmin)
        };
        let (wya, wyb) = if w.ymin <= w.ymax {
            (w.ymin, w.ymax)
        } else {
            (w.ymax, w.ymin)
        };
        let xa = (xcent + (wxa / xinc).round()).max(ixmin as f64);
        let xb = (xcent + (wxb / xinc).round()).min(ixmax as f64);
        let ya = (ycent + (wya / yinc).round()).max(iymin as f64);
        let yb = (ycent + (wyb / yinc).round()).min(iymax as f64);
        if xa <= xb && ya <= yb {
            out.push(PixWin {
                xa: xa as usize,
                xb: xb as usize,
                ya: ya as usize,
                yb: yb as usize,
            });
        }
    }
    out
}

/// Högbom CLEAN of the residual map (port of mapclean()).
///
/// `niter < 0` stops at the first negative component (|niter| max
/// iterations). The subtracted delta components are returned; the map
/// in `mb` becomes the updated residual map.
pub fn clean(
    mb: &mut MapBeam,
    windows: &[Window],
    niter: i32,
    gain: f32,
    cutoff: f32,
) -> Result<CleanResult, CleanError> {
    if gain <= 0.0 || gain > 1.0 {
        return Err(CleanError::BadGain(gain));
    }
    let (nx, ny) = (mb.geom.nx, mb.geom.ny);
    let (ixmin, iymin) = (nx / 4, ny / 4);
    let (ixmax, iymax) = (nx - nx / 4 - 1, ny - ny / 4 - 1);
    let wins = pixel_windows(mb, windows);
    if wins.is_empty() {
        return Err(CleanError::NoWindows);
    }
    let cutoff = cutoff.abs();
    let noneg = niter < 0;
    let maxcmp = niter.unsigned_abs() as usize;
    let cntr = nx / 2 + nx * (ny / 2);
    let bmax = mb.beam[cntr];
    if bmax == 0.0 {
        return Err(CleanError::BadBeam);
    }

    let mut comps: Vec<ModComp> = Vec::new();
    let mut by_pixel: HashMap<(i64, i64), usize> = HashMap::new();
    let mut ccsum = 0.0f64;
    let mut n = 0usize;
    let mut hit_cutoff = false;
    let mut hit_negative = false;

    while n < maxcmp {
        // Find the peak absolute residual within the windows.
        let mut maxabs = 0.0f32;
        let mut maxidx: Option<usize> = None;
        for w in &wins {
            let scan_row = |iy: usize| {
                let row = iy * nx;
                let mut peak = (0.0f32, usize::MAX);
                for ix in w.xa..=w.xb {
                    let v = mb.map[row + ix];
                    if v < -peak.0 || v > peak.0 {
                        peak = (v.abs(), row + ix);
                    }
                }
                peak
            };
            let first_peak = |a: (f32, usize), b: (f32, usize)| {
                if b.0 > a.0 || (b.0 == a.0 && b.1 < a.1) { b } else { a }
            };
            let peak = if (w.xb - w.xa + 1) * (w.yb - w.ya + 1) >= PARALLEL_PIXELS
                && rayon::current_num_threads() > 1 {
                (w.ya..=w.yb).into_par_iter().map(scan_row)
                    .reduce(|| (0.0, usize::MAX), first_peak)
            } else {
                (w.ya..=w.yb).map(scan_row).fold((0.0, usize::MAX), first_peak)
            };
            if peak.0 > maxabs {
                maxabs = peak.0;
                maxidx = Some(peak.1);
            }
        }
        let idx = match maxidx {
            Some(i) => i,
            None => break, // no flux left
        };
        let mut maxval = mb.map[idx] / bmax;
        if maxval.abs() <= cutoff {
            hit_cutoff = true;
            break;
        }
        if noneg && maxval < 0.0 {
            hit_negative = true;
            break;
        }
        maxval *= gain;

        // Subtract the scaled, shifted beam over the clean area.
        let (cx, cy) = ((idx % nx) as i64, (idx / nx) as i64);
        let beam = &mb.beam;
        let subtract_row = |(row, values): (usize, &mut [f32])| {
            let iy = iymin + row;
            let by = (iy as i64 - cy) + (ny / 2) as i64;
            let brow = by as usize * nx;
            let bxoff = (nx / 2) as i64 - cx;
            for ix in ixmin..=ixmax {
                let bx = (ix as i64 + bxoff) as usize;
                values[ix] -= beam[brow + bx] * maxval;
            }
        };
        let rows = &mut mb.map[iymin * nx..(iymax + 1) * nx];
        if (ixmax - ixmin + 1) * (iymax - iymin + 1) >= PARALLEL_PIXELS
            && rayon::current_num_threads() > 1 {
            rows.par_chunks_mut(nx).enumerate().for_each(subtract_row);
        } else {
            rows.chunks_mut(nx).enumerate().for_each(subtract_row);
        }

        n += 1;
        ccsum += maxval as f64;
        // Append/merge the delta component.
        let (px, py) = (cx - (nx / 2) as i64, cy - (ny / 2) as i64);
        match by_pixel.get(&(px, py)) {
            Some(&ci) => comps[ci].flux += maxval,
            None => {
                by_pixel.insert((px, py), comps.len());
                comps.push(ModComp::delta(
                    maxval,
                    (px as f64 * mb.geom.xinc) as f32,
                    (py as f64 * mb.geom.yinc) as f32,
                ));
            }
        }
    }

    Ok(CleanResult {
        niter: n,
        cleaned_flux: ccsum,
        comps,
        hit_cutoff,
        hit_negative,
    })
}

/// Convolution of two elliptical gaussians (Wild 1970); port of
/// gauconv(). Axes are FWHMs, angles in radians.
fn gauconv(
    min_a: f64,
    maj_a: f64,
    ang_a: f64,
    min_b: f64,
    maj_b: f64,
    ang_b: f64,
) -> (f64, f64, f64) {
    let (maj_a2, min_a2) = (maj_a * maj_a, min_a * min_a);
    let (maj_b2, min_b2) = (maj_b * maj_b, min_b * min_b);
    let sum7 = (maj_a2 - min_a2) * (2.0 * ang_a).sin() + (maj_b2 - min_b2) * (2.0 * ang_b).sin();
    let sum8 = (maj_a2 + min_a2) + (maj_b2 + min_b2);
    let sum9 = (maj_a2 - min_a2) * (2.0 * ang_a).cos() + (maj_b2 - min_b2) * (2.0 * ang_b).cos();
    let angle = if sum7.abs() == 0.0 && sum9.abs() == 0.0 {
        0.0
    } else {
        0.5 * sum7.atan2(sum9)
    };
    let sumvar = (sum7 * sum7 + sum9 * sum9).sqrt();
    let major = (0.5 * (sum8 + sumvar)).sqrt();
    let minor = (0.5 * (sum8 - sumvar)).abs().sqrt();
    (minor, major, angle)
}

/// Smooth the central nx/2 x ny/2 area with a fixed 3x3 mask (port of
/// res_smooth()).
fn res_smooth(map: &mut [f32], nx: usize, ny: usize) {
    const MASK: [[f32; 3]; 3] = [
        [0.0625, 0.125, 0.0625],
        [0.125, 0.25, 0.125],
        [0.0625, 0.125, 0.0625],
    ];
    let (xa, ya) = (nx / 4, ny / 4);
    let (xb, yb) = (3 * xa - 1, 3 * ya - 1);
    let src = map.to_vec();
    for iy in (ya + 1)..=(yb - 1) {
        for ix in (xa + 1)..=(xb - 1) {
            let mut sum = 0.0f32;
            for (my, mrow) in MASK.iter().enumerate() {
                for (mx, &m) in mrow.iter().enumerate() {
                    sum += src[(iy + my - 1) * nx + (ix + mx - 1)] * m;
                }
            }
            map[iy * nx + ix] = sum;
        }
    }
}

/// Restore the clean map: convolve the model with the elliptical
/// gaussian restoring beam and add it to the residual map (port of
/// mapres()). Only delta and gaussian components are restored; other
/// types are skipped, as in difmap.
///
/// `bmaj`/`bmin`/`bpa` in radians; `freq` (Hz) evaluates spectral
/// indices. Returns the restored map `[ny * nx]`.
#[allow(clippy::too_many_arguments)]
pub fn restore(
    mb: &MapBeam,
    comps: &[ModComp],
    bmaj: f64,
    bmin: f64,
    bpa: f64,
    no_residual: bool,
    do_smooth: bool,
    freq: f64,
) -> Vec<f32> {
    const NSIGMA: f64 = 4.5;
    let (nx, ny) = (mb.geom.nx, mb.geom.ny);
    let (xinc, yinc) = (mb.geom.xinc, mb.geom.yinc);
    let (bmin, bmaj) = if bmin > bmaj { (bmaj, bmin) } else { (bmin, bmaj) };
    let bfac = 1.0 / (256.0f64.ln()).sqrt();

    let mut cln: Vec<f32> = if no_residual {
        vec![0.0; nx * ny]
    } else {
        let mut m = mb.map.clone();
        if do_smooth {
            res_smooth(&mut m, nx, ny);
        }
        m
    };

    for cmp in comps {
        let (cmin, cmaj, cpa) = match cmp.ctype {
            CmpType::Delta => (bmin, bmaj, bpa),
            CmpType::Gaussian => gauconv(
                bmin,
                bmaj,
                bpa,
                (cmp.ratio * cmp.major) as f64,
                cmp.major as f64,
                cmp.phi as f64,
            ),
            _ => continue, // only delta/gaussian supported (as in difmap)
        };
        // Scale factor for Jy/beam.
        let mut flux = cmp.flux as f64 * bmaj * bmin / (cmin * cmaj);
        if cmp.spcind != 0.0 {
            flux *= (freq / cmp.freq0 as f64).powf(cmp.spcind as f64);
        }
        // FWHM -> standard deviations.
        let (cmin, cmaj) = (cmin * bfac, cmaj * bfac);
        let minfac = 0.5 / (cmin * cmin);
        let majfac = 0.5 / (cmaj * cmaj);
        let xminor = xinc * cpa.cos();
        let yminor = -yinc * cpa.sin();
        let xmajor = xinc * cpa.sin();
        let ymajor = yinc * cpa.cos();
        let modx = nx as f64 / 2.0 + cmp.x as f64 / xinc;
        let mody = ny as f64 / 2.0 + cmp.y as f64 / yinc;
        // The pixel box of the component, clipped to the map: difmap's integer arithmetic, carried in f64.
        // Cast to usize, a box wholly before the map (a modelfit component that wandered 100 arcsec east)
        // wrapped its clipped upper end to ~1.8e19 and the loop ran for ever without touching a pixel; a
        // huge or non-finite size overflowed the same way. Such a component contributes nothing.
        let (nxpix, nypix) = ((NSIGMA * cmaj / xinc).trunc(), (NSIGMA * cmaj / yinc).trunc());
        let (imodx, imody) = (modx.trunc(), mody.trunc());
        let bounds = [imodx - nxpix, imodx + nxpix, imody - nypix, imody + nypix];
        if !(bounds.iter().all(|b| b.is_finite()) && flux.is_finite()) {
            continue;
        }
        let (xa, xb) = (bounds[0].max(0.0), bounds[1].min((nx - 1) as f64));
        let (ya, yb) = (bounds[2].max(0.0), bounds[3].min((ny - 1) as f64));
        if xa > xb || ya > yb {
            continue; // the box misses the map
        }
        let (xa, xb, ya, yb) = (xa as usize, xb as usize, ya as usize, yb as usize);
        let argmax = 0.5 * NSIGMA * NSIGMA;
        for iy in ya..=yb {
            let fy = mody - iy as f64;
            let row = iy * nx;
            for ix in xa..=xb {
                let fx = modx - ix as f64;
                let minor = xminor * fx + yminor * fy;
                let major = xmajor * fx + ymajor * fy;
                let arg = minfac * minor * minor + majfac * major * major;
                if arg < argmax {
                    cln[row + ix] += (flux * (-arg).exp()) as f32;
                }
            }
        }
    }
    cln
}

/// Statistics of the inner (cleanable) map area: (min, max, mean, rms)
/// and the pixel indexes of the extrema. Port of mapstats() behavior.
pub struct MapStats {
    pub min: f32,
    pub max: f32,
    pub mean: f64,
    pub rms: f64,
    pub minpos: (usize, usize),
    pub maxpos: (usize, usize),
}

pub fn map_stats(map: &[f32], nx: usize, ny: usize) -> MapStats {
    // The same region difmap's mapstats() uses: the inner quarter,
    // i.e. the area that CLEAN can reach.
    let (ixmin, iymin) = (nx / 4, ny / 4);
    let (ixmax, iymax) = (nx - nx / 4 - 1, ny - ny / 4 - 1);
    let mut min = f32::MAX;
    let mut max = f32::MIN;
    let mut minpos = (0, 0);
    let mut maxpos = (0, 0);
    let mut sum = 0.0f64;
    let mut npix = 0usize;
    for iy in iymin..=iymax {
        for ix in ixmin..=ixmax {
            let v = map[iy * nx + ix];
            if v < min {
                min = v;
                minpos = (ix, iy);
            }
            if v > max {
                max = v;
                maxpos = (ix, iy);
            }
            sum += v as f64;
            npix += 1;
        }
    }
    let mean = sum / npix as f64;
    // Second pass about the mean, as difmap does: the one-pass
    // sum(v^2)/n - mean^2 form cancels catastrophically when the rms is
    // small compared with the mean, and can even go negative.
    let mut sumsq = 0.0f64;
    for iy in iymin..=iymax {
        for ix in ixmin..=ixmax {
            let d = map[iy * nx + ix] as f64 - mean;
            sumsq += d * d;
        }
    }
    MapStats {
        min,
        max,
        mean,
        rms: (sumsq / npix as f64).sqrt(),
        minpos,
        maxpos,
    }
}

/// Mean and standard deviation of pixels, and how many there were.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Moments {
    pub mean: f64,
    pub rms: f64,
    pub npix: usize,
}

/// The moments of the finite pixels, all of them and after clipping:
/// pixels further than `nsigma` rms from the mean are dropped and the
/// rest measured again, until nothing changes, or `niter` times, or
/// fewer than 16 would be left.
pub fn clipped_moments(pixels: &[f32], nsigma: f64, niter: usize) -> (Moments, Moments) {
    let measure = |centre: f64, limit: f64| {
        // Sums about the centre, which is near the mean: nothing to cancel.
        let chunks: Vec<(usize, f64, f64)> = pixels
            .par_chunks(1 << 16)
            .map(|chunk| {
                let (mut n, mut sum, mut square) = (0usize, 0.0f64, 0.0f64);
                for &p in chunk {
                    let d = f64::from(p) - centre;
                    if d.abs() < limit {
                        n += 1;
                        sum += d;
                        square += d * d;
                    }
                }
                (n, sum, square)
            })
            .collect();
        // Added up in order: the same result however many threads there are.
        let (n, sum, square) =
            chunks.iter().fold((0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
        let count = n.max(1) as f64;
        let shift = sum / count;
        Moments { mean: centre + shift, rms: (square / count - shift * shift).max(0.0).sqrt(), npix: n }
    };
    let rough = measure(0.0, f64::INFINITY);
    let all = measure(rough.mean, f64::INFINITY);
    let mut kept = all;
    for _ in 0..niter {
        if kept.rms <= 0.0 {
            break;
        }
        let next = measure(kept.mean, nsigma * kept.rms);
        if next.npix < 16 {
            return (all, Moments { npix: next.npix, ..kept });
        }
        if next == kept {
            break;
        }
        kept = next;
    }
    (all, kept)
}
