//! Medians of picked cells: the inner loops of the outlier flagger
//! (`difmapy.outliers`), which takes millions of medians of a handful of
//! values each. NaN marks missing data throughout.

use rayon::prelude::*;

/// The floating-point types the grids come in.
pub trait Real: Copy + PartialOrd + Send + Sync {
    const NAN: Self;
    fn middle(a: Self, b: Self) -> Self;
}
impl Real for f32 {
    const NAN: Self = f32::NAN;
    fn middle(a: Self, b: Self) -> Self {
        0.5 * (a + b)
    }
}
impl Real for f64 {
    const NAN: Self = f64::NAN;
    fn middle(a: Self, b: Self) -> Self {
        0.5 * (a + b)
    }
}

/// The median of `values` (no NaN; reordered), or the lower one of the
/// middle two. NaN for none.
fn median<T: Real>(values: &mut [T], lower: bool) -> T {
    let n = values.len();
    if n == 0 {
        return T::NAN;
    }
    let order = |a: &T, b: &T| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
    let (below, &mut mid, _) = values.select_nth_unstable_by(n / 2, order);
    if n % 2 == 1 {
        return mid;
    }
    // An even number: the other middle value is the largest one below.
    let other = below.iter().copied().max_by(order).unwrap_or(mid);
    if lower {
        other
    } else {
        T::middle(other, mid)
    }
}

/// How many rows of so many values each make a task worth a thread.
fn rows_per_task(work: usize) -> usize {
    (16384 / work.max(1)).max(1)
}

/// For every row of `values` (`width` long) and every row of `index`
/// (`picks` long, negative: unused), the median of the values picked and
/// how many there are.
pub fn gather_median<T: Real>(
    values: &[T],
    width: usize,
    index: &[i64],
    picks: usize,
    lower: bool,
) -> (Vec<T>, Vec<i64>) {
    values
        .par_chunks(width)
        .with_min_len(rows_per_task(index.len()))
        .flat_map_iter(|row| {
            let mut buffer = Vec::with_capacity(picks);
            index.chunks(picks).map(move |cell| {
                buffer.clear();
                buffer.extend(
                    cell.iter()
                        .filter_map(|&i| usize::try_from(i).ok())
                        .map(|i| row[i])
                        .filter(|x| x.partial_cmp(x).is_some()),
                );
                (median(&mut buffer, lower), buffer.len() as i64)
            })
        })
        .unzip()
}

/// The linear estimators of every time bin, `picks` per bin:
/// `a v[first] + b v[second]`, unused with a negative `first`, of one
/// term with a negative `second`.
pub struct Estimators<'a> {
    pub picks: usize,
    pub first: &'a [i64],
    pub second: &'a [i64],
    pub a: &'a [f32],
    pub b: &'a [f32],
}

/// The reference of every bin of every row (`width` bins): the
/// component-wise median of its estimators, and the sum of their inverse
/// variances in units of one sample's, with `count` samples in a bin.
pub fn reference(
    re: &[f32],
    im: &[f32],
    count: &[f32],
    width: usize,
    est: &Estimators,
) -> (Vec<f32>, Vec<f32>, Vec<f64>) {
    let bins: Vec<(f32, (f32, f64))> = re
        .par_chunks(width)
        .zip(im.par_chunks(width))
        .zip(count.par_chunks(width))
        .with_min_len(rows_per_task(est.first.len()))
        .flat_map_iter(|((re, im), count)| {
            let mut along = Vec::with_capacity(est.picks);
            let mut across = Vec::with_capacity(est.picks);
            // (value, variance) of a bin, if it has data.
            let term = move |i: i64, c: f32| {
                let i = usize::try_from(i).ok()?;
                (re[i].is_finite() && count[i] > 0.0)
                    .then(|| (c * re[i], c * im[i], f64::from(c * c / count[i])))
            };
            (0..width).map(move |t| {
                along.clear();
                across.clear();
                let mut precision = 0.0;
                for m in t * est.picks..(t + 1) * est.picks {
                    let Some(mut sum) = term(est.first[m], est.a[m]) else { continue };
                    if est.second[m] >= 0 {
                        let Some(other) = term(est.second[m], est.b[m]) else { continue };
                        sum = (sum.0 + other.0, sum.1 + other.1, sum.2 + other.2);
                    }
                    along.push(sum.0);
                    across.push(sum.1);
                    precision += 1.0 / sum.2;
                }
                (median(&mut along, false), (median(&mut across, false), precision))
            })
        })
        .collect();
    let (along, rest): (Vec<f32>, Vec<(f32, f64)>) = bins.into_iter().unzip();
    let (across, precision) = rest.into_iter().unzip();
    (along, across, precision)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn medians_skip_missing_values_and_unused_picks() {
        let nan = f64::NAN;
        let values = [3.0, 1.0, nan, 2.0, 10.0, nan, nan, nan];
        let index = [0, 1, 2, 3, 0, 1, -1, 2, 2, -1, -1, -1];
        let (mid, n) = gather_median(&values, 4, &index, 4, false);
        assert_eq!(n, [3, 2, 0, 1, 1, 0]);
        assert_eq!(mid[..2], [2.0, 2.0]);
        assert!(mid[2].is_nan() && mid[5].is_nan());
        assert_eq!(gather_median(&values, 4, &index, 4, true).0[1], 1.0);
    }

    #[test]
    fn a_bin_is_estimated_from_its_neighbours() {
        let (re, im) = ([1.0, 9.0, 3.0], [0.0, 9.0, 2.0]);
        let est = Estimators {
            picks: 1,
            first: &[-1, 0, 0],
            second: &[-1, 2, -1],
            a: &[0.0, 0.5, 1.0],
            b: &[0.0, 0.5, 0.0],
        };
        let (x, y, p) = reference(&re, &im, &[4.0; 3], 3, &est);
        assert!(x[0].is_nan() && p[0] == 0.0);
        assert_eq!((x[1], y[1], p[1]), (2.0, 1.0, 8.0));
        assert_eq!((x[2], y[2], p[2]), (1.0, 0.0, 4.0));
    }
}
