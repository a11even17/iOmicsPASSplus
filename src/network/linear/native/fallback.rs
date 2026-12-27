// dsyevr falls back to dstebz and dstein if the clustered roots won't separate
use super::{Dense, glasso, householder, tridiagonal};
use crate::math;
use anyhow::{Result, ensure};

const EPS: f64 = f64::EPSILON;
const SAFE: f64 = f64::MIN_POSITIVE;

pub(super) fn values(d: &[f64], e: &[f64]) -> Result<(Vec<f64>, Vec<usize>)> {
    let mut splits = Vec::new();
    let mut squares = Vec::with_capacity(e.len());
    let mut pivot = 1.0_f64;
    for (i, &off) in e.iter().enumerate() {
        let square = off * off;
        if (d[i] * d[i + 1]).abs().mul_add(EPS * EPS, SAFE) > square {
            splits.push(i + 1);
        } else {
            pivot = pivot.max(square);
        }
        squares.push(square);
    }
    splits.push(d.len());
    pivot *= SAFE;

    let mut w = d.to_vec();
    let mut start = 0;
    for &end in &splits {
        if end > start + 1 {
            bisect(
                &d[start..end],
                &e[start..end - 1],
                &squares[start..end - 1],
                pivot,
                &mut w[start..end],
            )?;
        }
        start = end;
    }
    Ok((w, splits))
}

fn bisect(d: &[f64], e: &[f64], squares: &[f64], pivot: f64, w: &mut [f64]) -> Result<()> {
    let n = d.len();
    let (mut lo, mut hi, mut prev) = (d[0], d[0], 0.);
    for (i, &x) in d.iter().enumerate() {
        let next = e.get(i).copied().unwrap_or(0.).abs();
        lo = lo.min(x - prev - next);
        hi = hi.max(x + prev + next);
        prev = next;
    }
    let pad = 2.1 * lo.abs().max(hi.abs()) * EPS;
    lo = (-pivot).mul_add(2.1, (-pad).mul_add(n as f64, lo));
    hi = pivot.mul_add(2.1, pad.mul_add(n as f64, hi));
    let tol = pivot.max(EPS * lo.abs().max(hi.abs()));
    let limit =
        ((math::ln(hi - lo + pivot) - math::ln(pivot)) / std::f64::consts::LN_2) as usize + 2;
    let mut intervals = vec![(lo, hi, 0, n, 0)];
    while let Some((lo, hi, first, last, depth)) = intervals.pop() {
        let mid = 0.5 * (lo + hi);
        if depth > 0 && hi - lo < tol.max(2. * EPS * lo.abs().max(hi.abs())) {
            w[first..last].fill(mid);
            continue;
        }
        ensure!(depth < limit, "eigenvalue bisection did not converge");
        // the sturm count gives the number of roots to the left of mid
        let mut count = 0;
        let mut p = d[0] - mid;
        for i in 0..n {
            if i > 0 {
                p = d[i] - squares[i - 1] / p - mid;
            }
            if p <= pivot {
                count += 1;
                p = p.min(-pivot);
            }
        }
        let split = count.clamp(first, last);
        if split > first {
            intervals.push((lo, mid, first, split, depth + 1));
        }
        if split < last {
            intervals.push((mid, hi, split, last, depth + 1));
        }
    }
    Ok(())
}

// dlagtf only needs one extra diagonal for rows that changed places
struct ShiftedLu {
    diag: Vec<f64>,
    upper: Vec<f64>,
    lower: Vec<f64>,
    second: Vec<f64>,
    swapped: Vec<bool>,
    tol: f64,
}

impl ShiftedLu {
    fn new(d: &[f64], e: &[f64], shift: f64) -> Self {
        let n = d.len();
        let mut diag: Vec<_> = d.iter().map(|x| x - shift).collect();
        let mut upper = e.to_vec();
        let mut lower = e.to_vec();
        let mut second = vec![0.; n - 2];
        let mut swapped = vec![false; n - 1];
        let mut scale = diag[0].abs() + upper[0].abs();
        for i in 0..n - 1 {
            let next =
                lower[i].abs() + diag[i + 1].abs() + upper.get(i + 1).copied().unwrap_or(0.).abs();
            let pivot = if diag[i] == 0. {
                0.
            } else {
                diag[i].abs() / scale
            };
            if lower[i].abs() / next <= pivot {
                scale = next;
                lower[i] /= diag[i];
                diag[i + 1] = (-lower[i]).mul_add(upper[i], diag[i + 1]);
            } else {
                swapped[i] = true;
                let mult = diag[i] / lower[i];
                diag[i] = lower[i];
                lower[i] = mult;
                let t = diag[i + 1];
                diag[i + 1] = (-mult).mul_add(t, upper[i]);
                upper[i] = t;
                if i + 2 < n {
                    second[i] = upper[i + 1];
                    upper[i + 1] = -mult * second[i];
                }
            }
        }
        let mut tol = diag
            .iter()
            .chain(&upper)
            .chain(&second)
            .map(|x| x.abs())
            .fold(0., f64::max)
            * (EPS / 2.);
        if tol == 0. {
            tol = EPS / 2.;
        }
        Self {
            diag,
            upper,
            lower,
            second,
            swapped,
            tol,
        }
    }

    fn solve(&self, x: &mut [f64]) {
        let n = x.len();
        for i in 0..n - 1 {
            if self.swapped[i] {
                x.swap(i, i + 1);
            }
            x[i + 1] = (-self.lower[i]).mul_add(x[i], x[i + 1]);
        }
        for i in (0..n).rev() {
            let mut y = x[i];
            if i + 1 < n {
                y = (-self.upper[i]).mul_add(x[i + 1], y);
            }
            if i + 2 < n {
                y = (-self.second[i]).mul_add(x[i + 2], y);
            }
            // dlagts perturbs a tiny pivot until the quotient fits
            let mut diag = self.diag[i];
            let mut step = self.tol.copysign(diag);
            while diag.abs() < 1. {
                if diag.abs() < SAFE {
                    if diag != 0. && y.abs() * SAFE <= diag.abs() {
                        y *= 1. / SAFE;
                        diag *= 1. / SAFE;
                        break;
                    }
                } else if y.abs() <= diag.abs() * (1. / SAFE) {
                    break;
                }
                diag += step;
                step *= 2.;
            }
            x[i] = y / diag;
        }
    }
}

fn largest(x: &[f64]) -> f64 {
    x.iter()
        .copied()
        .fold(0., |a, b| if b.abs() > a.abs() { b } else { a })
}

pub(super) fn eigen(d: &[f64], e: &[f64]) -> Result<(Vec<f64>, Dense)> {
    let (w, splits) = values(d, e)?;
    let mut vectors = Dense::zeros(d.len(), d.len());
    // dstein shares its random sequence across all the blocks
    let mut random = tridiagonal::random();
    let mut start = 0;
    for end in splits {
        if end == start + 1 {
            vectors[(start, start)] = 1.;
        } else {
            inverse_iteration(d, e, &w, start..end, &mut vectors, &mut random)?;
        }
        start = end;
    }
    Ok((w, vectors))
}

fn inverse_iteration(
    d: &[f64],
    e: &[f64],
    w: &[f64],
    block: std::ops::Range<usize>,
    vectors: &mut Dense,
    random: &mut impl FnMut() -> f64,
) -> Result<()> {
    let (start, end) = (block.start, block.end);
    let n = end - start;
    let diag = &d[start..end];
    let off = &e[start..end - 1];
    let mut norm = (diag[0].abs() + off[0].abs()).max(diag[n - 1].abs() + off[n - 2].abs());
    for i in 1..n - 1 {
        norm = norm.max(diag[i].abs() + off[i - 1].abs() + off[i].abs());
    }
    let threshold = (0.1 / n as f64).sqrt();
    let mut previous = 0.;
    let mut group = start;
    let mut x = vec![0.; n];
    for j in start..end {
        let mut shift = w[j];
        if j > start {
            let perturb = 10. * (EPS * shift).abs();
            if shift - previous < perturb {
                shift = previous + perturb;
            }
            if (shift - previous).abs() > 0.001 * norm {
                group = j;
            }
        }
        previous = shift;
        x.fill_with(&mut *random);
        let lu = ShiftedLu::new(diag, off, shift);
        let scale = n as f64 * norm * EPS.max(lu.diag[n - 1].abs());
        let mut hits = 0;
        for _ in 0..5 {
            let factor = scale / largest(&x).abs();
            for v in &mut x {
                *v *= factor;
            }
            lu.solve(&mut x);
            for i in group..j {
                let column = vectors.column(i);
                let z = &column.as_slice()[start..end];
                let projection = -glasso::dot(&x, z);
                glasso::add_scaled(&mut x, z, projection);
            }
            if largest(&x).abs() >= threshold {
                hits += 1;
                if hits == 3 {
                    break;
                }
            }
        }
        ensure!(hits == 3, "inverse iteration did not converge");
        let factor = (1. / householder::norm(&x)).copysign(largest(&x));
        for (i, &v) in x.iter().enumerate() {
            vectors[(start + i, j)] = v * factor;
        }
    }
    Ok(())
}
