// the all-eigenpairs path in dstemr, each split gets its own shifted ldl factorization
mod cluster;
mod refine;
mod representation;
mod vector;

use super::{Dense, dqds};
use anyhow::{Result, ensure};

const EPS: f64 = f64::EPSILON;

#[derive(Clone, Copy)]
struct Bounds {
    lower: f64,
    upper: f64,
}

impl Bounds {
    fn width(self) -> f64 {
        self.upper - self.lower
    }

    fn enclosing(rows: &[Self]) -> Self {
        rows.iter().copied().fold(rows[0], |a, b| Self {
            lower: a.lower.min(b.lower),
            upper: a.upper.max(b.upper),
        })
    }
}

struct Factors {
    d: Vec<f64>,
    l: Vec<f64>,
    shift: f64,
}

struct Roots {
    shifted: Vec<f64>,
    error: Vec<f64>,
    gap: Vec<f64>,
    values: Vec<f64>,
}

struct Problem<'a> {
    d: &'a [f64],
    e: &'a [f64],
    rows: Vec<Bounds>,
    bounds: Bounds,
    pivot: f64,
    relative: bool,
}

impl<'a> Problem<'a> {
    fn new(d: &'a [f64], e: &'a [f64]) -> Self {
        let mut prev = 0.;
        let mut max = 0_f64;
        let rows: Vec<_> = d
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let off = e.get(i).copied().unwrap_or(0.).abs();
                max = max.max(off);
                let radius = prev + off;
                prev = off;
                Bounds {
                    lower: x - radius,
                    upper: x + radius,
                }
            })
            .collect();
        let bounds = Bounds::enclosing(&rows);
        let pivot = f64::MIN_POSITIVE * (max * max).max(1.);
        let relative = relative_accuracy(d, e);
        Self {
            d,
            e,
            rows,
            bounds,
            pivot,
            relative,
        }
    }

    fn split(&self, i: usize) -> bool {
        let threshold = if self.relative {
            EPS * self.d[i].abs().sqrt() * self.d[i + 1].abs().sqrt()
        } else {
            EPS * self.bounds.width()
        };
        self.e[i].abs() <= threshold
    }
}

// dlarrr tests diagonal dominance after scaling the diagonal to unit magnitude
fn relative_accuracy(d: &[f64], e: &[f64]) -> bool {
    let min = (f64::MIN_POSITIVE / EPS).sqrt();
    let mut a = d[0].abs().sqrt();
    if a < min {
        return false;
    }
    let mut prev = 0.;
    for (v, &off) in d[1..].iter().zip(e) {
        let b = v.abs().sqrt();
        let weight = off.abs() / (a * b);
        if b < min || prev + weight >= 0.999 {
            return false;
        }
        a = b;
        prev = weight;
    }
    true
}

struct Transform<'a> {
    factors: &'a Factors,
    ld: Vec<f64>,
    lld: Vec<f64>,
    pivot: f64,
    diameter: f64,
}

impl<'a> Transform<'a> {
    fn new(factors: &'a Factors, pivot: f64, diameter: f64) -> Self {
        let ld: Vec<_> = factors
            .d
            .iter()
            .zip(&factors.l)
            .map(|(d, l)| d * l)
            .collect();
        let lld = ld.iter().zip(&factors.l).map(|(dl, l)| dl * l).collect();
        Self {
            factors,
            ld,
            lld,
            pivot,
            diameter,
        }
    }
}

impl Roots {
    fn separation(&self, i: usize) -> f64 {
        self.values[i + 1] - self.error[i + 1] - self.values[i] - self.error[i]
    }
}

impl Problem<'_> {
    fn block(&self, start: usize, end: usize, vectors: &mut Dense) -> Result<Vec<f64>> {
        let n = end - start;
        let diameter = Bounds::enclosing(&self.rows[start..end]).width();
        let (initial, mut roots) = self.initial(start, end)?;
        let mut work = vec![0.; 4 * n];
        // process a whole level before descending so neighboring clusters see the same updated gaps
        let mut level = vec![(0..n, initial)];
        let mut depth = 0;
        while !level.is_empty() {
            ensure!(
                depth <= self.d.len(),
                "eigenvalue clusters did not separate"
            );
            let mut next = Vec::new();
            for (range, factors) in level {
                let t = Transform::new(&factors, self.pivot, diameter);
                if depth != 0 {
                    t.refine(
                        &mut roots,
                        range.clone(),
                        (EPS.sqrt(), EPS.sqrt() * 0.005),
                        None,
                    )?;
                    if range.start > 0 {
                        let i = range.start - 1;
                        roots.gap[i] = roots.gap[i].max(roots.separation(i));
                    }
                    if range.end < n {
                        let i = range.end - 1;
                        roots.gap[i] = roots.gap[i].max(roots.separation(i));
                    }
                    for i in range.clone() {
                        roots.values[i] = roots.shifted[i] + factors.shift;
                    }
                }
                let mut first = range.start;
                for i in range.clone() {
                    if i + 1 != range.end && roots.gap[i] < 0.001 * roots.shifted[i].abs() {
                        continue;
                    }
                    if i == first {
                        let mut column = vectors.column_mut(start + i);
                        t.vector(
                            &mut roots,
                            i,
                            &mut column.as_mut_slice()[start..end],
                            &mut work,
                        )?;
                    } else {
                        let child = t.cluster(&mut roots, first..i + 1, self.bounds.lower)?;
                        next.push((first..i + 1, child));
                    }
                    first = i + 1;
                }
            }
            level = next;
            depth += 1;
        }
        if self.relative {
            let norm = self
                .d
                .iter()
                .chain(self.e)
                .map(|v| v.abs())
                .fold(0., f64::max);
            roots.polish(
                &self.d[start..end],
                &self.e[start..end - 1],
                self.pivot,
                norm,
            )?;
        }
        Ok(roots.values)
    }
}

pub(super) fn eigen(d: &[f64], e: &[f64]) -> Result<(Vec<f64>, Dense)> {
    let n = d.len();
    if n == 2 {
        return Ok(pair(d[0], e[0], d[1]));
    }
    // dstemr has its own scaling pass since the reduction can change the largest entry
    let norm = d.iter().chain(e).map(|v| v.abs()).fold(0., f64::max);
    let scale = super::tridiagonal::scaling(norm);
    if scale == 1. {
        return solve(d, e, scale);
    }
    let diag: Vec<_> = d.iter().map(|v| v * scale).collect();
    let off: Vec<_> = e.iter().map(|v| v * scale).collect();
    solve(&diag, &off, scale)
}

fn solve(d: &[f64], e: &[f64], scale: f64) -> Result<(Vec<f64>, Dense)> {
    let n = d.len();
    let problem = Problem::new(d, e);
    let mut vectors = Dense::zeros(n, n);
    let mut values = Vec::with_capacity(n);
    let mut start = 0;
    for end in 1..=n {
        if end != n && !problem.split(end - 1) {
            continue;
        }
        if end == start + 1 {
            values.push(d[start]);
            vectors[(start, start)] = 1.;
        } else {
            values.extend(problem.block(start, end, &mut vectors)?);
        }
        start = end;
    }
    if scale != 1. {
        for x in &mut values {
            *x *= 1. / scale;
        }
    }
    // keep the same tie order as dstemr for roots from different blocks
    for i in 0..n {
        let mut index = i;
        for j in i + 1..n {
            if values[j] < values[index] {
                index = j;
            }
        }
        if index != i {
            values.swap(i, index);
            vectors.swap_columns(i, index);
        }
    }
    Ok((values, vectors))
}

fn pair(a: f64, b: f64, c: f64) -> (Vec<f64>, Dense) {
    let (first, second) = super::sterf::pair(a, b, c);
    let gap = super::householder::length(a - c, b + b);
    let t = if a >= c { a - c + gap } else { a - c - gap };
    let (mut cos, mut sin) = if t.abs() > (b + b).abs() {
        let ratio = -(b + b) / t;
        let s = 1. / ratio.mul_add(ratio, 1.).sqrt();
        (ratio * s, s)
    } else if b == 0. {
        (1., 0.)
    } else {
        let ratio = -t / (b + b);
        let c = 1. / ratio.mul_add(ratio, 1.).sqrt();
        (c, ratio * c)
    };
    if (a + c >= 0.) == (a >= c) {
        (cos, sin) = (-sin, cos);
    }
    let mut z = Dense::from_column_slice(2, 2, &[-sin, cos, cos, sin]);
    if first < second {
        z.swap_columns(0, 1);
        (vec![first, second], z)
    } else {
        (vec![second, first], z)
    }
}
