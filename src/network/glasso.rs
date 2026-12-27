// coordinate descent and convergence checks follow huge 2.0.1, see THIRD_PARTY.md
use super::Dense;
use crate::math;
use anyhow::{Result, ensure};

pub(super) struct Fit {
    pub precision: Dense,
    covariance: Dense,
    pub edges: usize,
    pub log_likelihood: f64,
    pub hit_limit: bool,
}

pub(super) fn path(s: &Dense, lambdas: &[f64], mut visit: impl FnMut(usize, &Fit)) -> Result<Fit> {
    ensure!(
        !lambdas.is_empty() && lambdas.iter().all(|x| x.is_finite() && *x > 0.),
        "expected positive finite lambda values"
    );
    ensure!(
        lambdas.windows(2).all(|w| w[1] <= w[0]),
        "lambda values need to be in descending order"
    );

    // the smallest penalty is fitted first, only keep the last fit for the next warm start
    let mut last = None;
    for (idx, &lambda) in lambdas.iter().enumerate().rev() {
        let fit = solve(s, lambda, last)?;
        visit(idx, &fit);
        last = Some(fit);
    }
    Ok(last.unwrap())
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

// cross-component entries are exactly zero, singletons only need their diagonal
fn components(s: &Dense, lambda: f64) -> (Vec<Vec<usize>>, Vec<bool>) {
    let n = s.nrows();
    let mut parent: Vec<_> = (0..n).collect();
    for j in 1..n {
        for i in 0..j {
            if s[(i, j)].abs() > lambda {
                let a = root(&mut parent, i);
                let b = root(&mut parent, j);
                parent[b] = a;
            }
        }
    }

    let mut blocks: Vec<Vec<usize>> = Vec::new();
    let mut block_id = vec![None; n];
    let mut singleton = vec![true; n];
    for i in 0..n {
        let r = root(&mut parent, i);
        if r == i {
            continue;
        }
        let id = *block_id[r].get_or_insert_with(|| {
            blocks.push(vec![r]);
            blocks.len() - 1
        });
        blocks[id].push(i);
        singleton[i] = false;
        singleton[r] = false;
    }
    for nodes in &mut blocks {
        nodes.sort_unstable();
    }
    (blocks, singleton)
}

#[derive(Default)]
struct Totals {
    edges: usize,
    log_det: f64,
    trace: f64,
    hit_limit: bool,
}

impl Totals {
    fn fit_block(
        &mut self,
        sample: &Dense,
        lambda: f64,
        w: &mut Dense,
        theta: &mut Dense,
    ) -> Result<()> {
        for tol in [1e-4, 1e-8] {
            self.hit_limit |= descend(sample, w, theta, lambda, tol);
            let raw = residual(w, theta);
            symmetrize(theta);
            let det = scaled_log_det(theta)?;
            let projected = residual(w, theta);
            ensure!(
                raw.is_finite() && projected.is_finite(),
                "non-finite glasso result at lambda {lambda}"
            );

            // the column fits can drift apart, refine once if averaging magnifies the error
            if tol == 1e-4 && (projected > 0.005 || raw > 0.01) {
                continue;
            }
            ensure!(
                projected <= 0.01 && raw <= 0.01,
                "inconsistent covariance and precision at lambda {lambda}"
            );
            self.log_det += det;
            break;
        }
        let mut block_trace = 0.;
        for (j, column) in theta.column_iter().enumerate() {
            block_trace += dot(column.as_slice(), sample.column(j).as_slice());
            self.edges += column.as_slice()[..j].iter().filter(|&&x| x != 0.).count();
        }
        self.trace += block_trace;
        Ok(())
    }
}

fn solve(s: &Dense, lambda: f64, previous: Option<Fit>) -> Result<Fit> {
    let n = s.nrows();
    let (blocks, singleton) = components(s, lambda);
    let full = blocks.first().is_some_and(|nodes| nodes.len() == n);
    let warm = previous.is_some();
    let (mut covariance, mut precision) = match previous {
        Some(fit) => (fit.covariance, fit.precision),
        None if full => (s.clone(), Dense::identity(n, n)),
        None => (Dense::zeros(n, n), Dense::zeros(n, n)),
    };
    let mut total = Totals::default();
    for i in 0..n {
        let d = s[(i, i)] + lambda;
        ensure!(
            d > 0. && d.is_finite(),
            "invalid variance at feature {}",
            i + 1
        );
        if singleton[i] {
            if warm {
                covariance.column_mut(i).fill(0.);
                precision.column_mut(i).fill(0.);
            }
            covariance[(i, i)] = d;
            precision[(i, i)] = 1. / d;
            total.log_det -= math::ln(d);
            total.trace += s[(i, i)] / d;
        }
    }

    if full {
        // one connected component already has the right order, fit directly in the warm start
        total.fit_block(s, lambda, &mut covariance, &mut precision)?;
    } else {
        for nodes in blocks {
            let m = nodes.len();
            let extract = |a: &Dense| Dense::from_fn(m, m, |i, j| a[(nodes[i], nodes[j])]);
            let sample = extract(s);
            let (mut w, mut theta) = if warm {
                (extract(&covariance), extract(&precision))
            } else {
                (sample.clone(), Dense::identity(m, m))
            };
            total.fit_block(&sample, lambda, &mut w, &mut theta)?;
            // the components don't share columns, clear the old links only after reading this block
            for (j, &col) in nodes.iter().enumerate() {
                if warm {
                    covariance.column_mut(col).fill(0.);
                    precision.column_mut(col).fill(0.);
                }
                for (i, &row) in nodes.iter().enumerate() {
                    precision[(row, col)] = theta[(i, j)];
                    covariance[(row, col)] = w[(i, j)];
                }
            }
        }
    }
    let log_likelihood = total.log_det - total.trace;
    ensure!(
        log_likelihood.is_finite(),
        "non-finite likelihood at lambda {lambda}"
    );
    Ok(Fit {
        precision,
        covariance,
        edges: total.edges,
        log_likelihood,
        hit_limit: total.hit_limit,
    })
}

#[inline]
fn coordinate(
    col: &[f64],
    beta: &[f64],
    active: &[usize],
    mut r: f64,
    diag: f64,
    penalty: f64,
) -> f64 {
    for &k in active {
        r = (-col[k]).mul_add(beta[k], r);
    }
    shrink(r, diag, penalty)
}

#[inline]
fn shrink(r: f64, diag: f64, penalty: f64) -> f64 {
    if r > penalty {
        (r - penalty) / diag
    } else if r < -penalty {
        (r + penalty) / diag
    } else {
        0.
    }
}

#[derive(Default)]
struct ActiveBlock {
    values: Vec<f64>,
    matrix: Vec<f64>,
    sample: Vec<f64>,
    diagonal: Vec<f64>,
    residuals: Vec<f64>,
}

impl ActiveBlock {
    fn refine(
        &mut self,
        w: &Dense,
        s: &[f64],
        beta: &mut [f64],
        active: &[usize],
        lambda: f64,
        tol: f64,
    ) -> f64 {
        // most warm starts settle after a single sweep
        let (mut change, mut mass) = (0., 0.);
        for &j in active {
            let col = w.column(j);
            let r = beta[j].mul_add(col[j], s[j]);
            let b = coordinate(col.as_slice(), beta, active, r, col[j], lambda);
            mass += b.abs();
            change += (b - beta[j]).abs();
            beta[j] = b;
        }
        if mass == 0. || change / mass <= tol {
            return mass;
        }
        // the active set stays fixed inside this loop, gather its columns once in activation order
        let n = active.len();
        self.values.clear();
        self.sample.clear();
        self.diagonal.clear();
        self.matrix.clear();
        self.matrix.reserve(n * (n - 1) / 2);
        for (i, &j) in active.iter().enumerate() {
            self.values.push(beta[j]);
            self.sample.push(s[j]);
            let column = w.column(j);
            self.diagonal.push(column[j]);
            self.matrix
                .extend(active[i + 1..].iter().map(|&k| column[k]));
        }
        let values = self.values.as_mut_slice();
        self.residuals.resize(n, 0.);
        let residuals = self.residuals.as_mut_slice();
        let diag = self.diagonal.as_slice();
        let sample = self.sample.as_slice();
        for _ in 1..10000 {
            change = 0.;
            mass = 0.;
            for (((r, &b), &d), &s) in residuals
                .iter_mut()
                .zip(values.iter())
                .zip(diag)
                .zip(sample)
            {
                *r = b.mul_add(d, s);
            }
            let mut matrix = self.matrix.as_slice();
            for (j, &d) in diag.iter().enumerate() {
                let (col, rest) = matrix.split_at(n - j - 1);
                matrix = rest;
                let mut r = (-d).mul_add(values[j], residuals[j]);
                for (&x, &b) in col.iter().zip(&values[j + 1..]) {
                    r = (-x).mul_add(b, r);
                }
                let b = shrink(r, d, lambda);
                mass += b.abs();
                change += (b - values[j]).abs();
                values[j] = b;
                // the same triangle supplies the earlier terms for the next coordinates
                add_scaled(&mut residuals[j + 1..], col, -b);
            }
            if mass == 0. || change / mass <= tol {
                break;
            }
        }
        for (&j, &x) in active.iter().zip(values.iter()) {
            beta[j] = x;
        }
        mass
    }
}

fn activate(
    w: &Dense,
    sample: &[f64],
    beta: &mut [f64],
    active: &mut Vec<usize>,
    mask: &mut [bool],
    residuals: &mut [f64],
    lambda: f64,
) {
    if active.len() + 1 == sample.len() {
        return;
    }
    // each inactive coordinate sees the same terms in order, but each w column is read contiguously
    residuals.copy_from_slice(sample);
    for &k in active.iter() {
        add_scaled(residuals, w.column(k).as_slice(), -beta[k]);
    }
    for j in 0..sample.len() {
        if mask[j] {
            continue;
        }
        let b = shrink(residuals[j], w[(j, j)], lambda);
        if b != 0. {
            active.push(j);
            mask[j] = true;
            add_scaled(
                &mut residuals[j + 1..],
                &w.column(j).as_slice()[j + 1..],
                -b,
            );
        }
        beta[j] = b;
    }
}

fn descend(s: &Dense, w: &mut Dense, theta: &mut Dense, lambda: f64, tol: f64) -> bool {
    let n = s.nrows();
    let mut sets = vec![Vec::new(); n];
    let mut block = ActiveBlock::default();
    let mut mask = vec![false; n];
    let mut old = vec![0.; n];
    let mut next = vec![0.; n];
    for (i, active) in sets.iter_mut().enumerate() {
        w[(i, i)] = s[(i, i)] + lambda;
        let diagonal = theta[(i, i)];
        theta[(i, i)] = 0.;
        for (j, b) in theta.column_mut(i).iter_mut().enumerate() {
            if *b != 0. {
                active.push(j);
                *b = -*b / diagonal;
            }
        }
    }

    let mut converged = false;
    for _ in 0..100 {
        let mut total_change = 0.;
        let mut total_mass = 0.;
        for (i, active) in sets.iter_mut().enumerate() {
            let mut column = theta.column_mut(i);
            let beta = column.as_mut_slice();
            old.copy_from_slice(beta);
            mask.fill(false);
            mask[i] = true;
            for &j in active.iter() {
                mask[j] = true;
            }
            let mut mass = 0.;
            for _ in 0..10000 {
                let initial = active.len();
                activate(
                    w,
                    s.column(i).as_slice(),
                    beta,
                    active,
                    &mut mask,
                    &mut next,
                    lambda,
                );
                let added = active.len() != initial;

                mass = block.refine(w, s.column(i).as_slice(), beta, active, lambda, tol);
                active.retain(|&j| {
                    mask[j] = beta[j] != 0.;
                    mask[j]
                });
                if !added {
                    break;
                }
            }

            next.fill(0.);
            for &k in active.iter() {
                add_scaled(&mut next, w.column(k).as_slice(), beta[k]);
            }
            for j in 0..n {
                if j != i {
                    w[(j, i)] = next[j];
                    w[(i, j)] = next[j];
                }
                total_change += (old[j] - beta[j]).abs();
            }
            total_mass += mass;
        }
        if total_mass == 0. || total_change / total_mass <= tol {
            converged = true;
            break;
        }
    }
    for i in 0..n {
        let mut col = theta.column_mut(i);
        let inv = 1. / (w[(i, i)] - dot(w.column(i).as_slice(), col.as_slice()));
        for b in col.iter_mut() {
            *b *= -inv;
        }
        col[i] = inv;
    }
    !converged
}

#[inline]
pub(super) fn add_scaled(dst: &mut [f64], src: &[f64], scale: f64) {
    for (y, x) in dst.iter_mut().zip(src) {
        *y = x.mul_add(scale, *y);
    }
}

pub(super) fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).fold(0., |v, (a, b)| a.mul_add(*b, v))
}

pub(super) fn symmetrize(a: &mut Dense) {
    for j in 1..a.ncols() {
        for i in 0..j {
            let avg = 0.5 * a[(i, j)] + 0.5 * a[(j, i)];
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
}

// compute the infinity norm of w * theta - i without allocating a dense product
fn residual(w: &Dense, theta: &Dense) -> f64 {
    let n = w.nrows();
    let mut sums = vec![0.; n];
    let mut col = vec![0.; n];
    for j in 0..n {
        col.fill(0.);
        for (k, &b) in theta.column(j).iter().enumerate() {
            if b != 0. {
                add_scaled(&mut col, w.column(k).as_slice(), b);
            }
        }
        col[j] -= 1.;
        for (sum, x) in sums.iter_mut().zip(&col) {
            *sum += x.abs();
            if !sum.is_finite() {
                return f64::INFINITY;
            }
        }
    }
    sums.into_iter().fold(0., f64::max)
}

fn scaled_log_det(a: &Dense) -> Result<f64> {
    let n = a.nrows();
    let mut scales = Vec::with_capacity(n);
    let mut log_det = 0.;
    for i in 0..n {
        let d = a[(i, i)];
        ensure!(d > 0. && d.is_finite(), "non-positive precision diagonal");
        scales.push(1. / d.sqrt());
        log_det += math::ln(d);
    }

    // update contiguous column tails, each entry still sees the pivots in the same order
    let mut factor = Dense::zeros(n, n);
    for j in 0..n {
        factor[(j, j)] = 1.;
        for i in j + 1..n {
            factor[(i, j)] = a[(i, j)] * scales[i] * scales[j];
        }
    }
    for j in 0..n {
        let pivot = factor[(j, j)];
        ensure!(
            pivot > 0.,
            "glasso precision matrix is not positive definite"
        );
        let d = pivot.sqrt();
        log_det += 2. * math::ln(d);
        let (left, right) = factor.as_mut_slice().split_at_mut((j + 1) * n);
        let tail = &mut left[j * n + j + 1..];
        for x in tail.iter_mut() {
            *x /= d;
        }
        for (k, col) in right.chunks_exact_mut(n).enumerate() {
            if tail[k] != 0. {
                add_scaled(&mut col[j + 1 + k..], &tail[k..], -tail[k]);
            }
        }
    }
    Ok(log_det)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_updates_activate_coordinates_in_the_original_order() {
        for n in [2, 7, 53, 121] {
            let w = Dense::from_fn(n, n, |i, j| {
                if i == j {
                    1.25
                } else {
                    ((i + j) as f64).sin() * 0.05
                }
            });
            let sample: Vec<_> = (0..n).map(|i| (i as f64 * 0.19).cos()).collect();
            let mut scratch = vec![0.; n];
            for stride in [1, 3, 11, n + 1] {
                let mut active: Vec<_> = (1..n).rev().filter(|j| j % stride == 0).collect();
                let mut mask = vec![false; n];
                mask[0] = true;
                let mut actual = vec![0.; n];
                for &j in &active {
                    actual[j] = sample[j];
                    mask[j] = true;
                }
                let mut expected = actual.clone();
                let mut order = active.clone();
                for j in 1..n {
                    if mask[j] {
                        continue;
                    }
                    expected[j] = coordinate(
                        w.column(j).as_slice(),
                        &expected,
                        &order,
                        sample[j],
                        w[(j, j)],
                        0.4,
                    );
                    if expected[j] != 0. {
                        order.push(j);
                    }
                }
                activate(
                    &w,
                    &sample,
                    &mut actual,
                    &mut active,
                    &mut mask,
                    &mut scratch,
                    0.4,
                );
                assert_eq!(active, order);
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn packed_sweeps_preserve_coordinate_order() {
        let mut block = ActiveBlock::default();
        for n in [3, 17, 6, 63] {
            let w = Dense::from_fn(n, n, |i, j| {
                if i == j {
                    1.5
                } else {
                    ((i + j) as f64).sin() * 0.02
                }
            });
            let sample: Vec<_> = (0..n).map(|i| (i as f64).cos()).collect();
            let active: Vec<_> = (1..n).rev().filter(|j| j % 4 != 0).collect();
            let mut expected = vec![0.; n];
            let mut actual = expected.clone();
            for _ in 0..10000 {
                let (mut change, mut mass) = (0., 0.);
                for &j in &active {
                    let col = w.column(j);
                    let r = f64::mul_add(expected[j], col[j], sample[j]);
                    let b = coordinate(col.as_slice(), &expected, &active, r, col[j], 0.15);
                    mass += b.abs();
                    change += (b - expected[j]).abs();
                    expected[j] = b;
                }
                if mass == 0. || change / mass <= 1e-8 {
                    break;
                }
            }
            block.refine(&w, &sample, &mut actual, &active, 0.15, 1e-8);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn singleton_at_equal_penalty_and_exact_diagonal_likelihood() {
        let s = Dense::from_row_slice(2, 2, &[3., -0.5, -0.5, 1.]);
        let fit = path(&s, &[0.5], |_, _| {}).unwrap();
        assert_eq!(fit.edges, 0);
        assert_eq!(fit.precision[(0, 0)], 1. / 3.5);
        assert_eq!(fit.precision[(1, 1)], 1. / 1.5);
        let expected = -(3.5f64 * 1.5).ln() - 3. / 3.5 - 1. / 1.5;
        assert!((fit.log_likelihood - expected).abs() < 1e-14);
    }

    #[test]
    fn warm_starts_clear_connections_when_a_block_splits() {
        let mut s = Dense::identity(5, 5);
        for (i, j, value) in [(0, 2, 0.45), (1, 3, -0.41), (1, 4, 0.12), (2, 4, 0.15)] {
            s[(i, j)] = value;
            s[(j, i)] = value;
        }
        path(&s, &[0.5, 0.2, 0.05], |idx, fit| {
            if idx == 2 {
                assert_ne!(fit.precision[(1, 4)], 0.);
                assert_ne!(fit.precision[(2, 4)], 0.);
            } else {
                let groups = [0, 1, 0, 1, 2];
                for i in 0..5 {
                    for j in 0..5 {
                        if i != j && (idx == 0 || groups[i] != groups[j]) {
                            assert_eq!(fit.precision[(i, j)], 0.);
                            assert_eq!(fit.covariance[(i, j)], 0.);
                        }
                    }
                }
                assert_eq!(fit.edges, 2 * idx);
            }
        })
        .unwrap();
    }

    #[test]
    fn path_keeps_order_and_splits_disconnected_blocks() {
        let s = Dense::from_row_slice(
            4,
            4,
            &[
                1., 0., -0.75, 0., 0., 1., 0., 0.625, -0.75, 0., 1., 0., 0., 0.625, 0., 1.,
            ],
        );
        let mut seen = Vec::new();
        path(&s, &[0.8, 0.7, 0.5], |idx, fit| {
            seen.push((idx, fit.edges));
            assert_eq!(fit.precision[(1, 2)], 0.);
            assert!(residual(&fit.covariance, &fit.precision) < 1e-12);
        })
        .unwrap();
        assert_eq!(seen, [(2, 2), (1, 1), (0, 0)]);
    }
}
