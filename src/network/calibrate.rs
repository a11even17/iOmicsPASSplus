use super::{Criterion, Dense, NetworkOptions, data::covariance, glasso, linear};
use crate::math;
use crate::output::{RNum, write_file};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::io::Write;
use std::path::Path;

#[derive(Debug, Clone, Copy, Default)]
pub struct Score {
    pub lambda: f64,
    pub cv_lambda: f64,
    pub aic: f64,
    pub bic: f64,
    pub ebic: f64,
    pub cv: f64,
    pub edges: usize,
}

impl Score {
    pub fn value(&self, criterion: Criterion) -> f64 {
        match criterion {
            Criterion::Aic => self.aic,
            Criterion::Bic => self.bic,
            Criterion::Ebic => self.ebic,
            Criterion::Cv => self.cv,
        }
    }
}

pub(super) fn best(scores: &[Score], criterion: Criterion) -> usize {
    let loss = |s: &Score| {
        if criterion == Criterion::Cv {
            -s.cv
        } else {
            s.value(criterion)
        }
    };
    (0..scores.len())
        .min_by(|&a, &b| loss(&scores[a]).total_cmp(&loss(&scores[b])))
        .unwrap()
}

pub(super) fn choose(scores: &[Score], criterion: Criterion) -> (Criterion, f64) {
    use Criterion::*;
    // the last successful fallback in NetDeconvolute wins if the first penalty was picked
    let preference = match criterion {
        Aic => [Aic, Cv, Ebic, Bic],
        Bic => [Bic, Ebic, Aic, Cv],
        Ebic => [Ebic, Bic, Aic, Cv],
        Cv => [Cv, Aic, Ebic, Bic],
    };
    for c in preference {
        let rho = scores[best(scores, c)].lambda;
        if rho != scores[0].lambda {
            return (c, rho);
        }
    }
    (criterion, scores[0].lambda)
}

fn penalties(s: &Dense, opts: &NetworkOptions) -> Result<Vec<f64>> {
    if !opts.lambdas.is_empty() {
        return Ok(opts.lambdas.clone());
    }
    let count = opts.num_lambda;
    ensure!(count > 0, "expected at least one lambda value");
    let mut max: f64 = 0.;
    for j in 0..s.ncols() {
        for i in 0..=j {
            let v = if i == j { s[(i, j)] - 1. } else { s[(i, j)] };
            max = max.max(v.abs());
        }
    }
    ensure!(
        max > 0.,
        "unable to infer a lambda grid from the identity matrix"
    );
    let (from, to) = (math::ln(max), math::ln(max * 0.1));
    let step = (to - from) / (count - 1).max(1) as f64;
    let mut grid: Vec<_> = (0..count)
        .map(|i| math::exp(from + i as f64 * step))
        .collect();
    if count > 1 {
        grid[count - 1] = math::exp(to);
    }
    Ok(grid)
}

fn held_out(precision: &Dense, test: &Dense) -> f64 {
    let mut product = vec![0.; precision.ncols()];
    let mut quadratic = 0.;
    for col in test.column_iter() {
        for (dst, a) in product.iter_mut().zip(precision.column_iter()) {
            *dst = glasso::dot(col.as_slice(), a.as_slice());
        }
        quadratic += glasso::dot(&product, col.as_slice());
    }
    test.ncols() as f64 * linear::log_determinant(precision) - quadratic
}

fn fold(data: &Dense, opts: &NetworkOptions, grid: &[f64], k: usize) -> Result<(Vec<f64>, bool)> {
    // cvFolds shuffles subsets, but glasso_cv actually indexes by the interleaved "which" vector
    let (test, train): (Vec<_>, Vec<_>) = (0..data.nrows()).partition(|i| i % opts.folds == k);
    let mut test = data.select_rows(&test).transpose();
    for x in test.iter_mut() {
        if x.is_nan() {
            *x = 0.;
        }
    }
    let mut s = covariance(&data.select_rows(&train), opts.correlation)?;
    if !opts.correlation
        && let Some(corrected) = linear::correction(&s, true)?
    {
        s = corrected;
    }
    let mut scores = vec![0.; grid.len()];
    let mut hit_limit = false;
    glasso::path(&s, grid, |idx, fit| {
        hit_limit |= fit.hit_limit;
        scores[idx] = held_out(&fit.precision, &test);
    })?;
    Ok((scores, hit_limit))
}

pub(super) fn calibrate(
    data: &Dense,
    raw: &Dense,
    s: &Dense,
    opts: &NetworkOptions,
) -> Result<(Vec<Score>, bool)> {
    ensure!(
        (2..=data.nrows()).contains(&opts.folds),
        "fold count must be between 2 and the sample count"
    );
    let grid = penalties(s, opts)?;
    // glasso_cv creates its own grid from the uncorrected covariance
    let cv_grid = penalties(raw, opts)?;
    let mut scores = vec![Score::default(); grid.len()];
    let n = data.nrows() as f64;
    let p = data.ncols() as f64;
    let mut hit_limit = false;
    // the full fit and the training folds only share the input and penalty grids
    let (full, folds) = rayon::join(
        || {
            glasso::path(s, &grid, |idx, fit| {
                hit_limit |= fit.hit_limit;
                let k = fit.edges as f64;
                let loss = -n * fit.log_likelihood;
                let bic = loss + k * math::ln(n);
                scores[idx] = Score {
                    lambda: grid[idx],
                    cv_lambda: cv_grid[idx],
                    aic: loss + 2. * k,
                    bic,
                    ebic: bic + 2. * k * math::ln(p),
                    cv: 0.,
                    edges: fit.edges,
                };
            })
            .map(drop)
        },
        || {
            (0..opts.folds)
                .into_par_iter()
                .map(|k| {
                    fold(data, opts, &cv_grid, k)
                        .with_context(|| format!("calibrating fold {}", k + 1))
                })
                .collect::<Result<Vec<_>>>()
        },
    );
    full?;
    let folds = folds?;
    for (fold, limit) in folds {
        hit_limit |= limit;
        for (score, x) in scores.iter_mut().zip(fold) {
            if !x.is_nan() {
                score.cv += x;
            }
        }
    }
    Ok((scores, hit_limit))
}

pub(super) fn write(path: &Path, scores: &[Score]) -> Result<()> {
    write_file(path, |out| {
        writeln!(out, "\"lambda\",\"AIC\",\"BIC\",\"eBIC\",\"CV\",\"edges\"")?;
        for s in scores {
            writeln!(
                out,
                "{},{},{},{},{},{}",
                RNum(s.lambda),
                RNum(s.aic),
                RNum(s.bic),
                RNum(s.ebic),
                RNum(s.cv),
                s.edges
            )?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_order_matches_model_selection() {
        let scores = [
            Score {
                lambda: 1.,
                cv_lambda: 1.,
                aic: 1.,
                ebic: 2.,
                bic: 3.,
                cv: 0.,
                edges: 0,
            },
            Score {
                lambda: 0.5,
                cv_lambda: 0.5,
                aic: 2.,
                ebic: 1.,
                bic: 2.,
                cv: 3.,
                edges: 1,
            },
            Score {
                lambda: 0.25,
                cv_lambda: 0.25,
                aic: 2.,
                ebic: 1.,
                bic: 1.,
                cv: 4.,
                edges: 2,
            },
        ];
        assert_eq!(choose(&scores, Criterion::Aic), (Criterion::Cv, 0.25));
        assert_eq!(choose(&scores, Criterion::Ebic), (Criterion::Ebic, 0.5));
    }
}
