use crate::math::{self, Fma};
use anyhow::{Result, ensure};

use super::dot;

fn logistic(eta: f64) -> (f64, f64) {
    // the binomial family clamps both the inverse link and its derivative past 30
    let x = if eta < -30. {
        f64::EPSILON
    } else if eta > 30. {
        1. / f64::EPSILON
    } else {
        math::exp(eta)
    };
    let p = x / (1. + x);
    let slope = if eta.abs() > 30. {
        f64::EPSILON
    } else {
        x / ((1. + x) * (1. + x))
    };
    (p, slope)
}

fn deviance(eta: &[f64], y: &[usize]) -> f64 {
    eta.iter()
        .zip(y)
        .map(|(&z, &label)| {
            let p = logistic(z).0;
            let likelihood = if label == 1 { p } else { 1. - p };
            2. * math::ln(1. / likelihood)
        })
        .sum()
}

fn project(v: &[f64], column: &mut [f64]) {
    let alpha = -dot(v, column) / v[0];
    for (x, &u) in column.iter_mut().zip(v) {
        *x = alpha.fma(u, *x);
    }
}

fn norm(x: &[f64]) -> f64 {
    let square = dot(x, x);
    if square.is_normal() {
        return square.sqrt();
    }
    let scale = x.iter().map(|v| v.abs()).fold(0., f64::max);
    if scale == 0. {
        return 0.;
    }
    scale * x.iter().map(|v| (v / scale).powi(2)).sum::<f64>().sqrt()
}

// dqrdc2 keeps columns in formula order and moves negligible ones to the end
fn solve(columns: &mut [Vec<f64>], rhs: &mut [f64], beta: &mut [f64]) -> Result<()> {
    let p = columns.len();
    let n = rhs.len();
    let mut pivot: Vec<_> = (0..p).collect();
    let mut sizes: Vec<_> = columns.iter().map(|col| norm(col)).collect();
    let mut original: Vec<_> = sizes
        .iter()
        .map(|&x| if x == 0. { 1. } else { x })
        .collect();
    let mut rank = p;
    for j in 0..p.min(n) {
        while j < rank && sizes[j] < original[j] * 1e-11 {
            columns[j..].rotate_left(1);
            pivot[j..].rotate_left(1);
            sizes[j..].rotate_left(1);
            original[j..].rotate_left(1);
            rank -= 1;
        }
        if j >= rank || j + 1 == n {
            break;
        }
        let (left, right) = columns.split_at_mut(j + 1);
        let v = &mut left[j][j..];
        let mut length = norm(v);
        if v[0] < 0. {
            length = -length;
        }
        ensure!(
            length.is_finite() && length != 0.,
            "singular weighted design"
        );
        let inv = 1. / length;
        for x in v.iter_mut() {
            *x *= inv;
        }
        v[0] += 1.;
        for (col, size) in right.iter_mut().zip(&mut sizes[j + 1..]) {
            project(v, &mut col[j..]);
            if *size == 0. {
                continue;
            }
            let ratio = col[j].abs() / *size;
            let remaining = (1. - ratio * ratio).max(0.);
            if remaining >= 1e-6 {
                *size *= remaining.sqrt();
            } else {
                *size = norm(&col[j + 1..]);
            }
        }
        project(v, &mut rhs[j..]);
        v[0] = -length;
    }
    beta.fill(0.);
    for j in (0..rank.min(n)).rev() {
        let value = rhs[j] / columns[j][j];
        ensure!(
            value.is_finite(),
            "non-finite logistic regression coefficient"
        );
        beta[pivot[j]] = value;
        for (y, &x) in rhs[..j].iter_mut().zip(&columns[j]) {
            *y = (-value).fma(x, *y);
        }
    }
    Ok(())
}

pub fn fit(x: &[&[f64]], y: &[usize]) -> Result<(Vec<f64>, bool)> {
    let mut eta: Vec<_> = y
        .iter()
        .map(|&class| {
            let mu = (class as f64 + 0.5) / 2.;
            math::ln(mu / (1. - mu))
        })
        .collect();
    let n = x.len();
    let p = x[0].len();
    let mut cols = vec![vec![0.; n]; p];
    let mut rhs = vec![0.; n];
    let mut beta = vec![0.; p];
    let mut old = deviance(&eta, y);
    for _ in 0..25 {
        for (i, &row) in x.iter().enumerate() {
            let (mu, slope) = logistic(eta[i]);
            let w = (slope * slope / (mu * (1. - mu))).sqrt();
            rhs[i] = (eta[i] + (y[i] as f64 - mu) / slope) * w;
            for (col, &v) in cols.iter_mut().zip(row) {
                col[i] = v * w;
            }
        }
        solve(&mut cols, &mut rhs, &mut beta)?;
        for (z, row) in eta.iter_mut().zip(x) {
            *z = dot(row, &beta);
        }
        let dev = deviance(&eta, y);
        if (dev - old).abs() / (0.1 + dev.abs()) < 1e-8 {
            return Ok((beta, true));
        }
        old = dev;
    }
    Ok((beta, false))
}

pub fn predict(beta: &[f64], row: &[f64], probs: &mut [f64]) {
    let p = logistic(dot(row, beta)).0;
    probs[0] = 1. - p;
    probs[1] = p;
}
