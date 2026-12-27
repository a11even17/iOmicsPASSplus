use super::dot;
use crate::math;
use anyhow::{Result, ensure};

pub fn predict(beta: &[f64], row: &[f64], probs: &mut [f64]) {
    // multinom uses one sigmoid output when only two levels survive the model frame
    if probs.len() == 2 {
        let z = dot(row, beta);
        probs[1] = if z < -15. {
            0.
        } else if z > 15. {
            1.
        } else {
            1. / (1. + math::exp(-z))
        };
        probs[0] = 1. - probs[1];
        return;
    }
    // multinom fixes the first class at zero and fits the remaining blocks
    probs[0] = 0.;
    for (z, b) in probs[1..].iter_mut().zip(beta.chunks_exact(row.len())) {
        *z = dot(row, b);
    }
    let max = probs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.;
    for p in probs.iter_mut() {
        *p = math::exp(*p - max);
        sum += *p;
    }
    for p in probs {
        *p /= sum;
    }
}

fn objective(
    beta: &[f64],
    x: &[&[f64]],
    y: &[usize],
    probs: &mut [f64],
    mut gradient: Option<&mut [f64]>,
) -> f64 {
    if let Some(g) = &mut gradient {
        g.fill(0.);
    }
    let mut loss = 0.;
    for (&row, &class) in x.iter().zip(y) {
        predict(beta, row, probs);
        loss += if probs.len() == 2 {
            -math::ln(probs[class] + 1e-80)
        } else if probs[class] > 0. {
            -math::ln(probs[class])
        } else {
            1000.
        };
        if let Some(g) = &mut gradient {
            for (j, block) in g.chunks_exact_mut(row.len()).enumerate() {
                let error = probs[j + 1] - f64::from(class == j + 1);
                for (d, &v) in block.iter_mut().zip(row) {
                    *d = error.mul_add(v, *d);
                }
            }
        }
    }
    loss
}

fn matvec(h: &[f64], x: &[f64], out: &mut [f64]) {
    for (val, row) in out.iter_mut().zip(h.chunks_exact(x.len())) {
        *val = dot(row, x);
    }
}

// use vmmin's line search and restarts so the same iteration supplies the probabilities
pub fn fit(x: &[&[f64]], y: &[usize], classes: usize) -> Result<(Vec<f64>, bool)> {
    let p = x[0].len();
    let outputs = if classes == 2 { 1 } else { classes };
    ensure!(
        (p + 1) * outputs <= 1000,
        "multinom exceeds the 1000 weight limit"
    );
    let n = (classes - 1) * p;
    let mut beta = vec![0.; n];
    let mut g = vec![0.; n];
    let mut h = vec![0.; n * n];
    let mut direction = vec![0.; n];
    let mut previous = vec![0.; n];
    let mut delta = vec![0.; n];
    let mut probs = vec![0.; classes];
    let mut best = objective(&beta, x, y, &mut probs, Some(&mut g));
    let mut iter = 1;
    let mut reset = 1;
    while iter < 100 {
        if iter == reset {
            h.fill(0.);
            for i in 0..n {
                h[i * n + i] = 1.;
            }
        }
        previous.copy_from_slice(&beta);
        delta.copy_from_slice(&g);
        matvec(&h, &g, &mut direction);
        for d in &mut direction {
            *d = -*d;
        }
        let slope = dot(&direction, &g);
        let mut step = 1.0_f64;
        let mut accepted = false;
        if slope < 0. {
            loop {
                let mut changed = false;
                for i in 0..n {
                    beta[i] = step.mul_add(direction[i], previous[i]);
                    changed |= 10. + previous[i] != 10. + beta[i];
                }
                if !changed {
                    break;
                }
                let loss = objective(&beta, x, y, &mut probs, None);
                if loss.is_finite() && loss <= (slope * step).mul_add(1e-4, best) {
                    accepted = loss > 1e-4 && (loss - best).abs() > 1e-8 * (best.abs() + 1e-8);
                    best = loss;
                    break;
                }
                step *= 0.2;
            }
        }
        if !accepted {
            if reset == iter {
                return Ok((beta, true));
            }
            reset = iter;
            continue;
        }
        objective(&beta, x, y, &mut probs, Some(&mut g));
        iter += 1;
        for i in 0..n {
            direction[i] *= step;
            delta[i] = g[i] - delta[i];
        }
        let curvature = dot(&direction, &delta);
        if curvature > 0. {
            // the arm64 r build rounds products separately in complete blocks of eight on the lower triangle
            for (i, row) in h.chunks_exact(n).enumerate() {
                let split = (i + 1) / 8 * 8;
                let mut v = 0.;
                for j in 0..split {
                    v += row[j] * delta[j];
                }
                for j in split..n {
                    v = row[j].mul_add(delta[j], v);
                }
                previous[i] = v;
            }
            let factor = 1. + dot(&previous, &delta) / curvature;
            for i in 0..n {
                for j in 0..=i {
                    let change =
                        (factor * direction[i]).mul_add(direction[j], -previous[i] * direction[j]);
                    let change = (-direction[i]).mul_add(previous[j], change);
                    h[i * n + j] += change / curvature;
                    h[j * n + i] = h[i * n + j];
                }
            }
        } else {
            reset = iter;
        }
        if iter - reset > 2 * n {
            reset = iter;
        }
    }
    Ok((beta, false))
}
