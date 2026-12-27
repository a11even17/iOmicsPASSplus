use super::householder::length;
use crate::math::Fma;
use anyhow::{Result, ensure};

const EPS: f64 = f64::EPSILON / 2.;

// eigen with only.values uses dsterf, its last few bits decide whether we repair a covariance
pub(super) fn values(d: &mut [f64], e: &mut [f64]) -> Result<()> {
    let mut remaining = 30 * d.len();
    let mut start = 0;
    while start < d.len() {
        let mut end = start;
        while end < e.len() && e[end].abs() > d[end].abs().sqrt() * d[end + 1].abs().sqrt() * EPS {
            end += 1;
        }
        if end > start {
            solve(&mut d[start..=end], &mut e[start..end], &mut remaining)?;
        }
        start = end + 1;
    }
    Ok(())
}

fn solve(d: &mut [f64], e: &mut [f64], remaining: &mut usize) -> Result<()> {
    let norm = d.iter().chain(e.iter()).fold(0_f64, |m, x| m.max(x.abs()));
    let lower = f64::MIN_POSITIVE.sqrt() / (EPS * EPS);
    let upper = (1. / f64::MIN_POSITIVE).sqrt() / 3.;
    let target = norm.clamp(lower, upper);
    if target != norm {
        for x in d.iter_mut().chain(e.iter_mut()) {
            *x *= target / norm;
        }
    }
    for x in e.iter_mut() {
        *x *= *x;
    }
    // reversing the block lets qr and ql share the same sweep
    if d[d.len() - 1].abs() < d[0].abs() {
        d.reverse();
        e.reverse();
    }
    let mut l = 0;
    while l < e.len() {
        let mut m = l;
        while m < e.len() && e[m].abs() > EPS * EPS * (d[m] * d[m + 1]).abs() {
            m += 1;
        }
        if m < e.len() {
            e[m] = 0.;
        }
        if m == l {
            l += 1;
            continue;
        }
        let off = e[l].sqrt();
        if m == l + 1 {
            (d[l], d[m]) = pair(d[l], off, d[m]);
            l += 2;
            continue;
        }
        ensure!(*remaining > 0, "covariance eigenvalues did not converge");
        *remaining -= 1;
        let t = (d[l + 1] - d[l]) / (2. * off);
        let shift = d[l] - off / (t + length(t, 1.).copysign(t));
        let (mut c, mut s) = (1., 0.);
        let mut gamma = d[m] - shift;
        let mut p = gamma * gamma;
        for i in (l..m).rev() {
            let b = e[i];
            let r = p + b;
            if i + 1 < m {
                e[i + 1] = s * r;
            }
            let old_c = c;
            c = p / r;
            s = b / r;
            let prev = gamma;
            gamma = c.fma(d[i] - shift, -s * prev);
            d[i + 1] = prev + (d[i] - gamma);
            p = if c != 0. {
                gamma * gamma / c
            } else {
                old_c * b
            };
        }
        e[l] = s * p;
        d[l] = shift + gamma;
    }
    if target != norm {
        for x in d {
            *x *= norm / target;
        }
    }
    Ok(())
}

pub(super) fn pair(a: f64, b: f64, c: f64) -> (f64, f64) {
    let trace = a + c;
    let gap = length(a - c, b + b);
    if trace == 0. {
        return (0.5 * gap, -0.5 * gap);
    }
    let first = 0.5 * (trace + gap.copysign(trace));
    let (big, small) = if a.abs() > c.abs() { (a, c) } else { (c, a) };
    (first, (big / first).fma(small, -(b / first) * b))
}
