mod divide;
mod qr;
mod rectangular;
mod rotation;
mod secular;

use super::{Dense, bidiagonal, glasso::add_scaled, householder};
use anyhow::{Result, ensure};

const EPS: f64 = f64::EPSILON / 2.;

pub(super) fn decompose(input: &Dense) -> Result<(Vec<f64>, Dense)> {
    let (m, n) = input.shape();
    let k = m.min(n);
    ensure!(k > 0, "expected a nonempty matrix");
    let mut a = input.clone();
    let max = a.amax();
    let small = f64::MIN_POSITIVE.sqrt() / f64::EPSILON;
    let target = if max == 0. {
        0.
    } else {
        max.clamp(small, 1. / small)
    };
    if max != target {
        a *= target / max;
    }
    let (a, basis) = if m.max(n) >= k * 11 / 6 {
        rectangular::factor(a, m < n)
    } else {
        (a, None)
    };
    let cols = a.ncols();
    let workspace = ((a.nrows() + cols) * 32).max(3 * k * k + 4 * k);
    let b = bidiagonal::reduce(a);
    let (mut d, mut v) = solve(b.d, b.e, b.upper)?;
    if cols > k {
        v = v.resize(cols, k, 0.);
    }
    let panel = householder::Panel {
        v: &b.v,
        offset: usize::from(b.upper),
        rowwise: true,
    };
    panel.backtransform(&b.tau, &mut v, workspace);
    if let Some(basis) = basis {
        let mut full = Dense::zeros(n, k);
        for j in 0..k {
            let mut out = full.column_mut(j);
            for i in 0..k {
                add_scaled(out.as_mut_slice(), basis.column(i).as_slice(), v[(i, j)]);
            }
        }
        v = full;
    }
    if max != target {
        for x in &mut d {
            *x *= max / target;
        }
    }
    Ok((d, v))
}

fn solve(mut d: Vec<f64>, mut e: Vec<f64>, upper: bool) -> Result<(Vec<f64>, Dense)> {
    let n = d.len();
    if n == 1 {
        d[0] = d[0].abs();
        return Ok((d, Dense::identity(1, 1)));
    }
    if !upper {
        qr::upper(&mut d, &mut e);
    }
    let mut v = if n <= divide::LEAF {
        qr::leaf(&mut d, &mut e)?
    } else {
        divide::solve(&mut d, &mut e)?
    };
    for i in 0..n {
        let mut k = i;
        for j in i + 1..n {
            if d[j] > d[k] {
                k = j;
            }
        }
        d.swap(i, k);
        v.swap_columns(i, k);
    }
    Ok((d, v))
}
