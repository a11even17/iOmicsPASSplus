mod cholesky;
mod dqds;
mod householder;
mod mrrr;
mod sterf;
mod tridiagonal;

use super::{Dense, glasso};
use anyhow::{Context, Result, ensure};
use nalgebra::linalg::SVD;

pub(in crate::network) fn svd(a: &Dense) -> Result<(Vec<f64>, Dense)> {
    let decomp = SVD::try_new(a.clone(), false, true, f64::EPSILON * 5., 10000)
        .context("singular value decomposition did not converge")?;
    Ok((
        decomp.singular_values.as_slice().to_vec(),
        decomp.v_t.unwrap().transpose(),
    ))
}

pub(super) fn eigen(a: &Dense) -> Result<(Vec<f64>, Dense)> {
    ensure!(
        a.is_square() && !a.is_empty(),
        "expected a nonempty square matrix"
    );
    let n = a.nrows();
    if n == 1 {
        return Ok((vec![a[(0, 0)]], Dense::identity(1, 1)));
    }
    let t = tridiagonal::reduce(a.clone());
    let (mut values, mut vectors) = mrrr::eigen(&t.d, &t.e)?;
    let panel = householder::Panel {
        v: &t.a,
        offset: 1,
        rowwise: false,
    };
    panel.backtransform(&t.tau, &mut vectors, 31 * n);
    if t.scale != 1. {
        for v in &mut values {
            *v *= 1. / t.scale;
        }
    }
    values.reverse();
    for i in 0..n / 2 {
        vectors.swap_columns(i, n - 1 - i);
    }
    Ok((values, vectors))
}

pub(super) fn is_spd(a: &Dense) -> bool {
    cholesky::positive(&mut a.clone())
}

pub(super) fn minimum(a: &Dense) -> Result<f64> {
    ensure!(
        a.is_square() && !a.is_empty(),
        "expected a nonempty square matrix"
    );
    if a.nrows() == 1 {
        return Ok(a[(0, 0)]);
    }
    let tridiagonal::Tridiagonal {
        mut d,
        mut e,
        scale,
        ..
    } = tridiagonal::reduce(a.clone());
    sterf::values(&mut d, &mut e)?;
    Ok(d.into_iter().fold(f64::INFINITY, f64::min) * (1. / scale))
}

// CV_score calls determinant(), which uses pivoted lu instead of the scaled cholesky in huge
pub(in crate::network) fn log_determinant(precision: &Dense) -> f64 {
    let mut a = precision.clone();
    let n = a.nrows();
    let mut logdet = 0.;
    for k in 0..n {
        let mut pivot = k;
        for i in k + 1..n {
            if a[(i, k)].abs() > a[(pivot, k)].abs() {
                pivot = i;
            }
        }
        if pivot != k {
            a.swap_rows(pivot, k);
        }
        if a[(k, k)] == 0. {
            return f64::NEG_INFINITY;
        }
        logdet += a[(k, k)].abs().ln();
        let inv = 1. / a[(k, k)];
        for i in k + 1..n {
            a[(i, k)] *= inv;
        }
        for j in k + 1..n {
            let scale = -a[(k, j)];
            if scale != 0. {
                let (left, right) = a.as_mut_slice().split_at_mut(j * n);
                glasso::add_scaled(
                    &mut right[k + 1..n],
                    &left[k * n + k + 1..(k + 1) * n],
                    scale,
                );
            }
        }
    }
    logdet
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gram(n: usize) -> Dense {
        let x = Dense::from_fn(n, 4, |i, j| {
            let (i, j) = (i + 1, j + 1);
            ((i * 13 + j * 7 + i * j * 5) % 19) as f64 - 9.
        });
        &x * x.transpose()
    }

    #[test]
    fn minimum_matches_r_on_both_sides_of_the_panel_cutoff() {
        for (n, expected) in [
            (4, 4.040353621889702),
            (5, -1.9707653811803693e-14),
            (12, -9.84882179250347e-14),
            (33, -4.754557231628026e-13),
            (92, -1.9987311900751754e-12),
        ] {
            assert_eq!(minimum(&gram(n)).unwrap(), expected);
        }
    }

    #[test]
    fn vectors_match_r_through_repeated_roots_and_blocked_qr() {
        for (n, first, last, x, y) in [
            (
                2,
                268.13627921806693,
                47.863720781933075,
                -0.5682839294799463,
                -0.5682839294799463,
            ),
            (
                12,
                706.3016094663022,
                -8.809242721964563e-14,
                0.1939148671684581,
                0.27241014516631995,
            ),
            (
                151,
                6375.673872950124,
                -4.58284846385616e-12,
                0.08046904942667575,
                -0.055907205357165306,
            ),
        ] {
            let (d, v) = eigen(&gram(n)).unwrap();
            assert_eq!(
                (d[0], d[n - 1], v[(0, 0)], v[(n - 1, n - 1)]),
                (first, last, x, y)
            );
        }
    }

    #[test]
    fn chol_can_succeed_with_a_negative_minimum() {
        // this is why we can't use a successful chol as a shortcut before eigen
        let a = gram(5);
        assert!(is_spd(&a));
        assert!(minimum(&a).unwrap() < 0.);
        assert!(!is_spd(&gram(12)));
    }
}
