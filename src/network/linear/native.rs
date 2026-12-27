mod cholesky;
mod householder;
mod sterf;
mod tridiagonal;

use super::{Dense, glasso};
use anyhow::{Context, Result, ensure};
use nalgebra::linalg::{SVD, SymmetricEigen};

pub(in crate::network) fn svd(a: &Dense) -> Result<(Vec<f64>, Dense)> {
    let decomp = SVD::try_new(a.clone(), false, true, f64::EPSILON * 5., 10000)
        .context("singular value decomposition did not converge")?;
    Ok((
        decomp.singular_values.as_slice().to_vec(),
        decomp.v_t.unwrap().transpose(),
    ))
}

pub(super) fn eigen(a: &Dense) -> Result<(Vec<f64>, Dense)> {
    let eig = SymmetricEigen::try_new(a.clone(), f64::EPSILON, 10000)
        .context("covariance eigendecomposition did not converge")?;
    let mut order: Vec<_> = (0..a.nrows()).collect();
    order.sort_by(|&i, &j| eig.eigenvalues[j].total_cmp(&eig.eigenvalues[i]));
    Ok((
        order.iter().map(|&i| eig.eigenvalues[i]).collect(),
        eig.eigenvectors.select_columns(&order),
    ))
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
        a,
        tau,
        mut d,
        mut e,
        scale,
    } = tridiagonal::reduce(a.clone());
    drop((a, tau));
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
    fn chol_can_succeed_with_a_negative_minimum() {
        // this is why we can't use a successful chol as a shortcut before eigen
        let a = gram(5);
        assert!(is_spd(&a));
        assert!(minimum(&a).unwrap() < 0.);
        assert!(!is_spd(&gram(12)));
    }
}
