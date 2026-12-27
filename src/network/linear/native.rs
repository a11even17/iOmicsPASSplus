use super::{Dense, glasso};
use anyhow::{Context, Result};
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
    a.clone().cholesky().is_some()
}

pub(super) fn minimum(a: &Dense) -> Result<f64> {
    Ok(eigen(a)?.0[a.nrows() - 1])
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
