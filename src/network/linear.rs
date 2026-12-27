use anyhow::{Context, Result, bail};
use nalgebra::linalg::{SVD, SymmetricEigen};

use super::{Dense, glasso};

pub(super) fn svd(a: &Dense) -> Result<(Vec<f64>, Dense)> {
    let decomp = SVD::try_new(a.clone(), false, true, f64::EPSILON * 5., 10000)
        .context("singular value decomposition did not converge")?;
    Ok((
        decomp.singular_values.as_slice().to_vec(),
        decomp.v_t.unwrap().transpose(),
    ))
}

fn eigen(a: &Dense) -> Result<(Vec<f64>, Dense)> {
    let eig = SymmetricEigen::try_new(a.clone(), f64::EPSILON, 10000)
        .context("covariance eigendecomposition did not converge")?;
    let mut order: Vec<_> = (0..a.nrows()).collect();
    order.sort_by(|&i, &j| eig.eigenvalues[j].total_cmp(&eig.eigenvalues[i]));
    Ok((
        order.iter().map(|&i| eig.eigenvalues[i]).collect(),
        eig.eigenvectors.select_columns(&order),
    ))
}

fn reconstruct(v: &Dense, diagonal: &[f64]) -> Dense {
    let mut result = Dense::zeros(v.nrows(), v.nrows());
    for (k, &weight) in diagonal.iter().enumerate() {
        if weight == 0. {
            continue;
        }
        let column = v.column(k);
        let scaled = column * weight;
        for (j, &x) in column.iter().enumerate() {
            glasso::add_scaled(result.column_mut(j).as_mut_slice(), scaled.as_slice(), x);
        }
    }
    result
}

pub(super) fn corrected(a: &Dense, training: bool) -> Result<Dense> {
    if a.clone().cholesky().is_some() {
        return Ok(a.clone());
    }
    let (values, vectors) = eigen(a)?;
    if values.iter().all(|&v| v >= 0.) {
        return Ok(a.clone());
    }
    if !training {
        // corpcor lifts the small eigenvalues on the full sample
        let scale = values.iter().map(|x| x.abs()).fold(0., f64::max);
        let delta = 2. * a.nrows() as f64 * scale * f64::EPSILON;
        let tau: Vec<_> = values.iter().map(|x| (delta - x).max(0.)).collect();
        let mut result = a + reconstruct(&vectors, &tau);
        glasso::symmetrize(&mut result);
        return Ok(result);
    }

    // pracma uses the polar factor inside each training fold
    let (singular, v) = svd(a)?;
    let mut result = (a + reconstruct(&v, &singular)) * 0.5;
    glasso::symmetrize(&mut result);
    for step in 1..=100 {
        if result.clone().cholesky().is_some() {
            return Ok(result);
        }
        let min = eigen(&result)?.0[a.nrows() - 1];
        let eps = if min.abs() < f64::MIN_POSITIVE {
            f64::MIN_POSITIVE
        } else {
            2f64.powf(min.abs().log2().floor()) * f64::EPSILON
        };
        let shift = -min * (step * step) as f64 + eps;
        for j in 0..result.ncols() {
            result[(j, j)] += shift;
        }
    }
    bail!("failed to find a positive definite training covariance")
}
