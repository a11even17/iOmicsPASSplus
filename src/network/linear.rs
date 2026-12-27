use super::{Dense, glasso};
use anyhow::{Result, bail};

#[cfg_attr(feature = "reference-lapack", path = "linear/reference.rs")]
#[cfg_attr(not(feature = "reference-lapack"), path = "linear/native.rs")]
mod backend;
use backend::{eigen, is_spd, minimum};
pub(super) use backend::{log_determinant, svd};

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

// keep the existing covariance when no correction is needed
pub(super) fn correction(a: &Dense, training: bool) -> Result<Option<Dense>> {
    #[cfg(not(feature = "reference-lapack"))]
    if is_spd(a) {
        return Ok(None);
    }
    #[cfg(feature = "reference-lapack")]
    if minimum(a)? >= 0. {
        return Ok(None);
    }
    #[cfg(not(feature = "reference-lapack"))]
    let (values, vectors) = eigen(a)?;
    #[cfg(not(feature = "reference-lapack"))]
    if values.iter().all(|&v| v >= 0.) {
        return Ok(None);
    }
    if !training {
        #[cfg(feature = "reference-lapack")]
        let (values, vectors) = eigen(a)?;
        // corpcor lifts the small eigenvalues on the full sample
        let scale = values.iter().map(|x| x.abs()).fold(0., f64::max);
        let delta = 2. * a.nrows() as f64 * scale * f64::EPSILON;
        let tau: Vec<_> = values.iter().map(|x| (delta - x).max(0.)).collect();
        let mut result = a + reconstruct(&vectors, &tau);
        glasso::symmetrize(&mut result);
        return Ok(Some(result));
    }

    // pracma uses the polar factor inside each training fold
    let (singular, v) = svd(a)?;
    let mut result = (a + reconstruct(&v, &singular)) * 0.5;
    glasso::symmetrize(&mut result);
    for step in 1..=100 {
        if is_spd(&result) {
            return Ok(Some(result));
        }
        let min = minimum(&result)?;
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
