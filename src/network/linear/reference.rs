// these are the same standard lapack calls used by eigen, svd, chol and determinant in r
use super::Dense;
use crate::math;
use anyhow::{Result, ensure};

fn symmetric(a: &Dense, vectors: bool) -> Result<(Vec<f64>, Dense)> {
    let d = a.nrows();
    ensure!(d == a.ncols() && d > 0, "expected a nonempty square matrix");
    let n = i32::try_from(d)?;
    let mut scratch = a.clone();
    let mut values = vec![0.; d];
    let mut z = Dense::zeros(d, if vectors { d } else { 1 });
    let mut support = vec![0; 2 * d];
    let (mut count, mut info) = (0, 0);
    let mut work = vec![0.];
    let mut iwork = vec![0];
    for query in [true, false] {
        let lwork = if query {
            -1
        } else {
            i32::try_from(work.len())?
        };
        let liwork = if query {
            -1
        } else {
            i32::try_from(iwork.len())?
        };
        // the input and eigenvectors are column-major, the first call only queries workspace lengths
        unsafe {
            lapack::dsyevr(
                if vectors { b'V' } else { b'N' },
                b'A',
                b'L',
                n,
                scratch.as_mut_slice(),
                n,
                0.,
                0.,
                0,
                0,
                0.,
                &mut count,
                &mut values,
                z.as_mut_slice(),
                n,
                &mut support,
                &mut work,
                lwork,
                &mut iwork,
                liwork,
                &mut info,
            );
        }
        ensure!(info == 0, "dsyevr failed with status {info}");
        if query {
            ensure!(work[0] >= 1. && iwork[0] >= 1, "invalid dsyevr workspace");
            work.resize(work[0] as usize, 0.);
            iwork.resize(iwork[0] as usize, 0);
        }
    }
    ensure!(count == n, "missing covariance eigenvalues");
    Ok((values, z))
}

pub(super) fn minimum(a: &Dense) -> Result<f64> {
    Ok(symmetric(a, false)?.0[0])
}

pub(super) fn negative_eigen(a: &Dense) -> Result<Option<(Vec<f64>, Dense)>> {
    if minimum(a)? >= 0. {
        return Ok(None);
    }
    eigen(a).map(Some)
}

pub(super) fn eigen(a: &Dense) -> Result<(Vec<f64>, Dense)> {
    let (mut values, mut vectors) = symmetric(a, true)?;
    values.reverse();
    for i in 0..values.len() / 2 {
        vectors.swap_columns(i, values.len() - 1 - i);
    }
    Ok((values, vectors))
}

pub(in crate::network) fn svd(a: &Dense) -> Result<(Vec<f64>, Dense)> {
    let (rows, cols) = a.shape();
    let rank = rows.min(cols);
    ensure!(rank > 0, "expected a nonempty matrix");
    let (m, n, r) = (
        i32::try_from(rows)?,
        i32::try_from(cols)?,
        i32::try_from(rank)?,
    );
    let mut scratch = a.clone();
    let mut s = vec![0.; rank];
    let mut u = Dense::zeros(rows, rank);
    let mut vt = Dense::zeros(rank, cols);
    let mut iwork = vec![0; 8 * rank];
    let mut work = vec![0.];
    let mut info = 0;
    for query in [true, false] {
        let lwork = if query {
            -1
        } else {
            i32::try_from(work.len())?
        };
        // job s returns thin factors, with m by r entries in u and r by n in vt
        unsafe {
            lapack::dgesdd(
                b'S',
                m,
                n,
                scratch.as_mut_slice(),
                m,
                &mut s,
                u.as_mut_slice(),
                m,
                vt.as_mut_slice(),
                r,
                &mut work,
                lwork,
                &mut iwork,
                &mut info,
            );
        }
        ensure!(info == 0, "dgesdd failed with status {info}");
        if query {
            ensure!(work[0] >= 1., "invalid dgesdd workspace");
            work.resize(work[0] as usize, 0.);
        }
    }
    Ok((s, vt.transpose()))
}

pub(super) fn is_spd(a: &Dense) -> bool {
    let mut scratch = a.clone();
    assert!(a.is_square() && !a.is_empty());
    let n = i32::try_from(a.nrows()).unwrap();
    let mut info = 0;
    // potrf only overwrites the upper triangle of the n by n copy
    unsafe { lapack::dpotrf(b'U', n, scratch.as_mut_slice(), n, &mut info) };
    info == 0
}

pub(in crate::network) fn log_determinant(precision: &Dense) -> f64 {
    let mut scratch = precision.clone();
    assert!(precision.is_square() && !precision.is_empty());
    let n = i32::try_from(precision.nrows()).unwrap();
    let mut pivots = vec![0; precision.nrows()];
    let mut info = 0;
    // the lu factors replace the n by n copy, one pivot per column
    unsafe { lapack::dgetrf(n, n, scratch.as_mut_slice(), n, &mut pivots, &mut info) };
    if info != 0 {
        return f64::NEG_INFINITY;
    }
    scratch.diagonal().iter().map(|d| math::ln(d.abs())).sum()
}
