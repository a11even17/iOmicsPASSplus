mod bidiagonal;
mod cholesky;
mod dqds;
mod fallback;
mod householder;
mod mrrr;
mod sterf;
mod svd;
mod tridiagonal;

use super::{Dense, glasso};
use crate::math;
use anyhow::{Result, ensure};

pub(in crate::network) fn svd(a: &Dense) -> Result<(Vec<f64>, Dense)> {
    svd::decompose(a)
}

fn reduce(a: &Dense) -> Result<tridiagonal::Tridiagonal> {
    ensure!(
        a.is_square() && !a.is_empty(),
        "expected a nonempty square matrix"
    );
    Ok(tridiagonal::reduce(a.clone()))
}

pub(super) fn negative_eigen(a: &Dense) -> Result<Option<(Vec<f64>, Dense)>> {
    // r checks the sign with dsterf first, we can reuse the reduction if it needs vectors too
    let t = reduce(a)?;
    if smallest(&t)? >= 0. {
        return Ok(None);
    }
    eigen(t).map(Some)
}

fn eigen(t: tridiagonal::Tridiagonal) -> Result<(Vec<f64>, Dense)> {
    let n = t.d.len();
    if n == 1 {
        return Ok((t.d, Dense::identity(1, 1)));
    }
    let (mut values, mut vectors) =
        mrrr::eigen(&t.d, &t.e).or_else(|_| fallback::eigen(&t.d, &t.e))?;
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
    tridiagonal::sort(&mut values, &mut vectors);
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
    smallest(&reduce(a)?)
}

fn smallest(t: &tridiagonal::Tridiagonal) -> Result<f64> {
    let mut values = t.d.clone();
    if sterf::values(&mut values, &mut t.e.clone()).is_err() {
        values = fallback::values(&t.d, &t.e)?.0;
    }
    Ok(values.into_iter().fold(f64::INFINITY, f64::min) * (1. / t.scale))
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
        let diag = a[(k, k)];
        if diag == 0. {
            return f64::NEG_INFINITY;
        }
        logdet += math::ln(diag.abs());
        if diag.abs() >= f64::MIN_POSITIVE {
            let inv = 1. / diag;
            for i in k + 1..n {
                a[(i, k)] *= inv;
            }
        } else {
            // dgetrf2 divides directly when the reciprocal could overflow
            for i in k + 1..n {
                a[(i, k)] /= diag;
            }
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

    fn measurements(m: usize, n: usize) -> Dense {
        Dense::from_fn(m, n, |i, j| {
            let (i, j) = (i + 1, j + 1);
            ((i * 13 + j * 7 + i * j * 5) % 19) as f64 - 9.
        })
    }

    fn gram(n: usize) -> Dense {
        let x = measurements(n, 4);
        &x * x.transpose()
    }

    // this compares every entry when the reference build is linked to r's lapack
    #[cfg(feature = "reference-lapack")]
    #[test]
    #[ignore = "requires the reference blas and lapack used by r 4.6.1 on apple silicon"]
    fn standalone_matches_reference_lapack() {
        use super::super::reference;

        for n in [1, 2, 4, 5, 12, 25, 26, 32, 33, 65, 128, 151, 257] {
            let a = gram(n);
            assert_eq!(
                minimum(&a).unwrap(),
                reference::minimum(&a).unwrap(),
                "minimum, n={n}"
            );
            assert_eq!(is_spd(&a), reference::is_spd(&a), "cholesky, n={n}");
            let (w, z) = eigen(reduce(&a).unwrap()).unwrap();
            let (values, vectors) = reference::eigen(&a).unwrap();
            assert_eq!(w, values, "eigenvalues, n={n}");
            assert!(z == vectors, "eigenvectors, n={n}");
            assert!(
                negative_eigen(&a).unwrap() == reference::negative_eigen(&a).unwrap(),
                "correction, n={n}"
            );
            let b = a + Dense::identity(n, n);
            assert_eq!(
                log_determinant(&b),
                reference::log_determinant(&b),
                "determinant, n={n}"
            );
            for (m, p) in [(n, n), (2 * n + 1, n), (n, 2 * n + 1), (n, n + 2)] {
                let x = measurements(m, p);
                let (s, v) = svd(&x).unwrap();
                let (values, vectors) = reference::svd(&x).unwrap();
                assert_eq!(s, values, "singular values, {m} by {p}");
                assert!(v == vectors, "right singular vectors, {m} by {p}");
            }
        }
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
            let (d, v) = eigen(reduce(&gram(n)).unwrap()).unwrap();
            assert_eq!(
                (d[0], d[n - 1], v[(0, 0)], v[(n - 1, n - 1)]),
                (first, last, x, y)
            );
        }
    }

    #[test]
    fn thin_svd_matches_r_on_both_sides_of_the_divide_and_conquer_cutoff() {
        for (m, n, first, last, x, y) in [
            (
                5,
                5,
                20.95257195197271,
                6.165721031397937e-16,
                0.5419221082442407,
                -0.4999999999999998,
            ),
            (
                5,
                17,
                30.2332155877944,
                12.594223901918578,
                0.0028171236502179246,
                -0.24002621339925206,
            ),
            (
                16,
                6,
                28.56910289736163,
                15.37559374904773,
                -0.020213403121637715,
                0.6338737234947375,
            ),
            (
                26,
                26,
                59.27058298156807,
                4.113958398422707e-15,
                0.31794990362282555,
                -0.08078477610456766,
            ),
            (
                133,
                135,
                253.69628866157603,
                5.325169652481324e-15,
                0.1412552427712891,
                -0.00482418857492898,
            ),
            (
                257,
                129,
                347.83189855319273,
                5.942710373302594e-15,
                0.10221728273439622,
                -0.003613996388631252,
            ),
        ] {
            let (s, v) = svd(&measurements(m, n)).unwrap();
            let k = m.min(n);
            assert_eq!(v.shape(), (n, k));
            assert_eq!(
                (s[0], s[k - 1], v[(0, 0)], v[(n - 1, k - 1)]),
                (first, last, x, y),
                "{m} by {n}"
            );
        }
    }

    #[test]
    fn scaling_can_change_the_order_of_tied_vectors() {
        let a = Dense::from_fn(29, 29, |i, j| if i.abs_diff(j) == 1 { 1. } else { 0. });
        let (_, v) = svd(&a).unwrap();
        assert_eq!(v[(0, 14)], 0.);
        assert_eq!(v[(1, 14)], 0.3631480506839973);

        let a = Dense::from_fn(13, 13, |i, j| if i == j { 1e204 } else { 0.25e204 });
        let (w, v) = eigen(reduce(&a).unwrap()).unwrap();
        assert_eq!(w[0], 4.000000000000002e204);
        assert_eq!(v[(12, 1)], 0.19585727096863983);
        assert_eq!(v[(12, 11)], -0.3439883333546755);
    }

    #[test]
    fn inverse_iteration_recovers_a_cluster_that_mrrr_cannot_split() {
        let d = [1e-8, 0., 1e-30, 0., 1e-16];
        let e = [1e-10, 1e-13, 1., 0.1];
        assert!(mrrr::eigen(&d, &e).is_err());
        let a = Dense::from_fn(5, 5, |i, j| match i.abs_diff(j) {
            0 => d[i],
            1 => e[i.min(j)],
            _ => 0.,
        });
        let (values, vectors) = eigen(reduce(&a).unwrap()).unwrap();
        assert_eq!(
            values,
            [
                1.004987562112089,
                1.0000999944859174e-8,
                1.831867990631513e-16,
                -1.0000777983520973e-12,
                -1.004987562112089
            ]
        );
        assert_eq!(vectors[(1, 2)], -0.009947909606002763);
        assert_eq!(vectors[(4, 2)], 0.9949879491774244);
    }

    #[test]
    fn a_subnormal_pivot_can_have_a_finite_log_determinant() {
        let a = Dense::from_column_slice(2, 2, &[f64::from_bits(64), f64::from_bits(32), 1., 1.]);
        assert_eq!(log_determinant(&a), -740.9743360185814);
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
