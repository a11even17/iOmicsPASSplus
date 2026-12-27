use super::{
    Dense,
    glasso::{add_scaled, dot},
    householder::reflector,
};
use crate::math::Fma;

pub(super) struct Tridiagonal {
    pub a: Dense,
    pub d: Vec<f64>,
    pub e: Vec<f64>,
    pub tau: Vec<f64>,
    pub scale: f64,
}

// dsyevr reserves five columns of its 33n workspace before calling dsytrd
const PANEL: usize = 28;

pub(super) fn scaling(max: f64) -> f64 {
    let small = (f64::MIN_POSITIVE / f64::EPSILON).sqrt();
    let large = 1. / f64::MIN_POSITIVE.sqrt().sqrt();
    if max > 0. && max < small {
        small / max
    } else if max > large {
        large / max
    } else {
        1.
    }
}

pub(super) fn reduce(mut a: Dense) -> Tridiagonal {
    let n = a.nrows();
    let scale = if n == 1 { 1. } else { scaling(a.amax()) };
    if scale != 1. {
        a *= scale;
    }

    let mut tau = vec![0.; n - 1];
    let mut e = vec![0.; n - 1];
    let mut work = Dense::zeros(n, if n > 32 { PANEL } else { 1 });
    let mut start = 0;
    while start + 1 < n {
        let blocked = n - start > 32;
        let end = start + if blocked { PANEL } else { 1 };
        for j in start..end {
            let col = j - start;
            let (prev, rest) = a.as_mut_slice().split_at_mut(n * j);
            let (active, trailing) = rest.split_at_mut(n);
            for k in 0..col {
                let v = &prev[(start + k) * n..(start + k + 1) * n];
                add_scaled(&mut active[j..], &v[j..], -work[(j, k)]);
            }
            for k in 0..col {
                add_scaled(
                    &mut active[j..],
                    &work.column(k).as_slice()[j..],
                    -prev[(start + k) * n + j],
                );
            }

            let x = &mut active[j + 1..];
            tau[j] = reflector(x);
            e[j] = x[0];
            x[0] = 1.;
            let (w, next) = work.as_mut_slice().split_at_mut(n * col);
            let y = &mut next[j + 1..n];
            y.fill(0.);
            if !blocked && tau[j] == 0. {
                continue;
            }

            // the unblocked tail includes tau in dsymv, the panels apply it afterwards
            let alpha = if blocked { 1. } else { tau[j] };
            for (i, column) in trailing.chunks_exact(n).enumerate() {
                let v = &column[j + 1 + i..];
                add_scaled(&mut y[i..], v, alpha * x[i]);
                y[i] = alpha.fma(dot(&v[1..], &x[i + 1..]), y[i]);
            }
            if blocked {
                let v = &prev[start * n..];
                for (left, right) in [(v, &*w), (&*w, v)] {
                    for (l, r) in left.chunks_exact(n).zip(right.chunks_exact(n)) {
                        add_scaled(y, &l[j + 1..], -dot(&r[j + 1..], x));
                    }
                }
                for value in y.iter_mut() {
                    *value *= tau[j];
                }
            }
            add_scaled(y, x, -0.5 * tau[j] * dot(y, x));
        }
        // dsyr2k only writes the lower triangle, including the diagonal
        let (left, right) = a.as_mut_slice().split_at_mut(end * n);
        for (i, column) in right.chunks_exact_mut(n).enumerate() {
            let i = end + i;
            for (v, w) in left[start * n..]
                .chunks_exact(n)
                .zip(work.as_slice().chunks_exact(n))
            {
                add_scaled(&mut column[i..], &v[i..], -w[i]);
                add_scaled(&mut column[i..], &w[i..], -v[i]);
            }
        }
        for j in start..end {
            a[(j + 1, j)] = e[j];
        }
        start = end;
    }
    let d = (0..n).map(|i| a[(i, i)]).collect();
    Tridiagonal {
        a,
        d,
        e,
        tau,
        scale,
    }
}

// dlarnv uses a 48 bit state with four base 4096 digits
pub(super) fn random() -> impl FnMut() -> f64 {
    let mut seed = 0x001001001001_u64;
    move || {
        seed = seed.wrapping_mul(33952834046453) & ((1 << 48) - 1);
        seed as f64 / ((1_u64 << 47) as f64) - 1.
    }
}

// dstemr and dsyevr use selection sort, swapping a tied pair can change the final correction
pub(super) fn sort(values: &mut [f64], vectors: &mut Dense) {
    if values.is_sorted() {
        return;
    }
    let n = values.len();
    for i in 0..n {
        let mut index = i;
        for j in i + 1..n {
            if values[j] < values[index] {
                index = j;
            }
        }
        if index != i {
            values.swap(i, index);
            vectors.swap_columns(i, index);
        }
    }
}
