use super::{Dense, glasso};
use crate::math::Fma;

// pracma checks the upper cholesky factor after each diagonal correction
pub(super) fn positive(a: &mut Dense) -> bool {
    let n = a.nrows();
    for start in (0..n).step_by(64) {
        let end = (start + 64).min(n);
        if start > 0 {
            update(a, 0, start, end, start..end);
        }
        if !factor(a, start, end) {
            return false;
        }
        if end < n {
            if start > 0 {
                update(a, 0, start, end, end..n);
            }
            solve(a, start, end, n);
        }
    }
    true
}

// dpotrf2 splits each panel in half, a scalar pivot loop can change the sign of tiny pivots
fn factor(a: &mut Dense, start: usize, end: usize) -> bool {
    if end == start + 1 {
        let pivot = &mut a[(start, start)];
        if *pivot <= 0. || pivot.is_nan() {
            return false;
        }
        *pivot = pivot.sqrt();
        return true;
    }
    let mid = (start + end) / 2;
    if !factor(a, start, mid) {
        return false;
    }
    solve(a, start, mid, end);
    update(a, start, mid, end, mid..end);
    factor(a, mid, end)
}

fn solve(a: &mut Dense, start: usize, mid: usize, end: usize) {
    for j in mid..end {
        for i in start..mid {
            let mut x = a[(i, j)];
            for k in start..i {
                x = (-a[(k, i)]).fma(a[(k, j)], x);
            }
            a[(i, j)] = x / a[(i, i)];
        }
    }
}

fn update(a: &mut Dense, start: usize, mid: usize, end: usize, cols: std::ops::Range<usize>) {
    for j in cols {
        for i in mid..end.min(j + 1) {
            let x = glasso::dot(
                &a.column(i).as_slice()[start..mid],
                &a.column(j).as_slice()[start..mid],
            );
            a[(i, j)] -= x;
        }
    }
}
