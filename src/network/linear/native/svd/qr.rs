use super::{
    Dense, EPS, Result, ensure,
    rotation::{self, IDENTITY, Rotation, givens},
};

// the left factors never feed into the right singular vectors, including the merges
pub(super) fn upper(d: &mut [f64], e: &mut [f64]) {
    for i in 0..d.len() - 1 {
        let (rot, norm) = givens(d[i], e[i]);
        d[i] = norm;
        e[i] = rot.s * d[i + 1];
        d[i + 1] *= rot.c;
    }
}

pub(super) fn leaf(d: &mut [f64], e: &mut [f64]) -> Result<Dense> {
    let n = d.len();
    let m = e.len() + 1;
    let mut v = Dense::identity(m, m);
    if n < m {
        // dlasdq removes the extra column with rotations from the right
        for i in 0..n {
            let (rot, norm) = givens(d[i], e[i]);
            d[i] = norm;
            if i + 1 < n {
                e[i] = rot.s * d[i + 1];
                d[i + 1] *= rot.c;
            }
            rot.columns(&mut v, i, i + 1, true);
        }
        upper(d, e);
    }
    iterate(d, &mut e[..n - 1], &mut v)?;
    // dbdsqr sorts from the smaller end first, then dlasdq orders the leaf for the merge
    for (i, x) in d.iter_mut().enumerate() {
        if *x < 0. {
            v.column_mut(i).scale_mut(-1.);
        }
        *x = x.abs();
    }
    for end in (1..n).rev() {
        let mut k = 0;
        for i in 1..=end {
            if d[i] <= d[k] {
                k = i;
            }
        }
        d.swap(k, end);
        v.swap_columns(k, end);
    }
    for i in 0..n {
        let mut k = i;
        for j in i + 1..n {
            if d[j] < d[k] {
                k = j;
            }
        }
        d.swap(i, k);
        v.swap_columns(i, k);
    }
    Ok(v)
}

fn iterate(d: &mut [f64], e: &mut [f64], v: &mut Dense) -> Result<()> {
    let n = d.len();
    let tol = EPS.powf(-0.125).clamp(10., 100.) * EPS;
    let mut mu = d[0].abs();
    let mut low = mu;
    for i in 1..n {
        if low == 0. {
            break;
        }
        mu = d[i].abs() * (mu / (mu + e[i - 1].abs()));
        low = low.min(mu);
    }
    let threshold = (tol * (low / (n as f64).sqrt())).max((6 * n * n) as f64 * f64::MIN_POSITIVE);
    let mut remaining = 6 * n * n;
    let mut previous = None;
    let mut forward = true;
    let mut end = n;
    'next: while end > 1 {
        let last = end - 1;
        let mut max = d[last].abs();
        let mut first = last;
        while first > 0 {
            if e[first - 1].abs() <= threshold {
                e[first - 1] = 0.;
                break;
            }
            first -= 1;
            max = max.max(d[first].abs()).max(e[first].abs());
        }
        if first == last {
            end -= 1;
            continue;
        }
        if first + 1 == last {
            let (big, small, rot) = rotation::pair(d[first], e[first], d[last]);
            d[first] = big;
            d[last] = small;
            e[first] = 0.;
            rot.columns(v, first, last, false);
            end -= 2;
            continue;
        }
        if previous.is_none_or(|(a, b)| first > b || last < a) {
            forward = d[first].abs() >= d[last].abs();
        }
        let (from, to, edge) = if forward {
            (first, last, last - 1)
        } else {
            (last, first, first)
        };
        if e[edge].abs() <= tol * d[to].abs() {
            e[edge] = 0.;
            continue;
        }
        let mut mu = d[from].abs();
        let mut min = mu;
        for step in 0..last - first {
            let (i, j) = if forward {
                (first + step, first + step + 1)
            } else {
                (last - step - 1, last - step - 1)
            };
            if e[i].abs() <= tol * mu {
                e[i] = 0.;
                continue 'next;
            }
            mu = d[j].abs() * (mu / (mu + e[i].abs()));
            min = min.min(mu);
        }
        previous = Some((first, last));
        let mut shift = 0.;
        if n as f64 * tol * (min / max) > EPS.max(0.01 * tol) {
            shift = rotation::smaller(d[edge], e[edge], d[edge + 1]);
            if d[from] != 0. && (shift / d[from]).powi(2) < EPS {
                shift = 0.;
            }
        }
        ensure!(
            remaining >= last - first,
            "singular value qr did not converge"
        );
        remaining -= last - first;
        sweep(
            &mut d[first..end],
            &mut e[first..last],
            v,
            first,
            forward,
            shift,
        );
        if e[edge].abs() <= threshold {
            e[edge] = 0.;
        }
    }
    Ok(())
}

fn sweep(d: &mut [f64], e: &mut [f64], v: &mut Dense, base: usize, forward: bool, shift: f64) {
    // a backward sweep interchanges the roles of left and right rotations
    if !forward {
        d.reverse();
        e.reverse();
    }
    let last = d.len() - 1;
    let mut rotate = |i: usize, right: Rotation, left: Rotation| {
        if forward {
            right.columns(v, base + i, base + i + 1, true);
        } else {
            let j = base + last - i;
            Rotation {
                c: left.c,
                s: -left.s,
            }
            .columns(v, j - 1, j, true);
        }
    };
    if shift == 0. {
        let (mut right, mut left) = (IDENTITY, IDENTITY);
        for i in 0..last {
            let r;
            (right, r) = givens(d[i] * right.c, e[i]);
            if i > 0 {
                e[i - 1] = left.s * r;
            }
            (left, d[i]) = givens(left.c * r, d[i + 1] * right.s);
            rotate(i, right, left);
        }
        let h = d[last] * right.c;
        d[last] = h * left.c;
        e[last - 1] = h * left.s;
    } else {
        let mut f = (d[0].abs() - shift) * (d[0].signum() + shift / d[0]);
        let mut g = e[0];
        for i in 0..last {
            let (right, r) = givens(f, g);
            if i > 0 {
                e[i - 1] = r;
            }
            (f, e[i]) = right.apply(d[i], e[i]);
            g = right.s * d[i + 1];
            d[i + 1] *= right.c;
            let (left, r) = givens(f, g);
            d[i] = r;
            (f, d[i + 1]) = left.apply(e[i], d[i + 1]);
            if i + 1 < last {
                g = left.s * e[i + 1];
                e[i + 1] *= left.c;
            }
            rotate(i, right, left);
        }
        e[last - 1] = f;
    }
    if !forward {
        d.reverse();
        e.reverse();
    }
}
