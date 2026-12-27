use super::{
    Dense,
    glasso::{add_scaled, dot},
};

// the reference blas scales the two tails separately before summing squares
const fn power(exponent: i32) -> f64 {
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

pub(super) fn norm(x: &[f64]) -> f64 {
    const UP: f64 = power(537);
    const DOWN: f64 = power(-538);
    let (mut small, mut mid, mut large) = (0., 0., 0.);
    for value in x {
        let a = value.abs();
        if a > power(486) {
            let y = a * DOWN;
            large = y.mul_add(y, large);
        } else if a < power(-511) {
            if large == 0. {
                let y = a * UP;
                small = y.mul_add(y, small);
            }
        } else {
            mid = a.mul_add(a, mid);
        }
    }
    if large > 0. {
        return (mid * DOWN).mul_add(DOWN, large).sqrt() / DOWN;
    }
    if small == 0. {
        return mid.sqrt();
    }
    if mid == 0. {
        return small.sqrt() / UP;
    }
    let (s, m) = (small.sqrt() / UP, mid.sqrt());
    let big = s.max(m);
    let r = s.min(m) / big;
    (big * big * r.mul_add(r, 1.)).sqrt()
}

// dlapy2 rounds the division before squaring, unlike hypot
pub(super) fn length(x: f64, y: f64) -> f64 {
    let (x, y) = (x.abs(), y.abs());
    let (big, small) = (x.max(y), x.min(y));
    if small == 0. || big.is_infinite() {
        return big;
    }
    let r = small / big;
    big * r.mul_add(r, 1.).sqrt()
}

// dlarfg stores the new diagonal in the first slot, the leading one in the reflector is implicit
pub(super) fn reflector(x: &mut [f64]) -> f64 {
    let Some((alpha, tail)) = x.split_first_mut() else {
        return 0.;
    };
    let size = norm(tail);
    if size == 0. {
        return 0.;
    }
    const SAFE: f64 = f64::MIN_POSITIVE / (f64::EPSILON * 0.5);
    let mut beta = -length(*alpha, size).copysign(*alpha);
    let mut scaled = 0;
    while beta.abs() < SAFE && scaled < 20 {
        for v in tail.iter_mut() {
            *v *= 1. / SAFE;
        }
        beta *= 1. / SAFE;
        *alpha *= 1. / SAFE;
        scaled += 1;
    }
    if scaled != 0 {
        beta = -length(*alpha, norm(tail)).copysign(*alpha);
    }
    let tau = (beta - *alpha) / beta;
    let scale = 1. / (*alpha - beta);
    for v in tail {
        *v *= scale;
    }
    for _ in 0..scaled {
        beta *= SAFE;
    }
    *alpha = beta;
    tau
}

// for dlarf1f the first element of v is implicit and added after the dot product
pub(super) fn apply(v: &[f64], tau: f64, column: &mut [f64], rowwise: bool) {
    if tau == 0. {
        return;
    }
    let last = v[1..].iter().rposition(|&x| x != 0.).map_or(1, |i| i + 2);
    if last == 1 {
        column[0] *= 1. - tau;
        return;
    }
    let weight = dot(&v[1..last], &column[1..last]) + column[0];
    column[0] = (-tau).mul_add(weight, column[0]);
    if rowwise {
        for (x, y) in v[1..last].iter().zip(&mut column[1..last]) {
            *y = (-tau * x).mul_add(weight, *y);
        }
    } else {
        add_scaled(&mut column[1..last], &v[1..last], -tau * weight);
    }
}

// keep both qr and lq reflectors in columns, the two blas paths round the tail differently
pub(super) struct Panel<'a> {
    pub v: &'a Dense,
    pub offset: usize,
    pub rowwise: bool,
}

impl Panel<'_> {
    fn column(&self, j: usize) -> &[f64] {
        let n = self.v.nrows();
        &self.v.as_slice()[j * n + self.offset..(j + 1) * n]
    }

    fn product(&self, x: &[f64], j: usize, end: usize) -> f64 {
        let v = self.column(j);
        let mid = if self.rowwise { v.len() } else { end };
        let mut value = x[j];
        for i in j + 1..mid {
            value = x[i].mul_add(v[i], value);
        }
        value + dot(&x[mid..], &v[mid..])
    }

    // dlarft builds the triangular factor recursively, including its off-diagonal block
    fn triangular(&self, tau: &[f64], start: usize, end: usize, t: &mut Dense, base: usize) {
        if end == start + 1 {
            t[(start - base, start - base)] = tau[start];
            return;
        }
        let mid = (start + end) / 2;
        self.triangular(tau, start, mid, t, base);
        self.triangular(tau, mid, end, t, base);
        for j in mid..end {
            for i in start..mid {
                t[(i - base, j - base)] = self.product(self.column(i), j, end);
            }
        }
        let (a, b, c) = (start - base, mid - base, end - base);
        for j in b..c {
            for k in a..b {
                let x = -t[(k, j)];
                for i in a..k {
                    t[(i, j)] = x.mul_add(t[(i, k)], t[(i, j)]);
                }
                t[(k, j)] = x * t[(k, k)];
            }
        }
        for j in (b..c).rev() {
            for i in a..b {
                let mut value = t[(i, j)] * t[(j, j)];
                for k in b..j {
                    value = t[(i, k)].mul_add(t[(k, j)], value);
                }
                t[(i, j)] = value;
            }
        }
    }

    pub(super) fn block(
        &self,
        tau: &[f64],
        start: usize,
        end: usize,
        c: &mut [f64],
        transpose: bool,
    ) {
        let k = end - start;
        let mut t = Dense::zeros(k, k);
        self.triangular(tau, start, end, &mut t, start);
        let mut work = vec![0.; k];
        for column in c.chunks_exact_mut(self.v.nrows()) {
            let x = &mut column[self.offset..];
            for (j, w) in work.iter_mut().enumerate() {
                *w = self.product(x, start + j, end);
            }
            if transpose {
                for j in (0..k).rev() {
                    work[j] *= t[(j, j)];
                    for i in 0..j {
                        work[j] = work[i].mul_add(t[(i, j)], work[j]);
                    }
                }
            } else {
                for j in 0..k {
                    work[j] *= t[(j, j)];
                    for i in j + 1..k {
                        work[j] = work[i].mul_add(t[(j, i)], work[j]);
                    }
                }
            }
            for (j, &v) in work.iter().enumerate() {
                add_scaled(&mut x[end..], &self.column(start + j)[end..], -v);
            }
            for j in 0..k {
                let mut value = work[j];
                for i in 0..j {
                    let i = if self.rowwise { i } else { j - 1 - i };
                    value = work[i].mul_add(self.column(start + i)[start + j], value);
                }
                x[start + j] -= value;
            }
        }
    }

    pub(super) fn backtransform(&self, tau: &[f64], c: &mut Dense, workspace: usize) {
        // dormqr and dormlq reserve a 65 by 64 buffer before reducing their panel size
        let width = (workspace.saturating_sub(65 * 64) / c.ncols()).min(32);
        if width < 2 || tau.len() <= 32 {
            for (i, &weight) in tau.iter().enumerate().rev() {
                if weight != 0. {
                    let v = &self.column(i)[i..];
                    for mut col in c.column_iter_mut() {
                        apply(
                            v,
                            weight,
                            &mut col.as_mut_slice()[self.offset + i..],
                            self.rowwise,
                        );
                    }
                }
            }
        } else {
            for start in (0..tau.len()).step_by(width).rev() {
                self.block(
                    tau,
                    start,
                    (start + width).min(tau.len()),
                    c.as_mut_slice(),
                    false,
                );
            }
        }
    }
}
