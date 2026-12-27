use super::{
    Dense,
    glasso::{add_scaled, dot},
    householder::{apply, reflector},
};
use crate::math::Fma;

pub(super) struct Bidiagonal {
    pub d: Vec<f64>,
    pub e: Vec<f64>,
    pub tau: Vec<f64>,
    pub v: Dense,
    pub upper: bool,
}

const WIDTH: usize = 32;

// dgebrd alternates left and right reflectors, starting on the longer side
pub(super) fn reduce(mut a: Dense) -> Bidiagonal {
    let (m, n) = a.shape();
    let upper = m >= n;
    let k = m.min(n);
    let mut d = vec![0.; k];
    let mut e = vec![0.; k - 1];
    let mut tau = vec![0.; k - usize::from(upper)];
    let mut row = vec![0.; n];
    let mut work = vec![0.; m];
    let mut start = 0;
    if k > 128 {
        let mut block = Block {
            start: 0,
            x: Dense::zeros(m, WIDTH),
            y: Dense::zeros(n, WIDTH),
        };
        while k - start > 128 {
            block.start = start;
            for j in start..start + WIDTH {
                if upper {
                    d[j] = block.column(&mut a, j, j);
                    (e[j], tau[j]) = block.row(&mut a, j, j + 1, &mut row);
                } else {
                    (d[j], tau[j]) = block.row(&mut a, j, j, &mut row);
                    e[j] = block.column(&mut a, j + 1, j);
                }
            }
            block.update(&mut a);
            for j in start..start + WIDTH {
                a[(j, j)] = d[j];
                a[if upper { (j, j + 1) } else { (j + 1, j) }] = e[j];
            }
            start += WIDTH;
        }
    }
    for j in start..k {
        if upper {
            d[j] = left(&mut a, j, j);
            if j + 1 < k {
                (e[j], tau[j]) = right(&mut a, j, j + 1, &mut row, &mut work);
            }
        } else {
            (d[j], tau[j]) = right(&mut a, j, j, &mut row, &mut work);
            if j + 1 < k {
                e[j] = left(&mut a, j + 1, j);
            }
        }
    }
    // only the right reflectors are needed to map the scores back to features
    let v = a.transpose();
    Bidiagonal {
        d,
        e,
        tau,
        v,
        upper,
    }
}

fn left(a: &mut Dense, i: usize, j: usize) -> f64 {
    let m = a.nrows();
    let (prev, trailing) = a.as_mut_slice().split_at_mut((j + 1) * m);
    let v = &mut prev[j * m + i..];
    let tau = reflector(v);
    for col in trailing.chunks_exact_mut(m) {
        apply(v, tau, &mut col[i..], false);
    }
    v[0]
}

fn right(a: &mut Dense, i: usize, j: usize, row: &mut [f64], work: &mut [f64]) -> (f64, f64) {
    let n = a.ncols();
    for k in j..n {
        row[k] = a[(i, k)];
    }
    let tau = reflector(&mut row[j..]);
    for k in j..n {
        a[(i, k)] = row[k];
    }
    if tau != 0. {
        let w = &mut work[i + 1..];
        w.fill(0.);
        for (col, &scale) in a.column_iter().zip(row.iter()).skip(j + 1) {
            add_scaled(w, &col.as_slice()[i + 1..], scale);
        }
        for (v, x) in w
            .iter_mut()
            .zip(&mut a.column_mut(j).as_mut_slice()[i + 1..])
        {
            *v += *x;
            *x = (-tau).fma(*v, *x);
        }
        for (mut col, &scale) in a.column_iter_mut().zip(row.iter()).skip(j + 1) {
            add_scaled(&mut col.as_mut_slice()[i + 1..], w, -tau * scale);
        }
    }
    (row[j], tau)
}

// dlabrd saves the two rank updates until the whole panel is ready
struct Block {
    start: usize,
    x: Dense,
    y: Dense,
}

impl Block {
    fn column(&mut self, a: &mut Dense, i: usize, j: usize) -> f64 {
        let (m, n) = a.shape();
        let s = self.start;
        let (prev, current) = a.as_mut_slice().split_at_mut(j * m);
        let (active, trailing) = current.split_at_mut(m);
        let (head, v) = active.split_at_mut(i);
        for k in s..j {
            add_scaled(v, &prev[k * m + i..(k + 1) * m], -self.y[(j, k - s)]);
        }
        for (col, &scale) in self.x.column_iter().zip(&head[s..]) {
            add_scaled(v, &col.as_slice()[i..], -scale);
        }
        let tau = reflector(v);
        let value = v[0];
        v[0] = 1.;
        let (y, current) = self.y.as_mut_slice().split_at_mut((j - s) * n);
        let out = &mut current[j + 1..n];
        for (w, col) in out.iter_mut().zip(trailing.chunks_exact(m)) {
            *w = dot(&col[i..], v);
        }
        for k in s..j {
            let scale = -dot(&prev[k * m + i..(k + 1) * m], v);
            add_scaled(out, &y[(k - s) * n + j + 1..(k - s + 1) * n], scale);
        }
        let mut weights = [0.; WIDTH];
        for k in s..i {
            weights[k - s] = dot(&self.x.column(k - s).as_slice()[i..], v);
        }
        for (w, col) in out.iter_mut().zip(trailing.chunks_exact(m)) {
            *w = (*w - dot(&col[s..i], &weights[..i - s])) * tau;
        }
        value
    }

    fn row(&mut self, a: &mut Dense, i: usize, j: usize, row: &mut [f64]) -> (f64, f64) {
        let (m, n) = a.shape();
        let s = self.start;
        for k in j..n {
            row[k] = a[(i, k)];
        }
        for k in s..j {
            add_scaled(
                &mut row[j..],
                &self.y.column(k - s).as_slice()[j..],
                -a[(i, k)],
            );
        }
        let mut weights = [0.; WIDTH];
        for k in s..i {
            weights[k - s] = self.x[(i, k - s)];
        }
        for (col, value) in a.column_iter().zip(row.iter_mut()).skip(j) {
            *value -= dot(&col.as_slice()[s..i], &weights[..i - s]);
        }
        let tau = reflector(&mut row[j..]);
        let value = row[j];
        row[j] = 1.;
        for k in j..n {
            a[(i, k)] = row[k];
        }
        let (x, current) = self.x.as_mut_slice().split_at_mut((i - s) * m);
        let out = &mut current[i + 1..m];
        out.fill(0.);
        weights.fill(0.);
        for (col, &scale) in a.column_iter().zip(row.iter()).skip(j) {
            add_scaled(out, &col.as_slice()[i + 1..], scale);
            add_scaled(&mut weights[..i - s], &col.as_slice()[s..i], scale);
        }
        for k in s..j {
            let scale = -dot(&self.y.column(k - s).as_slice()[j..], &row[j..]);
            add_scaled(out, &a.column(k).as_slice()[i + 1..], scale);
        }
        for k in s..i {
            add_scaled(
                out,
                &x[(k - s) * m + i + 1..(k - s + 1) * m],
                -weights[k - s],
            );
        }
        for v in out {
            *v *= tau;
        }
        (value, tau)
    }

    fn update(&self, a: &mut Dense) {
        let m = a.nrows();
        let end = self.start + WIDTH;
        let (left, right) = a.as_mut_slice().split_at_mut(end * m);
        for (j, col) in right.chunks_exact_mut(m).enumerate() {
            let (top, dst) = col.split_at_mut(end);
            for k in 0..WIDTH {
                let start = (self.start + k) * m;
                add_scaled(dst, &left[start + end..start + m], -self.y[(end + j, k)]);
            }
            for k in 0..WIDTH {
                add_scaled(
                    dst,
                    &self.x.column(k).as_slice()[end..],
                    -top[self.start + k],
                );
            }
        }
    }
}
