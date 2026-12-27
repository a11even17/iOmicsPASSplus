use super::{
    Dense,
    householder::{self, Panel},
};

const WIDTH: usize = 32;

// dgesdd first reduces very tall inputs with qr and very wide inputs with lq
pub(super) fn factor(mut a: Dense, rowwise: bool) -> (Dense, Option<Dense>) {
    if rowwise {
        a = a.transpose();
    }
    let (m, n) = a.shape();
    let mut tau = vec![0.; n];
    let mut start = 0;
    while start < n {
        let end = if n - start > 128 { start + WIDTH } else { n };
        for j in start..end {
            let (prev, cols) = a.as_mut_slice()[..end * m].split_at_mut((j + 1) * m);
            let v = &mut prev[j * m + j..];
            tau[j] = householder::reflector(v);
            for col in cols.chunks_exact_mut(m) {
                householder::apply(v, tau[j], &mut col[j..], rowwise);
            }
        }
        if end < n {
            let v = a.columns(start, WIDTH).into_owned();
            let panel = Panel {
                v: &v,
                offset: start,
                rowwise,
            };
            panel.block(
                &tau[start..end],
                0,
                WIDTH,
                &mut a.as_mut_slice()[end * m..],
                true,
            );
        }
        start = end;
    }
    let r = Dense::from_fn(n, n, |i, j| if i > j { 0. } else { a[(i, j)] });
    if rowwise {
        (r.transpose(), Some(basis(&a, &tau)))
    } else {
        (r, None)
    }
}

// dorglq builds the thin basis in reverse, the last 128 rows are always unblocked
fn basis(a: &Dense, tau: &[f64]) -> Dense {
    let (m, n) = a.shape();
    let mut q = Dense::zeros(m, n);
    let panel = Panel {
        v: a,
        offset: 0,
        rowwise: true,
    };
    let mut end = n;
    let mut start = n.saturating_sub(128).div_ceil(WIDTH) * WIDTH;
    loop {
        if end != n {
            panel.block(tau, start, end, &mut q.as_mut_slice()[m * end..], false);
        }
        for j in (start..end).rev() {
            let col = a.column(j);
            let v = &col.as_slice()[j..];
            for x in q.as_mut_slice()[(j + 1) * m..end * m].chunks_exact_mut(m) {
                householder::apply(v, tau[j], &mut x[j..], true);
            }
            q[(j, j)] = 1. - tau[j];
            for i in j + 1..m {
                q[(i, j)] = -tau[j] * a[(i, j)];
            }
        }
        if start == 0 {
            break;
        }
        end = start;
        start -= WIDTH;
    }
    q
}
