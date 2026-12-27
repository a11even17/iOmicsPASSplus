use super::{
    Dense, EPS, Result, add_scaled, householder, qr, rotation::Rotation, secular::Equation,
};
use crate::math;

pub(super) const LEAF: usize = 25;

// dbdsdc splits at negligible off-diagonals before building a balanced tree for each block
pub(super) fn solve(d: &mut [f64], e: &mut [f64]) -> Result<Dense> {
    let n = d.len();
    let mut v = Dense::identity(n, n);
    let norm = d.iter().chain(e.iter()).map(|x| x.abs()).fold(0., f64::max);
    if norm == 0. {
        return Ok(v);
    }
    let cut = 0.9 * EPS;
    for x in d.iter_mut() {
        *x *= 1. / norm;
        if x.abs() < cut {
            *x = cut.copysign(*x);
        }
    }
    for x in e.iter_mut() {
        *x *= 1. / norm;
    }
    let mut start = 0;
    for end in 1..=n {
        if end < n && e[end - 1].abs() >= cut {
            continue;
        }
        let size = end - start;
        if size == 1 && end == n {
            d[start] = d[start].abs();
        } else {
            let levels = if size <= LEAF {
                0
            } else {
                (math::ln(size as f64 / (LEAF + 1) as f64) / std::f64::consts::LN_2) as usize + 1
            };
            let block = divide(&mut d[start..end], &mut e[start..end - 1], levels)?;
            v.view_mut((start, start), (size, size)).copy_from(&block.v);
        }
        start = end;
    }
    for x in d {
        *x *= norm;
    }
    Ok(v)
}

struct Block {
    v: Dense,
    order: Vec<usize>,
}

fn divide(d: &mut [f64], e: &mut [f64], levels: usize) -> Result<Block> {
    let n = d.len();
    let m = e.len() + 1;
    if levels == 0 {
        return Ok(Block {
            v: qr::leaf(d, e)?,
            order: (0..n).collect(),
        });
    }
    let mid = n / 2;
    let left = divide(&mut d[..mid], &mut e[..mid], levels - 1)?;
    let right = divide(&mut d[mid + 1..], &mut e[mid + 1..], levels - 1)?;
    let (alpha, beta) = (d[mid], e[mid]);
    let mut v = Dense::zeros(m, m);
    v.view_mut((0, 0), left.v.shape()).copy_from(&left.v);
    v.view_mut((mid + 1, mid + 1), right.v.shape())
        .copy_from(&right.v);
    merge(d, v, left.order, right.order, alpha, beta)
}

fn merge_order(
    d: &[f64],
    left: impl IntoIterator<Item = usize>,
    right: impl IntoIterator<Item = usize>,
) -> Vec<usize> {
    let mut a = left.into_iter().peekable();
    let mut b = right.into_iter().peekable();
    let mut order = Vec::with_capacity(d.len());
    while let (Some(&i), Some(&j)) = (a.peek(), b.peek()) {
        if d[i] <= d[j] {
            order.push(i);
            a.next();
        } else {
            order.push(j);
            b.next();
        }
    }
    order.extend(a);
    order.extend(b);
    order
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Side {
    Left,
    Right,
    Both,
}

struct Pole {
    value: f64,
    weight: f64,
    column: usize,
    side: Side,
}

fn merge(
    d: &mut [f64],
    mut basis: Dense,
    left: Vec<usize>,
    right: Vec<usize>,
    alpha: f64,
    beta: f64,
) -> Result<Block> {
    let n = d.len();
    let m = basis.nrows();
    let mid = n / 2;
    let norm = d.iter().map(|x| x.abs()).fold(beta.abs(), f64::max);
    let (alpha, beta) = (alpha / norm, beta / norm);
    for v in d.iter_mut() {
        *v *= 1. / norm;
    }
    // rescaling can create a tie, so merge the two sorted halves afterwards
    let order = merge_order(d, left, right.into_iter().map(|i| mid + 1 + i));
    let tol = 8. * EPS * d[order[n - 2]].abs().max(alpha.abs()).max(beta.abs());
    let mut active = Vec::with_capacity(n);
    let mut deflated = Vec::new();
    let mut previous: Option<Pole> = None;
    for index in order {
        let (weight, side) = if index < mid {
            (alpha * basis[(mid, index)], Side::Left)
        } else {
            (beta * basis[(mid + 1, index)], Side::Right)
        };
        let mut pole = Pole {
            value: d[index],
            weight,
            column: index,
            side,
        };
        if weight.abs() <= tol {
            deflated.push(pole);
            continue;
        }
        if let Some(old) = previous {
            if (old.value - pole.value).abs() <= tol {
                let size = householder::length(weight, old.weight);
                let rotation = Rotation {
                    c: weight / size,
                    s: -old.weight / size,
                };
                rotation.columns(&mut basis, old.column, index, false);
                pole.weight = size;
                if old.side != side {
                    pole.side = Side::Both;
                }
                deflated.push(old);
            } else {
                active.push(old);
            }
        }
        previous = Some(pole);
    }
    active.extend(previous);
    let k = active.len() + 1;
    let mut v = Dense::zeros(m, m);
    let first = alpha * basis[(mid, mid)];
    let weight = if m > n {
        let last = beta * basis[(mid + 1, n)];
        let size = householder::length(first, last);
        let (c, s) = if size <= tol {
            (1., 0.)
        } else {
            (first / size, last / size)
        };
        for i in 0..=mid {
            v[(i, n)] = -s * basis[(i, mid)];
            basis[(i, mid)] *= c;
        }
        for i in mid + 1..m {
            basis[(i, mid)] = s * basis[(i, n)];
            v[(i, n)] = c * basis[(i, n)];
        }
        size.max(tol)
    } else if first.abs() <= tol {
        tol
    } else {
        first
    };
    // the deflated roots stay at the back in reverse order until the next merge
    for (j, pole) in deflated.iter().rev().enumerate() {
        d[k + j] = pole.value;
        v.column_mut(k + j).copy_from(&basis.column(pole.column));
    }
    if k == 1 {
        d[0] = weight.abs();
        d[1] = d[1].max(0.5 * tol);
        v.column_mut(0).copy_from(&basis.column(mid));
    } else {
        active[0].value = active[0].value.max(0.5 * tol);
        let transform = secular(&mut d[..k], weight, &active)?;
        // dlasd3 groups columns by support before the two products
        for j in 0..k {
            add_scaled(
                v.column_mut(j).as_mut_slice(),
                basis.column(mid).as_slice(),
                transform[(0, j)],
            );
        }
        for side in [Side::Left, Side::Right, Side::Both] {
            let range = match side {
                Side::Left => 0..mid + 1,
                Side::Right => mid + 1..m,
                Side::Both => 0..m,
            };
            for (i, pole) in active.iter().enumerate().filter(|(_, p)| p.side == side) {
                let source = basis.column(pole.column);
                let source = &source.as_slice()[range.clone()];
                for j in 0..k {
                    add_scaled(
                        &mut v.column_mut(j).as_mut_slice()[range.clone()],
                        source,
                        transform[(i + 1, j)],
                    );
                }
            }
        }
    }
    for x in d.iter_mut() {
        *x *= norm;
    }
    Ok(Block {
        v,
        order: merge_order(d, 0..k, (k..n).rev()),
    })
}

fn secular(d: &mut [f64], first: f64, active: &[Pole]) -> Result<Dense> {
    let k = d.len();
    let mut poles = vec![0.; k];
    let mut weights = vec![first; k];
    for (i, p) in active.iter().enumerate() {
        poles[i + 1] = p.value;
        weights[i + 1] = p.weight;
    }
    let norm = householder::norm(&weights);
    for w in &mut weights {
        *w *= 1. / norm;
    }
    let mut minus = Dense::zeros(k, k);
    let mut plus = Dense::zeros(k, k);
    for (j, value) in d.iter_mut().enumerate() {
        let mut left = minus.column_mut(j);
        let mut right = plus.column_mut(j);
        let mut equation = Equation {
            d: &poles,
            z: &weights,
            rho: norm * norm,
            minus: left.as_mut_slice(),
            plus: right.as_mut_slice(),
        };
        *value = equation.root(j)?;
    }
    // reconstruct the weights from the distances before normalizing the right vectors
    for i in 0..k {
        let mut weight = minus[(i, k - 1)] * plus[(i, k - 1)];
        for j in 0..k - 1 {
            let other = if j < i { j } else { j + 1 };
            weight *= minus[(i, j)] * plus[(i, j)]
                / (poles[i] - poles[other])
                / (poles[i] + poles[other]);
        }
        weights[i] = weight.abs().sqrt().copysign(weights[i]);
    }
    for j in 0..k {
        for i in 0..k {
            plus[(i, j)] = weights[i] / minus[(i, j)] / plus[(i, j)];
        }
        let norm = householder::norm(plus.column(j).as_slice());
        for x in plus.column_mut(j).iter_mut() {
            *x /= norm;
        }
    }
    Ok(plus)
}
