use super::Dense;
use crate::math::Fma;
use rayon::prelude::*;

pub(super) struct Tree {
    pub order: Vec<usize>,
    pub links: Vec<(usize, usize, f64)>,
}

// symmetric matrices have the same row and column tree, so cluster them once
pub(super) fn complete_linkage(a: &Dense) -> Tree {
    let n = a.ncols();
    let mut distances: Vec<Vec<_>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let x = a.column(i);
            (i + 1..n)
                .map(|j| {
                    x.iter()
                        .zip(a.column(j))
                        .fold(0f64, |s, (x, y)| {
                            let d = x - y;
                            d.fma(d, s)
                        })
                        .sqrt()
                })
                .collect()
        })
        .collect();
    let mut roots: Vec<_> = (0..n).collect();
    let mut active = vec![true; n];
    let mut nearest = vec![None; n];
    let mut links = Vec::with_capacity(n - 1);
    for _ in 1..n {
        let mut best = (0, 0, f64::INFINITY);
        for i in 0..n - 1 {
            if !active[i] {
                continue;
            }
            // only a row whose nearest neighbor was merged needs a new search
            let (j, d) = *nearest[i].get_or_insert_with(|| {
                let mut candidate = (i, f64::INFINITY);
                for (offset, &d) in distances[i].iter().enumerate() {
                    let j = i + offset + 1;
                    if active[j] && d < candidate.1 {
                        candidate = (j, d);
                    }
                }
                candidate
            });
            if d < best.2 {
                best = (i, j, d);
            }
        }
        let (i, j, height) = best;
        let (a, b) = (roots[i], roots[j]);
        // hclust puts singletons first, then earlier merges
        links.push((a.min(b), a.max(b), height));
        roots[i] = n + links.len() - 1;
        active[j] = false;
        nearest[i] = None;
        for k in 0..n {
            if !active[k] || k == i {
                continue;
            }
            let other = distances[k.min(j)][k.abs_diff(j) - 1];
            let d = &mut distances[k.min(i)][k.abs_diff(i) - 1];
            *d = d.max(other);
            if nearest[k].is_some_and(|(node, _)| node == i || node == j) {
                nearest[k] = None;
            }
        }
    }
    let mut order = Vec::with_capacity(n);
    let mut stack = vec![roots[0]];
    while let Some(node) = stack.pop() {
        if node < n {
            order.push(node);
        } else {
            let (left, right, _) = links[node - n];
            stack.extend([right, left]);
        }
    }
    Tree { order, links }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::Matrix;
    use crate::network::data::covariance;
    use std::path::Path;

    #[test]
    fn same_order_as_hclust_including_ties() {
        let matrix = Matrix::read(Path::new(
            "tests/fixtures/network/expected/Combined_data.txt",
        ))
        .unwrap();
        let x = Dense::from_fn(matrix.samples.len(), matrix.names.len(), |i, j| {
            matrix.values[j][i]
        });
        let tree = complete_linkage(&covariance(&x, false).unwrap());
        assert_eq!(tree.order, [5, 6, 0, 3, 4, 1, 2]);
        assert_eq!(
            complete_linkage(&Dense::identity(5, 5)).order,
            [4, 3, 2, 0, 1]
        );
    }
}
