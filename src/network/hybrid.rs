use super::{
    Dense,
    data::{CODES, Data},
    glasso::add_scaled,
    tables::sign,
};
use crate::table::{Table, number};
use anyhow::{Result, ensure};
use csv::StringRecord;
use std::collections::HashMap;
use std::path::Path;

pub(super) fn read_prior(path: &Path, data: &Data) -> Result<Dense> {
    let mut table = Table::open(path)?;
    ensure!(
        table.header.len() >= 5,
        "expected two nodes, a sign and two data types in {}",
        path.display()
    );
    let n = data.names.len();
    let mut ids = HashMap::new();
    for (i, name) in data.names.iter().enumerate() {
        ids.entry((data.layers[i], name.as_str())).or_insert(i);
    }
    let lookup = |kind: &str, name: &str| -> Result<Option<usize>> {
        let layer = CODES.iter().position(|&k| k.eq_ignore_ascii_case(kind));
        ensure!(
            layer.is_some(),
            "invalid prior network layer {kind}, expected X, Y or Z"
        );
        Ok(ids.get(&(layer.unwrap(), name)).copied())
    };
    let mut groups = Vec::new();
    let mut rows = vec![Vec::new(); n];
    let mut record = StringRecord::new();
    while table.read(&mut record)? {
        let (Some(a), Some(b)) = (
            lookup(&record[3], &record[0])?,
            lookup(&record[4], &record[1])?,
        ) else {
            continue;
        };
        let weight = number(&record[2])?;
        ensure!(
            weight.is_finite(),
            "missing or invalid weight for {} and {}",
            &record[0],
            &record[1]
        );
        if rows[a].is_empty() {
            groups.push(a);
        }
        rows[a].push((b, weight));
    }
    // keep a square matrix here, dropping redundant rows only makes sense for an edge list
    let mut prior = Dense::zeros(n, n);
    for a in groups {
        for &(b, weight) in &rows[a] {
            prior[(a, b)] = weight;
            prior[(b, a)] = weight;
        }
    }
    Ok(prior)
}

fn product(a: &Dense, b: &Dense) -> Dense {
    let n = a.nrows();
    let mut result = Dense::zeros(n, n);
    for (mut dst, col) in result.column_iter_mut().zip(b.column_iter()) {
        for (k, &x) in col.iter().enumerate() {
            if x != 0. {
                add_scaled(dst.as_mut_slice(), a.column(k).as_slice(), x);
            }
        }
    }
    result
}

pub(super) fn fuse(covariance: &Dense, partial: &Dense, prior: &Dense) -> Dense {
    let n = prior.nrows();
    let w = Dense::from_fn(n, n, |i, j| {
        let a = if i == j { 0 } else { sign(partial[(i, j)]) };
        0.5 * (a as f64 + prior[(i, j)])
    });
    let b = Dense::from_fn(n, n, |i, j| sign(w[(i, j)]) as f64 * covariance[(i, j)]);
    // b is symmetric, so the second product uses the same sparse columns
    let mut score = product(&product(&b, &w), &b);
    let scale = score.amax();
    if scale == 0. {
        return prior.clone();
    }
    for j in 0..n {
        for i in 0..n {
            let key = (i, j);
            let prior_only = (i == j || partial[key] == 0.) && prior[key] != 0.;
            let magnitude = score[key].abs() / scale;
            let signed = magnitude * sign(w[key]) as f64;
            score[key] = prior[key] + if prior_only { -signed } else { signed };
        }
    }
    score
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opposite_signs_cancel_in_union() {
        let prior = Dense::from_row_slice(2, 2, &[0., 1., 1., 0.]);
        let partial = Dense::from_row_slice(2, 2, &[1., -0.4, -0.4, 1.]);
        assert_eq!(fuse(&partial, &partial, &prior), prior);
    }
}
