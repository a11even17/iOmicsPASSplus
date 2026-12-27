use crate::math::Fma;
use std::io::Write;
use std::path::Path;

use anyhow::{Result, ensure};

use super::data::{Assay, Feature, Samples};
use crate::Config;
use crate::output::{Num, write_file};
use crate::stats::{NA, mean};

fn distance(x: &[f64], y: &[f64], samples: &[usize], weighted: bool) -> f64 {
    let (mut sum, mut count, mut square) = (0., 0, 0.);
    for &s in samples {
        if x[s] != NA && y[s] != NA {
            let d = x[s] - y[s];
            square = d * d;
            count += 1;
        } else if weighted {
            continue;
        }
        // the block search carries the last squared difference across gaps
        sum += square;
    }
    if weighted {
        sum /= count as f64;
    }
    sum.sqrt()
}

fn block_for(
    target: usize,
    assay: &Assay,
    features: &[Feature],
    samples: &[usize],
    limit: usize,
) -> Vec<usize> {
    let mut left = assay.order.clone();
    loop {
        let seed = left[0];
        let mut d: Vec<_> = left
            .iter()
            .skip(1)
            .map(|&j| {
                (
                    j,
                    distance(&features[seed].values, &features[j].values, samples, false),
                )
            })
            .collect();
        d.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut len = (limit - 1).min(d.len());
        // a tie at the block boundary keeps all the tied rows
        while len > 0 && len < d.len() && d[len].1 == d[len - 1].1 {
            len += 1;
        }
        let mut block = vec![seed];
        block.extend(d[..len].iter().map(|&(i, _)| i));
        if block.contains(&target) {
            return block;
        }
        let selected: std::collections::HashSet<_> = block.into_iter().collect();
        left.retain(|i| !selected.contains(i));
        if left.len() < limit {
            left.sort_unstable_by_key(|&i| &features[i].tag);
            return left;
        }
    }
}

fn impute(assay: &Assay, rows: &mut [Feature], samples: &[usize], cfg: &Config) -> Result<()> {
    // the knn counter stays at zero, so only a literal ID0 row can receive the estimates
    let Some(&target) = assay.by_name.get("ID0") else {
        return Ok(());
    };
    if !assay.order.contains(&target) {
        return Ok(());
    }
    let candidates = block_for(target, assay, rows, samples, cfg.block_size);
    let mut result = rows[target].values.clone();
    for &pos in &assay.missing {
        let Some(&idx) = assay.order.get(pos) else {
            continue;
        };
        let x = &rows[idx].values;
        let mut distances: Vec<_> = candidates
            .iter()
            .map(|&i| (i, distance(x, &rows[i].values, samples, true)))
            .collect();
        distances.sort_by(|a, b| a.1.total_cmp(&b.1));
        for &s in samples {
            if x[s] != NA {
                continue;
            }
            let neighbors: Vec<_> = distances
                .iter()
                .copied()
                .filter(|&(i, _)| rows[i].values[s] != NA)
                .take(cfg.k)
                .collect();
            if neighbors.len() < cfg.k {
                result[s] = mean(assay.order.iter().map(|&j| rows[j].values[s]));
            } else {
                ensure!(
                    neighbors.iter().all(|(_, d)| !d.is_nan()),
                    "no shared observations for knn imputation"
                );
                let normalizer: f64 = neighbors.iter().map(|&(_, d)| 1. / d).sum();
                result[s] = neighbors.iter().fold(0., |sum, &(i, d)| {
                    (1. / (d * normalizer)).fma(rows[i].values[s], sum)
                });
            }
        }
    }
    rows[target].values = result;
    Ok(())
}

pub fn run(
    assay: &Assay,
    rows: &mut [Feature],
    samples: &Samples,
    cfg: &Config,
    dump: Option<&Path>,
) -> Result<()> {
    if assay.missing.is_empty() {
        return Ok(());
    }
    let available: Vec<_> = (0..samples.ids.len())
        .filter(|&i| assay.present[i] && samples.has_prior(i))
        .collect();
    impute(assay, rows, &available, cfg)?;
    if let Some(dir) = dump {
        let path = dir.join(format!("imputedData_data{}.txt", assay.kind));
        write_file(&path, |out| {
            write!(out, "Gene")?;
            for &s in &available {
                write!(out, "\t{}", samples.ids[s])?;
            }
            writeln!(out)?;
            for &i in &assay.order {
                write!(out, "{}", rows[i].name)?;
                for &s in &available {
                    write!(out, "\t")?;
                    let val = rows[i].values[s];
                    if val != NA {
                        write!(out, "{}", Num(val))?;
                    }
                }
                writeln!(out)?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leading_gaps_start_at_zero_and_weighted_distances_skip_gaps() {
        let a = [NA, 3., NA, 2.];
        let b = [1., 1., 0., 1.];
        let ids = [0, 1, 2, 3];
        assert_eq!(distance(&a, &b, &ids, false), 3.);
        assert_eq!(distance(&a, &b, &ids, true), 2.5_f64.sqrt());
    }
}
