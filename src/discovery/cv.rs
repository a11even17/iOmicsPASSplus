use std::io::Write;
use std::path::Path;

use anyhow::{Result, ensure};
use rand_mt::Mt;
use rayon::prelude::*;

use super::Prepared;
use super::pam::{Fit, thresholds};
use crate::output::{Num, write_file};
use crate::stats::mean;

const GRID: usize = 30;

fn split(groups: &[Vec<usize>], folds: usize, seed: u32) -> Vec<Vec<usize>> {
    let mut rng = Mt::new(seed);
    let mut tests = vec![Vec::new(); folds];
    for group in groups {
        let mut ids = group.clone();
        // libc++ shuffles forwards and rejects out of range draws from the low bits
        for i in 0..ids.len() - 1 {
            let remaining = ids.len() - i;
            let mask = remaining.next_power_of_two() - 1;
            let mut j = rng.next_u32() as usize & mask;
            while j >= remaining {
                j = rng.next_u32() as usize & mask;
            }
            ids.swap(i, i + j);
        }
        let mut start = 0;
        for (i, test) in tests.iter_mut().enumerate() {
            let size = group.len() / folds + usize::from(i < group.len() % folds);
            test.extend_from_slice(&ids[start..start + size]);
            start += size;
        }
    }
    tests
}

struct Errors {
    overall: f64,
    by_class: Vec<Option<f64>>,
    selected: usize,
}

impl Prepared {
    pub(super) fn scores(
        &self,
        fit: &Fit,
        cut: &[f64],
        samples: &[usize],
        selected: Option<&[usize]>,
    ) -> Vec<f64> {
        let k = cut.len();
        let mut scores = vec![0.; samples.len() * k];
        let mut centroids = vec![0.; k];
        // cv scores every edge, the final classification only uses surviving edges
        let edges = &self.graph.edges;
        let n = selected.map_or(edges.len(), <[usize]>::len);
        for pos in 0..n {
            let i = selected.map_or(pos, |ids| ids[pos]);
            let sd = fit.si[i] + fit.so;
            let denom = sd * sd;
            for (g, mu) in centroids.iter_mut().enumerate() {
                *mu = fit.centroid(i, g, fit.shrink(i, g, cut));
            }
            for (&s, row) in samples.iter().zip(scores.chunks_exact_mut(k)) {
                let x = self.expression(&edges[i], s, true);
                for (score, mu) in row.iter_mut().zip(&centroids) {
                    let d = x - mu;
                    *score += d * d / denom;
                }
            }
        }
        for (&s, row) in samples.iter().zip(scores.chunks_exact_mut(k)) {
            for (g, val) in row.iter_mut().enumerate() {
                *val -= 2. * self.samples.prior(s, g, selected.is_none()).ln();
            }
        }
        scores
    }

    fn errors(&self, fit: &Fit, test: &[usize], cut: &[f64]) -> Errors {
        let scores = self.scores(fit, cut, test, None);
        let mut size = vec![0; cut.len()];
        let mut misses = vec![0; cut.len()];
        for (&s, row) in test.iter().zip(scores.chunks_exact(cut.len())) {
            let g = self.samples.class[s];
            size[g] += 1;
            let mut best = 0;
            let mut tie = false;
            for i in 1..row.len() {
                if row[i] < row[best] {
                    best = i;
                    tie = false;
                } else if row[i] == row[best] {
                    tie = true;
                }
            }
            if tie || best != g {
                misses[g] += 1;
            }
        }
        Errors {
            overall: misses.iter().sum::<usize>() as f64 / test.len() as f64,
            by_class: misses
                .iter()
                .zip(size)
                .map(|(&m, n)| (n > 0).then(|| m as f64 / n as f64))
                .collect(),
            selected: fit.count(cut),
        }
    }

    pub fn cross_validate(&self, full: &Fit, folds: usize, seed: u32, dir: &Path) -> Result<f64> {
        ensure!(folds >= 2, "cross-validation needs at least two folds");
        let groups = &self.samples.groups;
        ensure!(
            groups.iter().all(|g| g.len() > 1),
            "cross-validation needs at least two samples per class"
        );
        // despite the original message saying smallest, the loop takes the largest class
        let folds = folds.min(groups.iter().map(Vec::len).max().unwrap());
        let tests = split(groups, folds, seed);
        let training: Vec<_> = tests
            .par_iter()
            .map(|test| {
                let mut held_out = vec![false; self.samples.ids.len()];
                for &s in test {
                    held_out[s] = true;
                }
                let mut train = groups.clone();
                for group in &mut train {
                    group.retain(|&s| !held_out[s]);
                }
                self.fit(&train)
            })
            .collect::<Result<_>>()?;
        let mut maxima = vec![0.0_f64; groups.len()];
        for fit in &training {
            for (m, &x) in maxima.iter_mut().zip(&fit.maxima) {
                *m = m.max(x);
            }
        }
        let step = mean(maxima.iter().copied()) / (GRID - 1) as f64;
        let grid: Vec<_> = (0..GRID)
            .map(|i| thresholds(i as f64 * step, &maxima))
            .collect();
        let results: Vec<_> = training
            .par_iter()
            .zip(&tests)
            .map(|(fit, test)| {
                grid.iter()
                    .map(|cut| self.errors(fit, test, cut))
                    .collect::<Vec<_>>()
            })
            .collect();

        let mut best = 0.;
        let mut min_error = f64::INFINITY;
        write_file(&dir.join("CVerrors.txt"), |out| {
            write!(out, "Threshold\tCVerror")?;
            for label in &self.samples.labels {
                write!(out, "\tCVerror_{label}")?;
            }
            writeln!(out, "\tMeanCV_NumEdgesSelected\tNumEdgesSelected")?;
            for (i, cut) in grid.iter().enumerate() {
                let threshold = i as f64 * step;
                let error = mean(results.iter().map(|fold| fold[i].overall));
                if error < min_error {
                    min_error = error;
                    best = threshold;
                }
                write!(out, "{}\t{}", Num(threshold), Num(error))?;
                for g in 0..groups.len() {
                    let e = mean(results.iter().filter_map(|fold| fold[i].by_class[g]));
                    write!(out, "\t{}", Num(e))?;
                }
                let avg = mean(results.iter().map(|fold| fold[i].selected as f64)).floor();
                writeln!(out, "\t{}\t{}", Num(avg), Num(full.count(cut) as f64))?;
            }
            Ok(())
        })?;
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stratified_remainders_go_in_the_first_folds() {
        let groups = vec![(0..7).collect(), (7..11).collect()];
        let tests = split(&groups, 5, 42);
        assert_eq!(
            tests.iter().map(Vec::len).collect::<Vec<_>>(),
            [3, 3, 2, 2, 1]
        );
        let mut samples = tests.concat();
        samples.sort_unstable();
        assert_eq!(samples, (0..11).collect::<Vec<_>>());
    }
}
