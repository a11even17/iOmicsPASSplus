use crate::math::{self, Fma};
use std::io::Write;
use std::path::Path;

use anyhow::{Result, ensure};
use rayon::prelude::*;

use super::Prepared;
use super::graph::{Edge, Links};
use crate::output::{Num, write_file};
use crate::stats::{NA, mean, median};

pub struct Fit {
    pub center: Vec<f64>,
    pub si: Vec<f64>,
    pub so: f64,
    pub mk: Vec<f64>,
    pub adjusted: Vec<f64>,
    pub maxima: Vec<f64>,
}

impl Prepared {
    #[inline]
    pub(super) fn expression(&self, e: &Edge, s: usize, scoring: bool) -> f64 {
        let x = self.rows[e.a].values[s];
        let y = self.rows[e.b].values[s];
        if !e.between || self.normalize.is_none() {
            return if e.sign == 1 { x + y } else { x - y };
        }
        // the reference requests z from the x or y tag, which only has a reading in its own layer
        if e.sign == 1 {
            x + y - NA
        } else if self.normalize == Some('X') {
            (x - NA) - y
        } else if scoring {
            x - (y - NA)
        } else {
            x - y + NA
        }
    }

    fn expression_rows(&self, edges: &[Edge], out: &mut impl Write) -> Result<()> {
        for edge in edges {
            edge.write_key(&self.rows, out)?;
            for &s in self.samples.groups.iter().flatten() {
                write!(out, "\t{}", Num(self.expression(edge, s, false)))?;
            }
            writeln!(out)?;
        }
        Ok(())
    }

    pub fn write_expression(&self, dir: &Path) -> Result<()> {
        write_file(&dir.join("Expressiondata_edges.txt"), |out| {
            write!(out, "Edge")?;
            for &s in self.samples.groups.iter().flatten() {
                write!(out, "\t{}", self.samples.ids[s])?;
            }
            writeln!(out)?;
            let edges = &self.graph.edges;
            let chunk = (32768 / self.samples.common.len()).max(1);
            if edges.len() <= chunk {
                return self.expression_rows(edges, out);
            }
            // format a few batches at a time so the largest table never has to fit in memory
            let workers = rayon::current_num_threads().min(edges.len().div_ceil(chunk));
            let mut buffers = vec![Vec::new(); workers];
            for batch in edges.chunks(chunk * workers) {
                buffers
                    .par_iter_mut()
                    .zip(batch.par_chunks(chunk))
                    .try_for_each(|(buf, rows)| {
                        buf.clear();
                        self.expression_rows(rows, buf)
                    })?;
                for buf in &buffers[..batch.len().div_ceil(chunk)] {
                    out.write_all(buf)?;
                }
            }
            Ok(())
        })
    }

    pub(super) fn fit(&self, groups: &[Vec<usize>]) -> Result<Fit> {
        let n: usize = groups.iter().map(Vec::len).sum();
        let classes = groups.len();
        ensure!(
            n > classes && groups.iter().all(|g| !g.is_empty()),
            "not enough training samples in each class for the requested folds"
        );
        let mk: Vec<_> = groups
            .iter()
            .map(|g| (1. / g.len() as f64 + 1. / n as f64).sqrt())
            .collect();
        let edges = &self.graph.edges;
        let mut center = vec![0.; edges.len()];
        let mut si = vec![0.; edges.len()];
        let mut raw = vec![0.; edges.len() * classes];
        // only hold one group's expression values per worker, the variance uses the same values again
        let moments =
            |values: &mut Vec<f64>,
             (edge, mu, sd, means): (&Edge, &mut f64, &mut f64, &mut [f64])| {
                let mut sum = 0.;
                for (group, m) in groups.iter().zip(means.iter_mut()) {
                    values.clear();
                    values.extend(group.iter().map(|&s| self.expression(edge, s, false)));
                    *m = mean(values.iter().copied());
                    for &value in values.iter() {
                        let delta = value - *m;
                        sum += delta * delta;
                    }
                }
                // each class contributes equally, even when the sample counts differ
                *mu = mean(means.iter().copied());
                *sd = (sum / (n - classes) as f64).sqrt();
            };
        if edges.len() * n >= 65536 {
            (
                edges,
                &mut center,
                &mut si,
                raw.par_chunks_exact_mut(classes),
            )
                .into_par_iter()
                .with_min_len(256)
                .for_each_init(Vec::new, moments);
        } else {
            let mut values = Vec::new();
            for (i, means) in raw.chunks_exact_mut(classes).enumerate() {
                moments(&mut values, (&edges[i], &mut center[i], &mut si[i], means));
            }
        }
        let so = median(&mut si.clone());
        for (i, row) in raw.chunks_exact_mut(classes).enumerate() {
            for (d, &m) in row.iter_mut().zip(&mk) {
                *d = (*d - center[i]) / (m * (si[i] + so));
            }
        }

        let mut adjusted = vec![0.; raw.len()];
        let smooth = |(merged, inherited): &mut (Vec<usize>, Links),
                      (i, row): (usize, &mut [f64])| {
            let edge = &edges[i];
            let (left, right) = self.graph.endpoints(edge, inherited);
            let neighbors = merge(left, right, merged);
            for (g, d) in row.iter_mut().enumerate() {
                *d = adjust(raw[i * classes + g], neighbors, |j| raw[j * classes + g]);
            }
        };
        if edges.len() >= 4096 {
            adjusted
                .par_chunks_mut(classes)
                .enumerate()
                .with_min_len(512)
                .for_each_init(Default::default, smooth);
        } else {
            let mut scratch = Default::default();
            for item in adjusted.chunks_mut(classes).enumerate() {
                smooth(&mut scratch, item);
            }
        }
        let mut maxima = vec![0.0_f64; classes];
        for row in adjusted.chunks_exact(classes) {
            for (m, &d) in maxima.iter_mut().zip(row) {
                *m = m.max(d.abs());
            }
        }
        Ok(Fit {
            center,
            si,
            so,
            mk,
            adjusted,
            maxima,
        })
    }
}

// merge the sorted edge indices on demand, a hub shouldn't need a quadratic neighbor table
fn union<'a>(mut a: &'a [usize], mut b: &'a [usize]) -> impl Iterator<Item = usize> + 'a {
    std::iter::from_fn(move || {
        let next = match (a.first(), b.first()) {
            (Some(x), Some(y)) => *x.min(y),
            (Some(x), None) | (None, Some(x)) => *x,
            (None, None) => return None,
        };
        if a.first() == Some(&next) {
            a = &a[1..];
        }
        if b.first() == Some(&next) {
            b = &b[1..];
        }
        Some(next)
    })
}

// all classes share the same two ordered lists, reuse the storage on the next edge
fn merge<'a>(a: &Links, b: &Links, scratch: &'a mut Vec<usize>) -> [&'a [usize]; 2] {
    scratch.clear();
    scratch.extend(union(&a.within, &b.within));
    let split = scratch.len();
    scratch.extend(union(&a.between, &b.between));
    let (within, between) = scratch.split_at(split);
    [within, between]
}

fn adjust(d: f64, neighbors: [&[usize]; 2], value: impl Fn(usize) -> f64) -> f64 {
    let (mut agree, mut total) = (0, 0);
    let mut weighted = 0.;
    // the reference fuses the between term with the rounded within product
    for edges in neighbors {
        let count = edges.len();
        let (mut valid, mut sum) = (0, 0.);
        for &j in edges {
            let x = value(j);
            if x != NA {
                sum += x;
                valid += 1;
            }
            if (x > 0. && d > 0.) || (x < 0. && d < 0.) {
                agree += 1;
            }
        }
        if count > 0 {
            weighted = (count as f64).fma(sum / valid as f64, weighted);
            total += count;
        }
    }
    if total == 0 {
        return d;
    }
    let prop = agree as f64 / total as f64;
    let avg = weighted / total as f64;
    if prop < 0.5 || d * avg < 0. {
        return d;
    }
    let exp = math::exp((prop - 0.5) / 0.2);
    ((2. * exp) / (1. + exp)).fma(avg, d)
}

pub fn thresholds(threshold: f64, maxima: &[f64]) -> Vec<f64> {
    let avg = mean(maxima.iter().copied());
    if avg == 0. {
        return vec![0.; maxima.len()];
    }
    maxima.iter().map(|&m| (threshold / avg) * m).collect()
}

impl Fit {
    pub fn shrink(&self, i: usize, g: usize, cut: &[f64]) -> f64 {
        let d = self.adjusted[i * self.mk.len() + g];
        let diff = d.abs() - cut[g];
        let magnitude = if diff < 0. { 0. } else { diff };
        if d < 0. { -magnitude } else { magnitude }
    }

    pub fn centroid(&self, i: usize, g: usize, d: f64) -> f64 {
        if d == 0. {
            self.center[i]
        } else {
            self.center[i] + self.mk[g] * (self.si[i] + self.so) * d
        }
    }

    pub fn count(&self, cut: &[f64]) -> usize {
        self.adjusted
            .chunks_exact(cut.len())
            .filter(|row| row.iter().zip(cut).any(|(d, t)| d.abs() > *t))
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn union_keeps_lexical_order_and_counts_shared_neighbors_once() {
        assert_eq!(
            union(&[1, 2, 5, 6], &[0, 1, 2, 4, 6, 9]).collect::<Vec<_>>(),
            [0, 1, 2, 4, 5, 6, 9]
        );
        let a = Links {
            between: vec![0, 1],
            within: vec![0],
        };
        let b = Links {
            between: vec![1],
            within: vec![2],
        };
        let mut scratch = Vec::new();
        let neighbors = merge(&a, &b, &mut scratch);
        let d = adjust(1., neighbors, |i| [3., -2., -1.][i]);
        assert_eq!(d, 1.75);
        assert_eq!(adjust(-2., neighbors, |_| 1.), -2.);
    }
}
