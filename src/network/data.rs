use crate::math::{self, Fma};
use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result, ensure};

use super::{Dense, Layer, NetworkOptions, linear};
use crate::matrix::{Matrix, moments};
use crate::stats::median;

pub(super) const CODES: [&str; 3] = ["X", "Y", "Z"];

pub(super) struct Data {
    pub samples: Vec<String>,
    pub names: Vec<String>,
    pub layers: Vec<usize>,
    pub values: Dense,
}

impl Data {
    pub fn read(inputs: &[Layer], opts: &NetworkOptions) -> Result<Self> {
        ensure!(
            (1..=3).contains(&inputs.len()),
            "expected one to three input tables"
        );
        let tables: Vec<_> = inputs
            .iter()
            .map(|i| Matrix::read(&i.path))
            .collect::<Result<_>>()?;
        let mut samples = tables[0].samples.clone();
        for table in &tables[1..] {
            let ids: HashSet<_> = table.samples.iter().collect();
            samples.retain(|id| ids.contains(id));
        }
        let n = samples.len();
        ensure!(
            n >= 10,
            "only {n} common samples, network inference needs at least 10"
        );
        let p = tables.iter().map(|m| m.names.len()).sum();
        let mut values = Dense::zeros(n, p);
        let mut layers = Vec::with_capacity(p);
        let mut names = Vec::with_capacity(p);
        for (layer, table) in tables.into_iter().enumerate() {
            let index: HashMap<_, _> = table
                .samples
                .iter()
                .enumerate()
                .map(|(i, id)| (id, i))
                .collect();
            let columns: Vec<_> = samples.iter().map(|id| index[id]).collect();
            for (name, row) in table.names.into_iter().zip(table.values) {
                let mut col = values.column_mut(names.len());
                let mut missing = 0;
                for (value, &j) in col.iter_mut().zip(&columns) {
                    let x = row[j];
                    if x.is_nan() {
                        missing += 1;
                    } else {
                        ensure!(x.is_finite(), "non-finite measurement for {name}");
                        ensure!(
                            !opts.log_transform || x > 0.,
                            "cannot take log of {x} for {name}, use --no-log for preprocessed input"
                        );
                    }
                    *value = if opts.log_transform { math::ln(x) } else { x };
                }
                ensure!(
                    missing * 2 <= n,
                    "more than half the measurements are missing for {name}"
                );
                if opts.standardize {
                    let (mu, sd) = moments(col.as_slice());
                    ensure!(
                        sd.is_finite() && sd > 0.,
                        "cannot standardize constant feature {name}"
                    );
                    for x in col.iter_mut() {
                        *x = (*x - mu) / sd;
                    }
                }
                names.push(name);
                layers.push(layer);
            }
        }
        Ok(Self {
            samples,
            names,
            layers,
            values,
        })
    }

    pub fn key(&self, index: usize) -> String {
        format!("{}_data{}", self.names[index], CODES[self.layers[index]])
    }

    pub fn pca(&self, detect: bool) -> Result<Option<Pca>> {
        let complete: Vec<_> = (0..self.names.len())
            .filter(|&i| self.values.column(i).iter().all(|x| x.is_finite()))
            .collect();
        if complete.len() * 10 < self.names.len() * 7 || complete.len() < 2 {
            return Ok(None);
        }
        let mut pca = Pca::compute(self.values.select_columns(&complete))?;
        if detect {
            for axis in &pca.coordinates {
                let bound = 4. * moments(axis).1;
                let center = median(&mut axis.clone());
                for (&x, flagged) in axis.iter().zip(&mut pca.outliers) {
                    *flagged |= x > center + bound || x < center - bound;
                }
            }
        }
        Ok(Some(pca))
    }

    pub fn remove_outliers(&mut self, pca: &Pca) -> Vec<String> {
        let outliers: Vec<_> = self
            .samples
            .iter()
            .zip(&pca.outliers)
            .filter(|(_, flag)| **flag)
            .map(|(id, _)| id.clone())
            .collect();
        if !outliers.is_empty() {
            let kept: Vec<_> = (0..self.samples.len())
                .filter(|&i| !pca.outliers[i])
                .collect();
            self.values = self.values.select_rows(&kept);
            self.samples = kept.iter().map(|&i| self.samples[i].clone()).collect();
        }
        outliers
    }
}

pub(super) struct Pca {
    pub coordinates: [Vec<f64>; 2],
    pub percentages: [f64; 2],
    pub outliers: Vec<bool>,
}

impl Pca {
    pub fn compute(mut data: Dense) -> Result<Self> {
        let n = data.nrows();
        ensure!(
            n >= 2 && data.ncols() >= 2,
            "PCA needs two complete samples and features"
        );
        for mut col in data.column_iter_mut() {
            let mu = col.iter().sum::<f64>() / n as f64;
            for x in col.iter_mut() {
                *x -= mu;
            }
        }
        let (singular, v) = linear::svd(&data).context("computing principal components")?;
        let coordinates = std::array::from_fn(|i| {
            let mut column = vec![0.; n];
            for (x, &loading) in data.column_iter().zip(v.column(i).iter()) {
                super::glasso::add_scaled(&mut column, x.as_slice(), loading);
            }
            column
        });
        // NetDeconvolute labels the axes with the ratio of standard deviations
        let denom = ((n - 1) as f64).sqrt();
        let sum = singular.iter().map(|x| x / denom).sum::<f64>();
        let percentages = std::array::from_fn(|i| singular[i] / denom / sum * 100.);
        Ok(Self {
            coordinates,
            percentages,
            outliers: vec![false; n],
        })
    }
}

pub(super) fn covariance(data: &Dense, correlation: bool) -> Result<Dense> {
    let p = data.ncols();
    let mut s = Dense::zeros(p, p);
    for i in 0..p {
        for j in 0..=i {
            let xy = pair(
                data.column(i).as_slice(),
                data.column(j).as_slice(),
                correlation,
            );
            ensure!(
                xy.is_finite() && (i != j || xy > 0.),
                "invalid covariance for features {} and {}, check shared observations and constant rows",
                i + 1,
                j + 1
            );
            s[(i, j)] = xy;
            s[(j, i)] = xy;
        }
    }
    Ok(s)
}

fn pair(x: &[f64], y: &[f64], correlation: bool) -> f64 {
    // both centers need to use exactly the same sample subset as the cross product
    let mut count = 0.;
    let (mut mx, mut my) = (0., 0.);
    for (&a, &b) in x.iter().zip(y) {
        if !a.is_nan() && !b.is_nan() {
            count += 1.;
            mx += a;
            my += b;
        }
    }
    if count < 2. {
        return f64::NAN;
    }
    mx /= count;
    my /= count;
    let (mut xy, mut xx, mut yy) = (0., 0., 0.);
    for (&a, &b) in x.iter().zip(y) {
        if !a.is_nan() && !b.is_nan() {
            let dx = a - mx;
            let dy = b - my;
            xy = dx.fma(dy, xy);
            if correlation {
                xx = dx.fma(dx, xx);
                yy = dy.fma(dy, yy);
            }
        }
    }
    let df = count - 1.;
    let cov = xy / df;
    if correlation {
        (cov / ((xx / df).sqrt() * (yy / df).sqrt())).clamp(-1., 1.)
    } else {
        cov
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_means_and_sample_variance() {
        let x = [3., f64::NAN, 50., 7.];
        let y = [1., 10., f64::NAN, 4.];
        assert_eq!(pair(&x, &y, false), 6.);
        assert!((pair(&x, &y, true) - 1.).abs() < 1e-14);
        assert!(pair(&[1., 1.], &[1., 2.], true).is_nan());
    }
}
