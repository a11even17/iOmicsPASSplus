use std::collections::HashSet;
use std::path::Path;

use crate::table::{Table, number};
use anyhow::{Context, Result, ensure};
use csv::StringRecord;

pub struct Matrix {
    pub samples: Vec<String>,
    pub names: Vec<String>,
    pub values: Vec<Vec<f64>>,
}

impl Matrix {
    pub fn read(path: &Path) -> Result<Self> {
        let mut table = Table::open(path)?;
        let samples: Vec<_> = table.header.iter().skip(1).map(str::to_owned).collect();
        ensure!(!samples.is_empty(), "no samples in {}", path.display());
        ensure!(
            samples.iter().collect::<HashSet<_>>().len() == samples.len(),
            "duplicate sample id in {}",
            path.display()
        );
        let mut names = Vec::new();
        let mut values = Vec::new();
        let mut row = StringRecord::new();
        while table.read(&mut row)? {
            names.push(row[0].to_owned());
            values.push(
                row.iter()
                    .skip(1)
                    .map(number)
                    .collect::<Result<Vec<_>>>()
                    .with_context(|| format!("reading {} in {}", &row[0], path.display()))?,
            );
        }
        ensure!(!names.is_empty(), "no features in {}", path.display());
        Ok(Self {
            samples,
            names,
            values,
        })
    }
}

// r's mean and sample sd use a second pass to correct the center
pub fn moments(row: &[f64]) -> (f64, f64) {
    let mut n = 0.;
    let mut sum = 0.;
    for &x in row {
        if !x.is_nan() {
            n += 1.;
            sum += x;
        }
    }
    let initial = sum / n;
    let correction: f64 = row
        .iter()
        .filter(|x| !x.is_nan())
        .map(|x| x - initial)
        .sum();
    let mu = initial + correction / n;
    if n < 2. {
        return (mu, f64::NAN);
    }
    let mut ss = 0.;
    for &x in row {
        if x.is_nan() {
            continue;
        }
        let delta = x - mu;
        ss = delta.mul_add(delta, ss);
    }
    (mu, (ss / (n - 1.)).sqrt())
}
