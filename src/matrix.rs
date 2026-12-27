use crate::math::Fma;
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

pub fn sample_ids(table: &Table, path: &Path) -> Result<Vec<String>> {
    let samples: Vec<_> = table.header.iter().skip(1).map(str::to_owned).collect();
    ensure!(!samples.is_empty(), "no samples in {}", path.display());
    ensure!(
        samples.iter().collect::<HashSet<_>>().len() == samples.len(),
        "duplicate sample id in {}",
        path.display()
    );
    Ok(samples)
}

pub fn read_values(path: &Path, row: &StringRecord, values: &mut Vec<f64>) -> Result<()> {
    values.clear();
    values.reserve(row.len() - 1);
    for field in row.iter().skip(1) {
        values.push(
            number(field).with_context(|| format!("reading {} in {}", &row[0], path.display()))?,
        );
    }
    Ok(())
}

impl Matrix {
    pub fn read(path: &Path) -> Result<Self> {
        let mut table = Table::input(path, 1)?;
        let samples = sample_ids(&table, path)?;
        let mut names = Vec::new();
        let mut values = Vec::new();
        let mut row = StringRecord::new();
        while table.read(&mut row)? {
            names.push(row[0].to_owned());
            let mut data = Vec::new();
            read_values(path, &row, &mut data)?;
            values.push(data);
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
        ss = delta.fma(delta, ss);
    }
    (mu, (ss / (n - 1.)).sqrt())
}
