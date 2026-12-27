use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use csv::StringRecord;

use crate::matrix::{Matrix, moments};
use crate::output::{RNum, write_file};
use crate::table::{Table, number};

#[derive(Debug, Clone)]
pub struct PredictOptions {
    pub standardize: bool,
    pub log2: bool,
    pub prior: Option<PathBuf>,
    pub prop: f64,
}

impl Default for PredictOptions {
    fn default() -> Self {
        Self {
            standardize: true,
            log2: false,
            prior: None,
            prop: 0.8,
        }
    }
}

pub struct Prediction {
    pub id: String,
    pub scores: Vec<f64>,
    pub probabilities: Vec<f64>,
    pub assigned: Option<String>,
}

pub struct Predictions {
    pub labels: Vec<String>,
    pub rows: Vec<Prediction>,
    pub matched: usize,
    pub required: usize,
}

impl Predictions {
    pub fn write(&self, path: &Path) -> Result<()> {
        write_file(path, |out| {
            write!(out, "ID")?;
            for g in &self.labels {
                write!(out, "\t{g}_DiscriminantScore")?;
            }
            for g in &self.labels {
                write!(out, "\t{g}_ClassProbability")?;
            }
            writeln!(out, "\tAssignedClass")?;
            for row in &self.rows {
                write!(out, "{}", row.id)?;
                for &value in row.scores.iter().chain(&row.probabilities) {
                    write!(out, "\t{}", RNum(value))?;
                }
                writeln!(out, "\t{}", row.assigned.as_deref().unwrap_or("NA"))?;
            }
            Ok(())
        })
    }
}

fn priors(path: &Path, groups: &[String]) -> Result<HashMap<String, Vec<f64>>> {
    let mut table = Table::open(path)?;
    let cols = groups
        .iter()
        .map(|name| {
            table
                .header
                .iter()
                .position(|h| h == name)
                .with_context(|| format!("missing prior column {name}"))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut row = StringRecord::new();
    let mut p = HashMap::new();
    while table.read(&mut row)? {
        let values = cols
            .iter()
            .map(|&i| number(&row[i]))
            .collect::<Result<Vec<_>>>()?;
        p.entry(row[0].to_owned()).or_insert(values);
    }
    Ok(p)
}

pub fn predict(parameters: &Path, data: &Path, opts: &PredictOptions) -> Result<Predictions> {
    ensure!(
        (0.0..=1.).contains(&opts.prop),
        "prop must be between zero and one"
    );
    let mut matrix = Matrix::read(data)?;
    if opts.log2 {
        for x in matrix.values.iter_mut().flatten() {
            *x = x.log2();
        }
    }
    if opts.standardize {
        let stats: Vec<_> = matrix.values.iter().map(|row| moments(row)).collect();
        for (row, &(mu, _)) in matrix.values.iter_mut().zip(&stats) {
            for (k, x) in row.iter_mut().enumerate() {
                // the r predictor indexes sd by sample column after centering each feature
                *x = (*x - mu) / stats.get(k).map_or(f64::NAN, |&(_, sd)| sd);
            }
        }
    }
    // a partial signature uses match(), so keep the first occurrence of each name
    let mut indices = HashMap::with_capacity(matrix.names.len());
    let mut duplicates = HashSet::new();
    for (i, name) in matrix.names.iter().enumerate().rev() {
        if indices.insert(name.as_str(), i).is_some() {
            duplicates.insert(name.as_str());
        }
    }
    let mut params = Table::open(parameters)?;
    ensure!(
        params.header.len() >= 8
            && params.header.iter().take(6).eq([
                "GeneA",
                "GeneB",
                "InteractionType",
                "Sign",
                "Si",
                "So"
            ]),
        "expected PredictiveEdges_Parameters.txt with at least two classes"
    );
    let labels = params
        .header
        .iter()
        .skip(6)
        .map(|s| {
            s.strip_suffix("_Xikbar")
                .map(str::to_owned)
                .with_context(|| format!("invalid centroid header {s}"))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut genes = HashSet::new();
    let mut row = StringRecord::new();
    let mut scores = vec![vec![0.; labels.len()]; matrix.samples.len()];
    let mut usable = 0;
    while params.read(&mut row)? {
        genes.insert(row[0].to_owned());
        genes.insert(row[1].to_owned());
        let (Some(&a), Some(&b)) = (indices.get(&row[0]), indices.get(&row[1])) else {
            continue;
        };
        usable += 1;
        let sign = number(&row[3])?;
        let scale = number(&row[4])? + number(&row[5])?;
        let centers = row.iter().skip(6).map(number).collect::<Result<Vec<_>>>()?;
        for (s, sample) in scores.iter_mut().enumerate() {
            let x = matrix.values[a][s] + sign * matrix.values[b][s];
            for (g, mu) in centers.iter().enumerate() {
                let diff = x - mu;
                let term = diff * diff / (scale * scale);
                if !term.is_nan() {
                    sample[g] += term;
                }
            }
        }
    }
    let matched = genes
        .iter()
        .filter(|name| indices.contains_key(name.as_str()))
        .count();
    ensure!(usable > 0, "no complete predictive edges in test data");
    if matched == genes.len()
        && let Some(name) = duplicates.iter().find(|&&name| genes.contains(name))
    {
        anyhow::bail!("multiple rows for predictive feature {name}");
    }
    ensure!(
        matched as f64 / genes.len() as f64 >= opts.prop,
        "only {matched} of {} features found, below the requested proportion {}",
        genes.len(),
        opts.prop
    );
    let prior = opts
        .prior
        .as_deref()
        .map(|p| priors(p, &labels))
        .transpose()?;
    let mut rows = Vec::with_capacity(scores.len());
    for (id, mut scores) in matrix.samples.into_iter().zip(scores) {
        let p = prior
            .as_ref()
            .map(|all| {
                all.get(&id)
                    .with_context(|| format!("missing prior for {id}"))
            })
            .transpose()?;
        for (g, score) in scores.iter_mut().enumerate() {
            let prob = p.map_or(1. / labels.len() as f64, |v| v[g]);
            ensure!(
                prob.is_finite() && prob >= 0.,
                "invalid prior for {id} in {}",
                labels[g]
            );
            let prob = if prob == 0. { 1e-10 } else { prob };
            *score -= 2. * prob.ln();
        }
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut probabilities: Vec<_> = scores.iter().map(|x| (-0.5 * (x - max)).exp()).collect();
        let sum: f64 = probabilities.iter().filter(|p| !p.is_nan()).sum();
        for value in &mut probabilities {
            *value /= sum;
        }
        let best = probabilities
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let mut winners = labels
            .iter()
            .zip(&probabilities)
            .filter(|&(_, &p)| p == best);
        let mut assigned = winners.next().map(|(label, _)| label.clone());
        if winners.next().is_some() {
            assigned = Some("tied".to_owned());
        }
        rows.push(Prediction {
            id,
            scores,
            probabilities,
            assigned,
        });
    }
    Ok(Predictions {
        labels,
        rows,
        matched,
        required: genes.len(),
    })
}
