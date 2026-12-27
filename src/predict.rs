use crate::math;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use csv::StringRecord;

use crate::matrix::{moments, read_values, sample_ids};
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
    let mut table = Table::input(path, 1)?;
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

struct Measurements {
    samples: Vec<String>,
    values: HashMap<String, Vec<f64>>,
    duplicates: HashSet<String>,
}

fn measurements(
    path: &Path,
    opts: &PredictOptions,
    required: Option<&HashSet<String>>,
) -> Result<Measurements> {
    let mut table = Table::input(path, 1)?;
    let samples = sample_ids(&table, path)?;
    let mut values = HashMap::new();
    let mut duplicates = HashSet::new();
    let mut scale = vec![f64::NAN; samples.len()];
    let mut row = StringRecord::new();
    let mut data = Vec::new();
    let mut index = 0;
    while table.read(&mut row)? {
        let name = &row[0];
        let keep = required.is_none_or(|genes| genes.contains(name));
        // the r predictor uses the sd of input row k for sample k, even for unused features
        let need_scale = opts.standardize && index < scale.len();
        read_values(path, &row, &mut data)?;
        if keep || need_scale {
            if opts.log2 {
                for x in &mut data {
                    *x = math::log2(*x);
                }
            }
            if opts.standardize {
                let (mu, sd) = moments(&data);
                if need_scale {
                    scale[index] = sd;
                }
                for x in &mut data {
                    *x -= mu;
                }
            }
        }
        if keep {
            // match() uses the first row for repeated names in a partial signature
            if values.contains_key(name) {
                duplicates.insert(name.to_owned());
            } else {
                values.insert(name.to_owned(), std::mem::take(&mut data));
            }
        }
        index += 1;
    }
    ensure!(index > 0, "no features in {}", path.display());
    if opts.standardize {
        for row in values.values_mut() {
            for (x, sd) in row.iter_mut().zip(&scale) {
                *x /= sd;
            }
        }
    }
    Ok(Measurements {
        samples,
        values,
        duplicates,
    })
}

fn endpoints(row: &StringRecord, names: &mut HashSet<String>) {
    for gene in row.iter().take(2) {
        if !names.contains(gene) {
            names.insert(gene.to_owned());
        }
    }
}

pub fn predict(parameters: &Path, data: &Path, opts: &PredictOptions) -> Result<Predictions> {
    ensure!(
        (0.0..=1.).contains(&opts.prop),
        "prop must be between zero and one"
    );
    let mut params = Table::input(parameters, 2)?;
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
    // scan a small signature up front so a large assay can be streamed, keep large models single pass
    let filter = parameters
        .metadata()
        .is_ok_and(|p| p.is_file() && data.metadata().is_ok_and(|d| p.len() < d.len()));
    if filter {
        while params.read(&mut row)? {
            endpoints(&row, &mut genes);
        }
        params.rewind()?;
    }
    let matrix = measurements(data, opts, filter.then_some(&genes))?;
    let mut by_class = vec![vec![0.; matrix.samples.len()]; labels.len()];
    let mut expression = vec![0.; matrix.samples.len()];
    let mut usable = 0;
    while params.read(&mut row)? {
        if !filter {
            endpoints(&row, &mut genes);
        }
        let (Some(a), Some(b)) = (matrix.values.get(&row[0]), matrix.values.get(&row[1])) else {
            continue;
        };
        usable += 1;
        let sign = number(&row[3])?;
        let scale = number(&row[4])? + number(&row[5])?;
        let denom = scale * scale;
        for ((x, &a), &b) in expression.iter_mut().zip(a).zip(b) {
            *x = a + sign * b;
        }
        // score contiguous samples together while accumulating each class in the saved edge order
        for (field, scores) in row.iter().skip(6).zip(&mut by_class) {
            let mu = number(field)?;
            for (score, &x) in scores.iter_mut().zip(&expression) {
                let diff = x - mu;
                let term = diff * diff / denom;
                if !term.is_nan() {
                    *score += term;
                }
            }
        }
    }
    let matched = genes
        .iter()
        .filter(|name| matrix.values.contains_key(*name))
        .count();
    ensure!(usable > 0, "no complete predictive edges in test data");
    if matched == genes.len()
        && let Some(name) = matrix.duplicates.iter().find(|name| genes.contains(*name))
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
    let mut rows = Vec::with_capacity(matrix.samples.len());
    for (s, id) in matrix.samples.into_iter().enumerate() {
        let mut scores: Vec<_> = by_class.iter().map(|values| values[s]).collect();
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
            *score -= 2. * math::ln(prob);
        }
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut probabilities: Vec<_> =
            scores.iter().map(|x| math::exp(-0.5 * (x - max))).collect();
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
