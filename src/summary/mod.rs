mod edges;

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use csv::StringRecord;
use icu_collator::Collator;

use crate::output::{publish, write_file};
use crate::report::read_cv;

#[derive(Clone, Debug, Default)]
pub struct Options {
    pub threshold: Option<f64>,
    pub min_thres: Option<f64>,
    pub group: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Summary {
    pub selected: usize,
    pub samples: usize,
    pub accuracy: f64,
    pub label_accuracy: f64,
    pub min_thres: Option<f64>,
    pub cv_error: Option<f64>,
}

pub fn summarize(input: &Path, output: &Path, opts: &Options) -> Result<Summary> {
    let file = input.join("CVerrors.txt");
    let cv = if file.try_exists()? {
        read_cv(&file)?.1
    } else {
        Vec::new()
    };
    let min_thres = opts.min_thres.or_else(|| {
        cv.iter()
            .min_by(|a, b| a.error.total_cmp(&b.error))
            .map(|row| row.threshold)
    });
    ensure!(
        opts.threshold.is_none() || min_thres.is_some(),
        "supply the fitted threshold with --min-thres when CVerrors.txt is absent"
    );
    ensure!(
        opts.threshold
            .into_iter()
            .chain(min_thres)
            .all(|x| x.is_finite() && x >= 0.),
        "thresholds must be finite and nonnegative"
    );
    let cv_error = opts.threshold.or(min_thres).and_then(|value| {
        let distance = |x: f64| (x - value).abs();
        cv.iter()
            .min_by(|a, b| distance(a.threshold).total_cmp(&distance(b.threshold)))
            .map(|row| round(row.error * 100., 10.))
    });

    fs::create_dir_all(output).with_context(|| format!("creating {}", output.display()))?;
    let stage = tempfile::tempdir_in(output)?;
    let dir = stage.path();
    let selected = edges::summarize(input, dir, opts, min_thres.unwrap_or(0.))?;
    let (samples, accuracy, label_accuracy) = confusion(input, dir)?;
    publish(dir, output)?;
    Ok(Summary {
        selected,
        samples,
        accuracy,
        label_accuracy,
        min_thres,
        cv_error,
    })
}

fn levels(values: impl Iterator<Item = String>) -> Vec<String> {
    let mut names: Vec<_> = values.collect();
    if names.iter().all(|s| s.parse::<f64>().is_ok()) {
        names.sort_by(|a, b| a.parse::<f64>().unwrap().total_cmp(&b.parse().unwrap()));
    } else {
        let collator = Collator::try_new(Default::default(), Default::default())
            .expect("built-in root collation data");
        names.sort_by(|a, b| collator.compare(a, b));
    }
    names.dedup();
    names
}

fn confusion(input: &Path, dir: &Path) -> Result<(usize, f64, f64)> {
    let mut table = crate::table::Table::open(&input.join("SampleClass_Probabilities.txt"))?;
    let find = |patterns: [&str; 2]| {
        table
            .header
            .iter()
            .position(|s| patterns.iter().any(|p| s.to_ascii_lowercase().contains(p)))
    };
    let true_col = find(["trueclass", "true_class"]).context("missing TrueClass column")?;
    let predicted_col =
        find(["predictedclass", "pred_class"]).context("missing PredictedClass column")?;
    let mut counts = HashMap::<(String, String), usize>::new();
    let mut row = StringRecord::new();
    while table.read(&mut row)? {
        let key = (row[true_col].to_owned(), row[predicted_col].to_owned());
        *counts.entry(key).or_default() += 1;
    }

    let truth = levels(counts.keys().map(|(a, _)| a.clone()));
    let predictions = levels(counts.keys().map(|(_, b)| b.clone()));
    let n: usize = counts.values().sum();
    let (mut diagonal, mut matches) = (0, 0);
    write_file(&dir.join("ConfusionMatrix.txt"), |out| {
        write!(out, "True")?;
        for name in &predictions {
            write!(out, "\t{name}")?;
        }
        writeln!(out)?;
        for (i, a) in truth.iter().enumerate() {
            write!(out, "{a}")?;
            for (j, b) in predictions.iter().enumerate() {
                let count = counts.get(&(a.clone(), b.clone())).copied().unwrap_or(0);
                write!(out, "\t{count}")?;
                // the app sums the diagonal even if a class is missing from the predictions
                if i == j {
                    diagonal += count;
                }
                if a == b {
                    matches += count;
                }
            }
            writeln!(out)?;
        }
        Ok(())
    })?;
    let percent = |correct| round(100. * correct as f64 / n as f64, 10.);
    Ok((n, percent(diagonal), percent(matches)))
}

// r compares the distances to both decimal neighbors before breaking ties
fn round(value: f64, scale: f64) -> f64 {
    let x = value.abs();
    let scaled = x * scale;
    let down = scaled.floor() / scale;
    let up = scaled.ceil() / scale;
    let result = if up - x < x - down || (up - x == x - down && scaled.floor() % 2. == 1.) {
        up
    } else {
        down
    };
    result.copysign(value)
}
