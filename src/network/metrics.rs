use super::{Dense, data::covariance, glasso, linear};
use anyhow::{Result, ensure};
use std::collections::HashSet;

#[derive(Debug, Clone, Copy)]
pub struct Accuracy {
    pub sensitivity: f64,
    pub specificity: f64,
    pub fallout: f64,
    pub precision: f64,
    pub mcc: f64,
}

/// compare binary adjacency matrices, counting each undirected pair once
pub fn assess_accuracy(truth: &Dense, predicted: &Dense) -> Result<Accuracy> {
    ensure!(
        truth.is_square() && truth.shape() == predicted.shape(),
        "expected two square adjacency matrices of equal size"
    );
    let mut counts = [[0_f64; 2]; 2];
    for j in 1..truth.ncols() {
        for i in 0..j {
            let a = truth[(i, j)];
            let b = predicted[(i, j)];
            ensure!(
                (a == 0. || a == 1.) && (b == 0. || b == 1.),
                "expected binary adjacency entries"
            );
            counts[a as usize][b as usize] += 1.;
        }
    }
    // an undefined rate stays nan as in AssessAccuracy
    let [[tn, fp], [missed, tp]] = counts;
    Ok(Accuracy {
        sensitivity: tp / (tp + missed),
        specificity: tn / (tn + fp),
        fallout: fp / (fp + tn),
        precision: tp / (tp + fp),
        mcc: (tp * tn - fp * missed)
            / ((tp + fp) * (tp + missed) * (tn + fp) * (tn + missed)).sqrt(),
    })
}

/// score a precision matrix against test samples in rows and features in columns
pub fn log_likelihood(precision: &Dense, test: &Dense, correlation: bool) -> Result<f64> {
    ensure!(
        precision.is_square() && precision.ncols() > 0 && precision.ncols() == test.ncols(),
        "expected a square precision matrix with one column per test feature"
    );
    let empirical = covariance(test, correlation)?;
    // only the diagonal of the matrix product contributes to the trace
    let trace: f64 = empirical
        .column_iter()
        .zip(precision.column_iter())
        .map(|(x, y)| glasso::dot(x.as_slice(), y.as_slice()))
        .sum();
    Ok(test.nrows() as f64 * (linear::log_determinant(precision) - trace))
}

pub(super) fn overlaps(names: &[String], a: &Dense, b: &Dense) -> usize {
    // checkOverlaps compares the exported feature names, which can repeat across layers
    let mut pairs = HashSet::new();
    let key = |i: usize, j: usize| {
        let (x, y) = (&names[i], &names[j]);
        if x <= y { (x, y) } else { (y, x) }
    };
    for j in 0..names.len() {
        for i in j + 1..names.len() {
            if b[(i, j)] != 0. {
                pairs.insert(key(i, j));
            }
        }
    }
    let mut common = 0;
    for j in 0..names.len() {
        for i in j + 1..names.len() {
            if a[(i, j)] != 0. && pairs.remove(&key(i, j)) {
                common += 1;
            }
        }
    }
    common
}
