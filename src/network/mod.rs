mod calibrate;
mod cluster;
mod data;
mod glasso;
mod heatmap;
mod hybrid;
mod linear;
mod metrics;
mod plots;
mod tables;

use anyhow::{Context, Result, ensure};
use std::fs;
use std::path::{Path, PathBuf};

pub use calibrate::Score;
use data::Data;
pub use metrics::{Accuracy, assess_accuracy, log_likelihood};
pub use plots::Reports;
type Dense = nalgebra::DMatrix<f64>;

#[derive(Clone, Debug)]
pub struct Layer {
    pub name: String,
    pub path: PathBuf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Criterion {
    #[value(name = "AIC")]
    Aic,
    #[value(name = "BIC")]
    Bic,
    #[value(name = "eBIC")]
    Ebic,
    #[value(name = "CV")]
    Cv,
}

impl Criterion {
    pub fn label(self) -> &'static str {
        match self {
            Self::Aic => "AIC",
            Self::Bic => "BIC",
            Self::Ebic => "eBIC",
            Self::Cv => "CV",
        }
    }
}

#[derive(Clone, Debug)]
pub struct NetworkOptions {
    pub log_transform: bool,
    pub standardize: bool,
    pub detect_outliers: bool,
    pub correlation: bool,
    pub lambda: Option<f64>,
    pub lambdas: Vec<f64>,
    pub num_lambda: usize,
    pub folds: usize,
    pub criterion: Criterion,
    pub prior: Option<PathBuf>,
    pub cutoff: f64,
    pub reports: Reports,
}

impl Default for NetworkOptions {
    fn default() -> Self {
        Self {
            log_transform: true,
            standardize: true,
            detect_outliers: true,
            correlation: false,
            lambda: None,
            lambdas: Vec::new(),
            num_lambda: 30,
            folds: 5,
            criterion: Criterion::Ebic,
            prior: None,
            cutoff: 0.5,
            reports: Reports::default(),
        }
    }
}

#[derive(Debug)]
pub enum ResultKind {
    Calibration {
        criterion: Criterion,
        lambda: f64,
        scores: Vec<Score>,
    },
    Network {
        edges: usize,
        fused_edges: Option<usize>,
        overlap: Option<usize>,
    },
}

#[derive(Debug)]
pub struct Summary {
    pub samples: usize,
    pub features: usize,
    pub outliers: Vec<String>,
    pub pca_percentages: Option<[f64; 2]>,
    pub hit_limit: bool,
    pub result: ResultKind,
}

fn partial_correlation(precision: &Dense) -> Dense {
    let n = precision.nrows();
    let scales: Vec<_> = (0..n).map(|i| precision[(i, i)].sqrt()).collect();
    Dense::from_fn(n, n, |i, j| {
        if i == j {
            1.
        } else {
            -precision[(i, j)] / (scales[i] * scales[j])
        }
    })
}

pub fn infer(inputs: &[Layer], output: &Path, opts: &NetworkOptions) -> Result<Summary> {
    ensure!(
        opts.lambda.is_none() || opts.lambdas.is_empty(),
        "choose a fixed lambda or a calibration grid"
    );
    ensure!(
        opts.cutoff.is_finite() && opts.cutoff >= 0.,
        "invalid hybrid cutoff"
    );
    let reports = &opts.reports;
    if let Some(tag) = &reports.tag {
        ensure!(!tag.contains(['/', '\\', '\0']), "invalid report tag");
    }
    let mut data = Data::read(inputs, opts)?;
    fs::create_dir_all(output).with_context(|| format!("creating {}", output.display()))?;
    let stage = tempfile::tempdir_in(output)?;
    let dir = stage.path();

    let mut outliers = Vec::new();
    let mut pca_percentages = None;
    if inputs.len() > 1
        && (opts.detect_outliers || reports.pca)
        && let Some(pca) = data.pca(opts.detect_outliers)?
    {
        if reports.outliers && opts.detect_outliers {
            reports.boxplots(dir, inputs, &data, &pca)?;
        }
        if reports.pca {
            reports.pca(dir, inputs, &data, &pca)?;
        }
        pca_percentages = Some(pca.percentages);
        outliers = data.remove_outliers(&pca);
    }
    ensure!(
        !reports.covariance || data.names.len() <= 2000,
        "use --no-covariance-plot above 2000 features"
    );
    let raw = data::covariance(&data.values, opts.correlation)?;
    let heatmap = if reports.covariance {
        let map = heatmap::Heatmap::new(&raw, inputs, &data);
        map.cross(
            &reports.path(dir, "Heatmap_CrossCovarianceMatrix", "png"),
            &raw,
        )?;
        Some(map)
    } else {
        None
    };
    let corrected = if opts.correlation {
        None
    } else {
        linear::correction(&raw, false)?
    };
    let s = corrected.as_ref().unwrap_or(&raw);
    let (result, hit_limit) = if let Some(lambda) = opts.lambda {
        // a fixed fit has no next penalty to warm start, release its covariance before fusion
        let glasso::Fit {
            precision,
            hit_limit,
            ..
        } = glasso::path(s, &[lambda], |_, _| {})?;
        let partial = partial_correlation(&precision);
        tables::matrix(&dir.join("glasso_estimated_icov.txt"), &data, &precision)?;
        tables::matrix(&dir.join("PartialCorrelation_icov.txt"), &data, &partial)?;
        tables::combined(&dir.join("Combined_data.txt"), &data)?;
        let edges = tables::network(
            &dir.join("Estimated_Network_glasso.txt"),
            inputs,
            &data,
            &precision,
            &partial,
            true,
        )?;
        let (fused_edges, overlap) = if let Some(path) = &opts.prior {
            let prior = hybrid::read_prior(path, &data)?;
            let fused = hybrid::fuse(&raw, &partial, &prior);
            let adjacency = fused.map(|v| {
                if v.abs() < opts.cutoff || v == 0. {
                    0.
                } else {
                    1.
                }
            });
            if let Some(map) = &heatmap {
                map.panels(
                    &reports.path(dir, "Plots_Hybridmethod", "png"),
                    &raw,
                    s,
                    &precision,
                    Some((&prior, &fused, &adjacency)),
                )?;
            }
            let fused_edges = tables::network(
                &dir.join("Fusednetwork_hybridmethod.txt"),
                inputs,
                &data,
                &adjacency,
                &raw,
                false,
            )?;
            let overlap = metrics::overlaps(&data.names, &precision, &adjacency);
            (Some(fused_edges), Some(overlap))
        } else {
            if let Some(map) = &heatmap {
                map.panels(
                    &reports.path(dir, "Plots_glasso", "png"),
                    &raw,
                    s,
                    &precision,
                    None,
                )?;
            }
            (None, None)
        };
        (
            ResultKind::Network {
                edges,
                fused_edges,
                overlap,
            },
            hit_limit,
        )
    } else {
        let (scores, limit) = calibrate::calibrate(&data.values, &raw, s, opts)?;
        let (criterion, lambda) = calibrate::choose(&scores, opts.criterion);
        calibrate::write(&dir.join("CalibrationScores_glasso.csv"), &scores)?;
        if reports.calibration {
            reports.calibration(dir, &scores, opts.folds)?;
        }
        (
            ResultKind::Calibration {
                criterion,
                lambda,
                scores,
            },
            limit,
        )
    };
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let dest = output.join(entry.file_name());
        fs::rename(entry.path(), &dest).with_context(|| format!("saving {}", dest.display()))?;
    }
    Ok(Summary {
        samples: data.samples.len(),
        features: data.names.len(),
        outliers,
        pca_percentages,
        hit_limit,
        result,
    })
}
