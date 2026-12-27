use std::path::PathBuf;

use anyhow::{Result, ensure};
use clap::Args;
use iomicspass::network::{self, Criterion, Layer, NetworkOptions, Reports, ResultKind};

#[derive(Args)]
pub(crate) struct Network {
    #[arg(default_value = "Output")]
    output: PathBuf,
    #[arg(long)]
    x: PathBuf,
    #[arg(long)]
    y: Option<PathBuf>,
    #[arg(long, requires = "y")]
    z: Option<PathBuf>,
    /// labels for the data types in X,Y,Z order
    #[arg(long, value_delimiter = ',')]
    names: Vec<String>,
    /// fit the final network at this penalty, omit to calibrate
    #[arg(long, conflicts_with_all=["lambdas","num_lambda"])]
    lambda: Option<f64>,
    /// descending list of penalties to calibrate
    #[arg(long, value_delimiter = ',', conflicts_with = "num_lambda")]
    lambdas: Vec<f64>,
    #[arg(long, default_value_t = 30)]
    num_lambda: usize,
    #[arg(long, default_value_t = 5)]
    folds: usize,
    #[arg(long, value_enum, ignore_case = true, default_value = "eBIC")]
    criterion: Criterion,
    #[arg(long)]
    correlation: bool,
    #[arg(long)]
    no_log: bool,
    #[arg(long)]
    no_standardize: bool,
    #[arg(long)]
    no_outliers: bool,
    /// skip both principal component analysis and outlier detection
    #[arg(long)]
    skip_pca: bool,
    /// write the result tables only
    #[arg(long)]
    no_plots: bool,
    #[arg(long)]
    no_pca_plot: bool,
    #[arg(long)]
    no_model_plot: bool,
    #[arg(long)]
    no_covariance_plot: bool,
    /// append a tag to report filenames
    #[arg(long)]
    tag: Option<String>,
    /// five-column signed network for the hybrid method
    #[arg(long, requires = "lambda")]
    prior_network: Option<PathBuf>,
    #[arg(long, default_value_t = 0.5)]
    cutoff: f64,
    /// also copy the combined data and network files to this directory
    #[arg(long, requires = "lambda")]
    input_dir: Option<PathBuf>,
}

impl Network {
    pub(crate) fn run(self) -> Result<()> {
        let mut names = self.names;
        let paths: Vec<_> = [Some(self.x), self.y, self.z]
            .into_iter()
            .flatten()
            .collect();
        if names.is_empty() {
            names = ["X", "Y", "Z"][..paths.len()]
                .iter()
                .map(|s| s.to_string())
                .collect();
        }
        ensure!(
            names.len() == paths.len() && names.iter().all(|name| !name.is_empty()),
            "expected one data type name per input"
        );
        let layers: Vec<_> = paths
            .into_iter()
            .zip(names)
            .map(|(path, name)| Layer { path, name })
            .collect();
        let opts = NetworkOptions {
            log_transform: !self.no_log,
            standardize: !self.no_standardize,
            detect_outliers: !self.no_outliers && !self.skip_pca,
            correlation: self.correlation,
            lambda: self.lambda,
            lambdas: self.lambdas,
            num_lambda: self.num_lambda,
            folds: self.folds,
            criterion: self.criterion,
            prior: self.prior_network,
            cutoff: self.cutoff,
            reports: Reports {
                tag: self.tag,
                pca: !self.no_plots && !self.skip_pca && !self.no_pca_plot,
                outliers: !self.no_plots,
                calibration: !self.no_plots && !self.no_model_plot,
                covariance: !self.no_plots && !self.no_covariance_plot,
            },
        };
        let summary = network::infer(&layers, &self.output, &opts)?;
        if summary.hit_limit {
            eprintln!("warning, glasso reached its iteration limit");
        }
        if !summary.outliers.is_empty() {
            println!("removed outliers {}", summary.outliers.join(", "));
        }
        println!("{} samples, {} features", summary.samples, summary.features);
        match summary.result {
            ResultKind::Calibration {
                criterion, lambda, ..
            } => {
                println!("{} selected lambda {lambda}", criterion.label());
            }
            ResultKind::Network {
                edges,
                fused_edges,
                overlap,
            } => {
                println!("{edges} glasso edges");
                let mut files = vec!["Combined_data.txt", "Estimated_Network_glasso.txt"];
                if let Some(fused) = fused_edges {
                    println!("{fused} hybrid edges");
                    files.push("Fusednetwork_hybridmethod.txt");
                }
                if let Some(n) = overlap {
                    println!("{n} overlapping edges");
                }
                if let Some(input) = self.input_dir {
                    std::fs::create_dir_all(&input)?;
                    if input.canonicalize()? != self.output.canonicalize()? {
                        for name in files {
                            let dest = input.join(name);
                            let mut temp = tempfile::NamedTempFile::new_in(&input)?;
                            let mut source = std::fs::File::open(self.output.join(name))?;
                            std::io::copy(&mut source, &mut temp)?;
                            temp.persist(dest)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
