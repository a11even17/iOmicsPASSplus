mod cli {
    pub(super) mod enrichment;
    pub(super) mod network;
}
use std::path::PathBuf;

use anyhow::{Result, ensure};
use clap::{Args, Parser, Subcommand};
use iomicspass::{
    Config,
    discovery::{self, RunOptions},
};

#[derive(Parser)]
#[command(version, about = "iOmicsPASS+ network signature analysis")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// create the original analysis directories
    Init {
        #[arg(default_value = ".")]
        directory: PathBuf,
    },
    /// unpack the bundled tulip inputs and the three example parameter files
    ExportTulip { directory: PathBuf },
    /// plot cross-validation results from CVerrors.txt
    PlotCv {
        input: PathBuf,
        output: Option<PathBuf>,
        /// fitted threshold to mark on a PNG or JPEG
        #[arg(long)]
        min_thres: Option<f64>,
        /// also mark a selected threshold on a PNG or JPEG
        #[arg(long)]
        threshold: Option<f64>,
        /// use the shorter labels from the in-memory plot
        #[arg(long)]
        compact: bool,
    },
    /// filter saved edges and summarize class predictions, hubs and top edges
    Summarize {
        input: PathBuf,
        output: PathBuf,
        /// filter the fitted edges at this threshold without refitting
        #[arg(long)]
        threshold: Option<f64>,
        /// fitted threshold, defaults to the first minimum in CVerrors.txt
        #[arg(long, conflicts_with = "params")]
        min_thres: Option<f64>,
        /// read an explicit MIN_THRES from the original input_param
        #[arg(long)]
        params: Option<PathBuf>,
        /// rank by this group instead of the average magnitude
        #[arg(long)]
        group: Option<String>,
    },
    /// test pathways against genes or network edges, or adjust saved enrichment results
    Enrich(Box<cli::enrichment::Enrichment>),
    /// calibrate or infer a graphical lasso network
    Network(Box<cli::network::Network>),
    /// discover signatures from an input_param file
    Run {
        params: PathBuf,
        #[arg(default_value = "iOmicsPASS/Output")]
        output: PathBuf,
        /// follow the old standalone input rules and write imputedData tables
        #[arg(long)]
        legacy: bool,
        /// reproduce the stratified cross-validation shuffle
        #[arg(long)]
        seed: Option<u32>,
        /// also write the standalone program's imputedData tables
        #[arg(long)]
        dump_imputed: bool,
        /// write CVplot_Penalty.pdf alongside the cross-validation results
        #[arg(long)]
        plot_cv: bool,
    },
    /// write an input_param file with the createInputParam defaults
    Params(Box<Params>),
    /// create class priors from clinical variables
    Prior {
        train: PathBuf,
        output: PathBuf,
        #[arg(long, default_value = "Group")]
        outcome: String,
        #[arg(long, value_delimiter = ',')]
        categorical: Vec<String>,
        #[arg(long)]
        test: Option<PathBuf>,
    },
    /// score external samples using PredictiveEdges_Parameters.txt
    Predict {
        parameters: PathBuf,
        data: PathBuf,
        output: PathBuf,
        #[arg(long)]
        prior: Option<PathBuf>,
        #[arg(long, default_value_t = 0.8)]
        prop: f64,
        #[arg(long)]
        no_standardize: bool,
        /// apply log2 to the raw test measurements before standardization
        #[arg(long)]
        log2: bool,
    },
}

#[derive(Args)]
struct Params {
    output: PathBuf,
    /// use the older Z_TRANSFORM keys and plain integer counts
    #[arg(long)]
    legacy: bool,
    #[arg(long)]
    x: PathBuf,
    #[arg(long)]
    phenotype: PathBuf,
    #[arg(long)]
    within: Option<PathBuf>,
    #[arg(long)]
    y: Option<PathBuf>,
    #[arg(long)]
    between: Option<PathBuf>,
    #[arg(long, requires = "normalize_by")]
    z: Option<PathBuf>,
    #[arg(long)]
    normalize_by: Option<char>,
    /// enable enrichment with a gene, pathway and annotation table
    #[arg(long)]
    pathway: Option<PathBuf>,
    #[arg(long)]
    prior: Option<PathBuf>,
    /// one boolean for all inputs or comma-separated flags for X,Y,Z
    #[arg(long, default_value = "false", value_delimiter = ',')]
    log: Vec<bool>,
    #[arg(long, default_value = "true", value_delimiter = ',')]
    standardize: Vec<bool>,
    #[arg(long, default_value_t = 5)]
    min_obs: usize,
    #[arg(long, default_value_t = 0.8)]
    min_prop: f64,
    #[arg(long)]
    impute: bool,
    #[arg(long, default_value_t = 10)]
    k: usize,
    #[arg(long, default_value_t = 1000)]
    block_size: usize,
    #[arg(long, requires = "min_thres")]
    no_cv: bool,
    #[arg(long, default_value_t = 5)]
    folds: usize,
    #[arg(long)]
    min_thres: Option<f64>,
    #[arg(long, default_value_t = 0.2)]
    bg_prop: f64,
    #[arg(long, default_value_t = 3)]
    min_bg_size: usize,
    #[arg(long, default_value_t = 1)]
    min_sig_size: usize,
}

fn flags(values: &[bool]) -> Result<[bool; 3]> {
    ensure!(
        (1..=3).contains(&values.len()),
        "expected one to three boolean flags"
    );
    let mut flags = [values.len() == 1 && values[0]; 3];
    flags[..values.len()].copy_from_slice(values);
    Ok(flags)
}

impl Params {
    fn write(self) -> Result<()> {
        let cfg = Config {
            legacy: self.legacy,
            analyze_y: self.y.is_some(),
            analyze_z: self.z.is_some(),
            use_prior: self.prior.is_some(),
            enrichment: self.pathway.is_some(),
            x: self.x,
            y: self.y,
            z: self.z,
            phenotype: self.phenotype,
            within: self.within,
            between: self.between,
            prior: self.prior,
            pathway: self.pathway,
            log: flags(&self.log)?,
            standardize: flags(&self.standardize)?,
            normalize_by: self.normalize_by.unwrap_or('Y').to_ascii_uppercase(),
            min_obs: self.min_obs,
            min_prop: self.min_prop,
            impute: self.impute,
            k: self.k,
            block_size: self.block_size,
            cross_validate: !self.no_cv,
            folds: self.folds,
            min_thres: self.min_thres,
            bg_prop: self.bg_prop,
            min_bg_size: self.min_bg_size,
            min_sig_size: self.min_sig_size,
        };
        cfg.write(&self.output)
    }
}

fn main() -> Result<()> {
    // keep the old two positional arguments working alongside the subcommands
    let mut args: Vec<_> = std::env::args_os().collect();
    if let Some(name) = args.get(1).and_then(|s| s.to_str())
        && !name.starts_with('-')
        && !matches!(
            name,
            "run"
                | "init"
                | "export-tulip"
                | "params"
                | "predict"
                | "prior"
                | "network"
                | "summarize"
                | "enrich"
                | "plot-cv"
                | "help"
        )
        && std::path::Path::new(name).is_file()
    {
        args.insert(1, "run".into());
    }
    match Cli::parse_from(args).command {
        Command::Init { directory } => iomicspass::init(&directory),
        Command::ExportTulip { directory } => {
            for path in iomicspass::export_tulip(&directory)? {
                println!("{}", path.display());
            }
            Ok(())
        }
        Command::PlotCv {
            input,
            output,
            compact,
            min_thres,
            threshold,
        } => {
            let input = if input.is_dir() {
                input.join("CVerrors.txt")
            } else {
                input
            };
            let output = output.unwrap_or_else(|| input.with_file_name("CVplot_Penalty.pdf"));
            let ext = output
                .extension()
                .unwrap_or_default()
                .to_string_lossy()
                .to_ascii_lowercase();
            if matches!(ext.as_str(), "png" | "jpg" | "jpeg") {
                ensure!(!compact, "--compact applies to PDF reports");
                iomicspass::report::plot_cv_image(&input, &output, min_thres, threshold)
            } else {
                ensure!(
                    min_thres.is_none() && threshold.is_none(),
                    "threshold markers require a PNG or JPEG path"
                );
                iomicspass::report::plot_cv(&input, &output, compact)
            }
        }
        Command::Summarize {
            input,
            output,
            threshold,
            min_thres,
            params,
            group,
        } => {
            let min_thres = match params {
                Some(path) => Config::read(&path)?.min_thres,
                None => min_thres,
            };
            let opts = iomicspass::summary::Options {
                threshold,
                min_thres,
                group,
            };
            let stats = iomicspass::summary::summarize(&input, &output, &opts)?;
            println!(
                "{} edges, {} samples, {}% accuracy",
                stats.selected, stats.samples, stats.accuracy
            );
            if stats.accuracy != stats.label_accuracy && stats.samples > 0 {
                eprintln!(
                    "warning, the confusion matrix diagonal differs from the {}% of predictions matching by class name",
                    stats.label_accuracy
                );
            }
            if let Some(cv) = stats.cv_error {
                println!("{cv}% CV error at the nearest saved threshold");
            }
            Ok(())
        }
        Command::Enrich(args) => args.run(),
        Command::Network(args) => args.run(),
        Command::Params(params) => params.write(),
        Command::Prior {
            train,
            output,
            outcome,
            categorical,
            test,
        } => {
            let prior =
                iomicspass::prior::create_prior(&train, &outcome, &categorical, test.as_deref())?;
            if !prior.converged {
                eprintln!("warning, the model reached its iteration limit");
            }
            if prior.drops_dimensions() {
                eprintln!(
                    "warning, R writes a single y.pred column for this fit, the file has no named class columns"
                );
            }
            prior.write(&output)?;
            println!(
                "{} samples, {} classes",
                prior.ids.len(),
                prior.groups.len()
            );
            Ok(())
        }
        Command::Predict {
            parameters,
            data,
            output,
            prior,
            prop,
            no_standardize,
            log2,
        } => {
            let opts = iomicspass::predict::PredictOptions {
                prior,
                prop,
                standardize: !no_standardize,
                log2,
            };
            let predictions = iomicspass::predict::predict(&parameters, &data, &opts)?;
            predictions.write(&output)?;
            println!(
                "{} samples, {} of {} features matched",
                predictions.rows.len(),
                predictions.matched,
                predictions.required
            );
            Ok(())
        }
        Command::Run {
            params,
            output,
            seed,
            dump_imputed,
            legacy,
            plot_cv,
        } => {
            let cfg = if legacy {
                Config::read_legacy(&params)?
            } else {
                Config::read(&params)?
            };
            ensure!(
                !plot_cv || cfg.cross_validate,
                "--plot-cv needs cross-validation"
            );
            let summary = discovery::run(&cfg, &output, RunOptions { seed, dump_imputed })?;
            if plot_cv {
                iomicspass::report::plot_cv(
                    &output.join("CVerrors.txt"),
                    &output.join("CVplot_Penalty.pdf"),
                    true,
                )?;
            }
            if let Some(seed) = summary.seed {
                println!("cross-validation seed {seed}");
            }
            println!(
                "{} samples, {} of {} edges selected at threshold {}",
                summary.samples, summary.selected, summary.edges, summary.threshold
            );
            println!(
                "{} misclassified, results in {}",
                summary.errors,
                output.display()
            );
            Ok(())
        }
    }
}
