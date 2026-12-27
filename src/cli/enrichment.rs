use std::path::PathBuf;

use anyhow::{Result, ensure};
use clap::Args;
use iomicspass::Config;
use iomicspass::enrichment::{self, Analysis, Background, Correction, Direction, Layer, Options};

#[derive(Args)]
pub(crate) struct Enrichment {
    #[arg(value_enum)]
    analysis: Analysis,
    /// results directory or EdgesSelected_minThres.txt
    input: PathBuf,
    output: PathBuf,
    #[arg(long)]
    group: String,
    /// save the first 25 results as a PNG or JPEG bubble plot
    #[arg(long)]
    plot: Option<PathBuf>,
    /// read the input paths from an existing input_param file
    #[arg(long)]
    params: Option<PathBuf>,
    #[arg(long)]
    pathway: Option<PathBuf>,
    #[arg(long)]
    within: Option<PathBuf>,
    #[arg(long)]
    between: Option<PathBuf>,
    #[arg(long)]
    x: Option<PathBuf>,
    #[arg(long)]
    y: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "both")]
    direction: Direction,
    #[arg(long, value_enum, ignore_case = true, default_value = "BH")]
    correction: Correction,
    #[arg(long, default_value_t = 0.05)]
    p_value: f64,
    #[arg(long, default_value_t = 0.25)]
    fdr: f64,
    /// include genes from these layers in gene enrichment
    #[arg(long, value_enum, ignore_case = true, default_value = "X")]
    layer: Layer,
    #[arg(long, value_enum, default_value = "data")]
    background: Background,
    /// one gene per line or a tab-separated table with a header
    #[arg(long, conflicts_with = "background")]
    custom_background: Option<PathBuf>,
    /// restrict gene enrichment to a pathway id prefix such as KEGG
    #[arg(long)]
    class: Option<String>,
    #[arg(long, default_value_t = 5)]
    min_genes: usize,
}

impl Enrichment {
    pub(crate) fn run(self) -> Result<()> {
        let mut cfg = self
            .params
            .as_deref()
            .map(Config::read)
            .transpose()?
            .unwrap_or_default();
        cfg.pathway = self.pathway.or(cfg.pathway);
        cfg.within = self.within.or(cfg.within);
        cfg.between = self.between.or(cfg.between);
        cfg.x = self.x.unwrap_or(cfg.x);
        cfg.y = self.y.or(cfg.y);
        ensure!(self.min_genes > 0, "--min-genes must be positive");
        let opts = Options {
            group: self.group,
            direction: self.direction,
            correction: self.correction,
            p_value: self.p_value,
            fdr: self.fdr,
            layer: self.layer,
            background: self.background,
            custom_background: self.custom_background,
            class: self.class,
            min_genes: self.min_genes,
        };
        let result = enrichment::enrich(self.analysis, &self.input, &cfg, &opts)?;
        if let Some(path) = &self.plot {
            ensure!(
                path != &self.output,
                "choose different paths for the plot and table"
            );
            iomicspass::report::plot_enrichment(&result, &opts, path)?;
        }
        result.write(&self.output)?;
        if result.used_bh {
            eprintln!(
                "warning, qvalue could not estimate pi0 for at least one direction, using BH there"
            );
        }
        if result.fallback {
            eprintln!("no pathways passed the cutoffs, showing the first 15 available results");
        }
        println!("{} pathway rows for {}", result.rows.len(), opts.group);
        Ok(())
    }
}
