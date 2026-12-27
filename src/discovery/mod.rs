mod cv;
mod data;
mod enrichment;
mod graph;
mod impute;
mod pam;
mod results;

use anyhow::{Context, Result};
use std::fs;
use std::path::Path;

use crate::{Config, table::Table};
use data::{Assay, Feature, Samples};
use graph::Graph;

impl Config {
    fn number(&self, value: &str) -> Result<f64> {
        // the old executable reads its own files with atof, rcpp gets parsed doubles from read.delim
        if self.legacy && !matches!(value.trim(), "" | "NA") {
            return value
                .trim()
                .parse()
                .with_context(|| format!("invalid numeric value {value:?}"));
        }
        crate::table::number(value)
    }

    fn input_table(&self, path: &Path, labels: usize) -> Result<Table> {
        if self.legacy {
            Table::open(path)
        } else {
            Table::input(path, labels)
        }
    }
}

struct Prepared {
    samples: Samples,
    rows: Vec<Feature>,
    graph: Graph,
    normalize: Option<char>,
}

fn prepare(cfg: &Config, dir: &Path, dump_imputed: bool) -> Result<Prepared> {
    cfg.validate()?;
    let mut samples = Samples::read(cfg)?;
    let mut rows = Vec::new();
    let mut assays = vec![Assay::read(&cfg.x, 0, cfg, &samples, &mut rows)?];
    if cfg.analyze_y {
        assays.push(Assay::read(
            cfg.y.as_ref().unwrap(),
            1,
            cfg,
            &samples,
            &mut rows,
        )?);
    }
    if cfg.analyze_z {
        assays.push(Assay::read(
            cfg.z.as_ref().unwrap(),
            2,
            cfg,
            &samples,
            &mut rows,
        )?);
    }
    if cfg.analyze_y {
        // absent y columns count as zero for the direction check and stay out of the fit
        for s in 0..samples.ids.len() {
            if !assays[1].in_table[s] && assays.iter().any(|a| a.in_table[s]) {
                for &i in &assays[1].order {
                    rows[i].values[s] = 0.;
                }
            }
        }
    }
    fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let graph = Graph::read(cfg, &mut assays, &rows, dir)?;
    samples.align(&assays, cfg)?;
    for assay in assays.iter().rev() {
        if cfg.impute {
            impute::run(assay, &mut rows, &samples, cfg, dump_imputed.then_some(dir))?;
        }
        if cfg.standardize[(assay.kind as u8 - b'X') as usize] {
            assay.transform(&mut rows, &samples, dir)?;
        }
    }
    Ok(Prepared {
        normalize: cfg.analyze_z.then_some(cfg.normalize_by),
        samples,
        rows,
        graph,
    })
}

#[derive(Debug, Default, Clone, Copy)]
pub struct RunOptions {
    pub seed: Option<u32>,
    pub dump_imputed: bool,
}

#[derive(Debug)]
pub struct Summary {
    pub samples: usize,
    pub edges: usize,
    pub selected: usize,
    pub errors: usize,
    pub threshold: f64,
    pub seed: Option<u32>,
}

pub fn run(cfg: &Config, output: &Path, options: RunOptions) -> Result<Summary> {
    fs::create_dir_all(output).with_context(|| format!("creating {}", output.display()))?;
    // stage the tables together so bad input can't overwrite a previous analysis
    let stage = tempfile::tempdir_in(output)?;
    let dir = stage.path();
    let data = prepare(cfg, dir, options.dump_imputed || cfg.legacy)?;
    data.write_expression(dir)?;
    let fit = data.fit(&data.samples.groups)?;
    let mut seed = None;
    let mut threshold = cfg.min_thres.filter(|&t| t != crate::stats::NA);
    if cfg.cross_validate {
        let value = match options.seed {
            Some(x) => x,
            None => getrandom::u32()
                .map_err(|err| anyhow::anyhow!("couldn't seed cross-validation: {err}"))?,
        };
        seed = Some(value);
        let best = data.cross_validate(&fit, cfg.folds, value, dir)?;
        threshold.get_or_insert(best);
    }
    let threshold = threshold.context("missing threshold")?;
    let cut = pam::thresholds(threshold, &fit.maxima);
    let selected = data.select(&fit, &cut, dir)?;
    let errors = data.classify(&fit, &cut, &selected, dir)?;
    if cfg.enrichment
        && let Some(path) = &cfg.pathway
    {
        data.enrich(cfg, path, &selected, dir)?;
    }
    crate::output::publish(dir, output)?;
    Ok(Summary {
        samples: data.samples.common.len(),
        edges: data.graph.edges.len(),
        selected: selected.edges.len(),
        errors,
        threshold,
        seed,
    })
}
