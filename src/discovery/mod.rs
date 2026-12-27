mod cv;
mod data;
mod graph;
mod impute;
mod pam;

use anyhow::{Context, Result};
use std::fs;
use std::path::Path;

use crate::Config;
use data::{Assay, Feature, Samples};
use graph::Graph;

pub struct Prepared {
    samples: Samples,
    rows: Vec<Feature>,
    graph: Graph,
    normalize: Option<char>,
}

impl Prepared {
    pub fn fit_all(&self) -> Result<pam::Fit> {
        self.fit(&self.samples.groups)
    }

    pub fn edge_count(&self) -> usize {
        self.graph.edges.len()
    }
    pub fn sample_count(&self) -> usize {
        self.samples.common.len()
    }
    pub fn feature_count(&self) -> usize {
        self.rows.len()
    }
}

pub fn prepare(cfg: &Config, dir: &Path, dump_imputed: bool) -> Result<Prepared> {
    cfg.validate()?;
    let mut samples = Samples::read(&cfg.phenotype)?;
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
    fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let graph = Graph::read(cfg, &mut assays, &rows, dir)?;
    let prior = cfg.prior.as_deref().filter(|_| cfg.use_prior);
    samples.align(&assays, prior)?;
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
