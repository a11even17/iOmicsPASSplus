mod adjust;
mod counts;
mod hypergeo;
mod spline;

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Result, ensure};
use csv::StringRecord;

use crate::Config;
use crate::output::{RNum, write_file};
use crate::table::{Table, number};

pub use adjust::Correction;
pub(crate) use counts::node;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Analysis {
    Gene,
    Network,
    /// apply corrections to the saved discovery tables
    Discovery,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Direction {
    Up,
    Down,
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Layer {
    #[value(name = "X")]
    X,
    #[value(name = "Y")]
    Y,
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Background {
    Data,
    Pathway,
    #[value(name = "hgnc_all")]
    HgncAll,
    #[value(name = "hgnc_protein_product")]
    HgncProteinProduct,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub group: String,
    pub direction: Direction,
    pub correction: Correction,
    pub p_value: f64,
    pub fdr: f64,
    pub layer: Layer,
    pub background: Background,
    pub custom_background: Option<PathBuf>,
    pub class: Option<String>,
    pub min_genes: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            group: String::new(),
            direction: Direction::Both,
            correction: Correction::Bh,
            p_value: 0.05,
            fdr: 0.25,
            layer: Layer::X,
            background: Background::Data,
            custom_background: None,
            class: None,
            min_genes: 5,
        }
    }
}

#[derive(Debug)]
pub struct PathwayResult {
    pub id: String,
    pub annotation: String,
    pub direction: &'static str,
    pub p_value: f64,
    pub adjusted: f64,
    pub hits: usize,
    pub size: usize,
    pub genes: String,
    // discovery reports three additional background columns
    pub discovery: Option<[f64; 3]>,
}

#[derive(Debug)]
pub struct Results {
    pub analysis: Analysis,
    pub rows: Vec<PathwayResult>,
    pub fallback: bool,
    pub used_bh: bool,
}

const DIRECTIONS: [&str; 2] = ["up", "down"];
const DISCOVERY: &str = "Pathway\tPathAnnotation\tHypergeoPval\tNumGene_inPathway\tNumGenes_inbg\tPropPathway\tNumEdgesformed_inbg\tEnriched_Edgesize\tGeneset_Enriched";

pub fn enrich(analysis: Analysis, input: &Path, cfg: &Config, opts: &Options) -> Result<Results> {
    ensure!(!opts.group.is_empty(), "expected a group name");
    ensure!(
        (0.0..=1.).contains(&opts.p_value) && (0.0..=1.).contains(&opts.fdr),
        "both cutoffs must be between 0 and 1"
    );
    let mut tests = match analysis {
        Analysis::Discovery => saved(input, opts)?,
        _ => counts::compute(analysis, input, cfg, opts)?,
    };
    let mut rows = Vec::new();
    let mut used_bh = false;
    for (i, group) in tests.iter_mut().enumerate() {
        if matches!(
            (opts.direction, i),
            (Direction::Up, 1) | (Direction::Down, 0)
        ) {
            continue;
        }
        group.retain(|r| !r.p_value.is_nan());
        let p: Vec<_> = group.iter().map(|r| r.p_value).collect();
        let (adjusted, fallback) = adjust::adjust(&p, opts.correction);
        used_bh |= fallback;
        for (row, value) in group.iter_mut().zip(adjusted) {
            row.adjusted = value;
        }
        // network ties keep the raw p-value order within each direction
        if analysis == Analysis::Network {
            group.sort_by(|a, b| a.p_value.total_cmp(&b.p_value));
        }
        rows.append(group);
    }

    rows.sort_by(|a, b| a.adjusted.total_cmp(&b.adjusted));
    let passes = |r: &PathwayResult| {
        r.p_value <= opts.p_value && (opts.correction == Correction::None || r.adjusted <= opts.fdr)
    };
    let fallback = !rows.is_empty() && !rows.iter().any(passes);
    if fallback {
        rows.truncate(15);
    } else {
        rows.retain(passes);
    }
    Ok(Results {
        analysis,
        rows,
        fallback,
        used_bh,
    })
}

fn saved(dir: &Path, opts: &Options) -> Result<[Vec<PathwayResult>; 2]> {
    ensure!(
        dir.is_dir(),
        "discovery enrichment needs a results directory"
    );
    ensure!(!opts.group.contains(['/', '\\']), "invalid group name");
    let mut tests = [Vec::new(), Vec::new()];
    let mut found = false;
    for (direction, rows) in DIRECTIONS.into_iter().zip(&mut tests) {
        let path = dir.join(format!("{}_Enrichment_{direction}.txt", opts.group));
        if !path.try_exists()? {
            continue;
        }
        found = true;
        let mut table = Table::open(&path)?;
        ensure!(
            table.header.iter().eq(DISCOVERY.split('\t')),
            "{} has an unexpected header",
            path.display()
        );
        let mut r = StringRecord::new();
        while table.read(&mut r)? {
            rows.push(PathwayResult {
                id: r[0].to_string(),
                annotation: r[1].to_string(),
                direction,
                p_value: number(&r[2])?,
                adjusted: 0.,
                size: r[3].parse()?,
                discovery: Some([number(&r[4])?, number(&r[5])?, number(&r[6])?]),
                hits: r[7].parse()?,
                genes: r[8].to_string(),
            });
        }
    }
    ensure!(found, "no enrichment tables found for group {}", opts.group);
    Ok(tests)
}

impl Results {
    pub fn write(&self, path: &Path) -> Result<()> {
        write_file(path, |out| {
            if self.rows.is_empty() {
                writeln!(out)?;
                return Ok(());
            }
            if self.analysis == Analysis::Discovery {
                writeln!(out, "{DISCOVERY}\tDirection\tAdjPval")?;
            } else {
                let kind = if self.analysis == Analysis::Gene {
                    "Gene"
                } else {
                    "Edge"
                };
                writeln!(
                    out,
                    "Pathway\tPathAnnotation\tDirection\tHypergeoPval\tAdjPval\tEnriched_{kind}size\tNumGene_inPathway\tGeneset_Enriched"
                )?;
            }
            for row in &self.rows {
                let p = RNum(row.p_value);
                let adj = RNum(row.adjusted);
                write!(out, "{}\t{}\t", row.id, row.annotation)?;
                if let Some([genes, proportion, edges]) = row.discovery {
                    writeln!(
                        out,
                        "{p}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{adj}",
                        row.size,
                        RNum(genes),
                        RNum(proportion),
                        RNum(edges),
                        row.hits,
                        row.genes,
                        row.direction
                    )?;
                } else {
                    writeln!(
                        out,
                        "{}\t{p}\t{adj}\t{}\t{}\t{}",
                        row.direction, row.hits, row.size, row.genes
                    )?;
                }
            }
            Ok(())
        })
    }
}
