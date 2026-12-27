use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use csv::StringRecord;
use flate2::read::GzDecoder;
use icu_collator::Collator;

use super::{Analysis, Background, DIRECTIONS, Layer, Options, PathwayResult, hypergeo};
use crate::Config;
use crate::table::Table;

#[derive(Default)]
struct Symbols(HashMap<String, usize>);

impl Symbols {
    fn id(&mut self, name: &str) -> usize {
        if let Some(&i) = self.0.get(name) {
            return i;
        }
        let i = self.0.len();
        self.0.insert(name.to_owned(), i);
        i
    }

    fn names(&self) -> Vec<&str> {
        let mut names = vec![""; self.0.len()];
        for (name, &i) in &self.0 {
            names[i] = name;
        }
        names
    }
}

struct Pathway {
    id: String,
    annotation: String,
    genes: Vec<usize>,
}

fn pathways(path: &Path, symbols: &mut Symbols, class: Option<&str>) -> Result<Vec<Pathway>> {
    let mut table = Table::input(path, 3)?;
    ensure!(
        table.header.len() >= 3,
        "pathways need gene, pathway id and annotation columns"
    );
    let mut rows = Vec::<Pathway>::new();
    let mut ids = HashMap::<String, usize>::new();
    let mut r = StringRecord::new();
    while table.read(&mut r)? {
        // the pathway background includes genes outside the selected class
        let gene = symbols.id(&r[0]);
        let id = &r[1];
        if id == "NA" || class.is_some_and(|c| c != "ALL" && id.split(':').next() != Some(c)) {
            continue;
        }
        let i = if let Some(&i) = ids.get(id) {
            i
        } else {
            let i = rows.len();
            ids.insert(id.to_owned(), i);
            rows.push(Pathway {
                id: id.to_owned(),
                annotation: r[2].to_string(),
                genes: Vec::new(),
            });
            i
        };
        rows[i].genes.push(gene);
    }
    for row in &mut rows {
        row.genes.sort_unstable();
        row.genes.dedup();
    }
    Ok(rows)
}

fn gene_background(symbols: &mut Symbols, cfg: &Config, opts: &Options) -> Result<HashSet<usize>> {
    let mut bg = HashSet::new();
    if let Some(file) = &opts.custom_background {
        let text =
            std::fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?;
        let mut lines = text.lines().map(str::trim).filter(|s| !s.is_empty());
        if lines.clone().any(|s| s.contains('\t')) {
            lines.next();
            for line in lines {
                bg.insert(symbols.id(line.split('\t').next().unwrap()));
            }
        } else {
            for gene in lines {
                bg.insert(symbols.id(gene));
            }
        }
        if !bg.is_empty() {
            return Ok(bg);
        }
    }
    match opts.background {
        Background::Pathway => bg.extend(0..symbols.0.len()),
        Background::HgncAll | Background::HgncProteinProduct => {
            // the protein product list comes first, followed by a blank line and all remaining symbols
            let mut text = String::new();
            GzDecoder::new(&include_bytes!("hgnc.txt.gz")[..]).read_to_string(&mut text)?;
            for name in text.lines() {
                if name.is_empty() {
                    if opts.background == Background::HgncProteinProduct {
                        break;
                    }
                    continue;
                }
                bg.insert(symbols.id(name));
            }
        }
        Background::Data => {
            let x = (opts.layer != Layer::Y && !cfg.x.as_os_str().is_empty()).then_some(&cfg.x);
            let y = cfg.y.as_ref().filter(|_| opts.layer != Layer::X);
            for path in [x, y].into_iter().flatten() {
                let mut table = Table::input(path, 1)?;
                let mut r = StringRecord::new();
                while table.read(&mut r)? {
                    bg.insert(symbols.id(&r[0]));
                }
            }
            ensure!(
                !bg.is_empty(),
                "no background features, supply data for the selected layer or choose a different background"
            );
        }
    }
    Ok(bg)
}

fn selected(input: &Path, group: &str, mut add: impl FnMut(usize, &str, &str)) -> Result<()> {
    let path = if input.is_dir() {
        input.join("EdgesSelected_minThres.txt")
    } else {
        input.to_owned()
    };
    let mut table = Table::open(&path)?;
    let column = |name: &str| table.header.iter().position(|s| s == name);
    let a = column("NodeA").context("missing NodeA column")?;
    let b = column("NodeB").context("missing NodeB column")?;
    let dir = column(&format!("{group}_dir"));
    ensure!(
        dir.is_some() || column(&format!("{group}_absdiknew")).is_some(),
        "unknown group {group}"
    );
    let mut row = StringRecord::new();
    while table.read(&mut row)? {
        for (i, direction) in DIRECTIONS.iter().enumerate() {
            if dir.is_none_or(|j| &row[j] == *direction) {
                add(i, &row[a], &row[b]);
            }
        }
    }
    Ok(())
}

pub(crate) fn node(name: &str) -> (&str, Option<Layer>) {
    if let Some(gene) = name.strip_suffix("...datX") {
        (gene, Some(Layer::X))
    } else if let Some(gene) = name.strip_suffix("...datY") {
        (gene, Some(Layer::Y))
    } else {
        (name, None)
    }
}

struct Counts {
    size: usize,
    hits: [usize; 2],
    genes: [Vec<usize>; 2],
}

struct Tests {
    total: usize,
    draws: [usize; 2],
    rows: Vec<Counts>,
}

fn gene_tests(
    paths: &[Pathway],
    symbols: &mut Symbols,
    input: &Path,
    cfg: &Config,
    opts: &Options,
) -> Result<Tests> {
    let bg = gene_background(symbols, cfg, opts)?;
    let mut signal = [HashSet::new(), HashSet::new()];
    selected(input, &opts.group, |i, a, b| {
        for name in [a, b] {
            let (gene, layer) = node(name);
            if layer.is_some_and(|l| l == opts.layer || opts.layer == Layer::Both) {
                signal[i].insert(symbols.id(gene));
            }
        }
    })?;
    // only the pathway size is intersected with the background, r keeps the full signal
    let rows = paths
        .iter()
        .map(|path| {
            let size = path.genes.iter().filter(|g| bg.contains(g)).count();
            let genes = signal.each_ref().map(|s| {
                path.genes
                    .iter()
                    .copied()
                    .filter(|g| s.contains(g))
                    .collect::<Vec<_>>()
            });
            Counts {
                size,
                hits: genes.each_ref().map(Vec::len),
                genes,
            }
        })
        .collect();
    Ok(Tests {
        total: bg.len(),
        draws: signal.each_ref().map(HashSet::len),
        rows,
    })
}

fn pair(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

fn network_tests(
    paths: &[Pathway],
    symbols: &mut Symbols,
    input: &Path,
    cfg: &Config,
    opts: &Options,
) -> Result<Tests> {
    let mut pairs = HashMap::new();
    for path in [&cfg.within, &cfg.between].into_iter().flatten() {
        let mut table = Table::input(path, 2)?;
        ensure!(
            table.header.len() >= 2,
            "network needs two endpoint columns"
        );
        let mut r = StringRecord::new();
        while table.read(&mut r)? {
            let key = pair(symbols.id(&r[0]), symbols.id(&r[1]));
            pairs.insert(key, [false; 2]);
        }
    }
    let total = pairs.len();
    ensure!(
        total > 0,
        "no background edges, supply a within or between network"
    );
    let mut draws = [0; 2];
    selected(input, &opts.group, |i, a, b| {
        let key = pair(symbols.id(node(a).0), symbols.id(node(b).0));
        if let Some(active) = pairs.get_mut(&key)
            && !active[i]
        {
            active[i] = true;
            draws[i] += 1;
        }
    })?;

    // check each pair once, even when both endpoints are in both networks
    let mut outgoing = vec![Vec::new(); symbols.0.len()];
    for ((a, b), active) in pairs {
        outgoing[a].push((b, active));
    }
    let mut member = vec![false; outgoing.len()];
    let mut rows = Vec::with_capacity(paths.len());
    for path in paths {
        for &g in &path.genes {
            member[g] = true;
        }
        let mut row = Counts {
            size: 0,
            hits: [0; 2],
            genes: Default::default(),
        };
        for &a in &path.genes {
            for &(b, active) in &outgoing[a] {
                if member[b] {
                    row.size += 1;
                    for (i, hit) in active.into_iter().enumerate() {
                        if hit {
                            row.hits[i] += 1;
                            row.genes[i].extend([a, b]);
                        }
                    }
                }
            }
        }
        for &g in &path.genes {
            member[g] = false;
        }
        for genes in &mut row.genes {
            genes.sort_unstable();
            genes.dedup();
        }
        rows.push(row);
    }
    Ok(Tests { total, draws, rows })
}

pub(super) fn compute(
    analysis: Analysis,
    input: &Path,
    cfg: &Config,
    opts: &Options,
) -> Result<[Vec<PathwayResult>; 2]> {
    let collator = Collator::try_new(Default::default(), Default::default())
        .expect("built-in root collation data");
    let file = cfg.pathway.as_deref().context("supply a pathway table")?;
    let mut symbols = Symbols::default();
    let class = opts.class.as_deref().filter(|_| analysis == Analysis::Gene);
    let mut paths = pathways(file, &mut symbols, class)?;
    paths.sort_by(|a, b| collator.compare(&a.id, &b.id));
    let (tests, min_size) = match analysis {
        Analysis::Gene => (
            gene_tests(&paths, &mut symbols, input, cfg, opts)?,
            opts.min_genes,
        ),
        Analysis::Network => (network_tests(&paths, &mut symbols, input, cfg, opts)?, 3),
        Analysis::Discovery => unreachable!(),
    };
    let names = symbols.names();
    let mut rows = [Vec::new(), Vec::new()];
    for (path, test) in paths.into_iter().zip(tests.rows) {
        if test.size < min_size {
            continue;
        }
        for (i, hits) in test.genes.into_iter().enumerate() {
            if tests.draws[i] == 0 {
                continue;
            }
            let mut genes: Vec<_> = hits.iter().map(|&g| names[g]).collect();
            genes.sort_by(|a, b| collator.compare(a, b));
            rows[i].push(PathwayResult {
                id: path.id.clone(),
                annotation: path.annotation.clone(),
                direction: DIRECTIONS[i],
                p_value: hypergeo::upper(tests.total, test.size, tests.draws[i], test.hits[i]),
                adjusted: 0.,
                hits: test.hits[i],
                size: test.size,
                genes: genes.join(";"),
                discovery: None,
            });
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_backgrounds_match_the_two_hgnc_lists() {
        let mut symbols = Symbols::default();
        for (background, size) in [
            (Background::HgncAll, 45_140),
            (Background::HgncProteinProduct, 19_276),
        ] {
            let opts = Options {
                background,
                ..Default::default()
            };
            let bg = gene_background(&mut symbols, &Config::default(), &opts).unwrap();
            assert_eq!(bg.len(), size);
            assert!(bg.contains(&symbols.id("TP53")));
        }
    }
}
