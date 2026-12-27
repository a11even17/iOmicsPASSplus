use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::Path;

use anyhow::{Result, ensure};
use csv::StringRecord;

use super::Prepared;
use super::results::Selection;
use crate::Config;
use crate::output::{Num, write_file};
use crate::table::Table;

// start at the mode and sum ratios in both directions to avoid factorial overflow
fn hypergeo(population: usize, marked: usize, draws: usize, hits: usize) -> f64 {
    let low = (marked + draws).saturating_sub(population);
    let high = marked.min(draws);
    if hits <= low {
        return 1.;
    }
    if hits > high {
        return 0.;
    }
    let mode =
        (((marked + 1) as f64 * (draws + 1) as f64) / (population + 2) as f64).floor() as usize;
    let mut total = 1.;
    let mut tail = if mode >= hits { 1. } else { 0. };
    let mut term = 1.;
    for i in (low + 1..=mode).rev() {
        term *= i as f64 * (population + i - marked - draws) as f64
            / ((draws + 1 - i) as f64 * (marked + 1 - i) as f64);
        total += term;
        if i > hits {
            tail += term;
        }
        if term < f64::EPSILON {
            break;
        }
    }
    term = 1.;
    let mut extend = true;
    for i in mode..high {
        term *= (draws - i) as f64 * (marked - i) as f64
            / ((i + 1) as f64 * (population + i + 1 - marked - draws) as f64);
        total += term;
        if i + 1 >= hits && extend {
            tail += term;
            // boost stops the upper tail on the first normalized mass below epsilon, even if that's the first hit
            extend = hits <= mode || term > total * f64::EPSILON;
        }
        if term < f64::EPSILON {
            break;
        }
    }
    // the c++ writer subtracts the lower cdf from one, even for tiny tails
    let cdf = 1. - tail / total;
    1. - cdf
}

#[derive(Default)]
struct Pathway {
    name: String,
    annotation: String,
    size: usize,
    genes: Vec<usize>,
    edges: Vec<usize>,
}

fn intern(ids: &mut HashMap<String, usize>, name: &str) -> usize {
    if let Some(&i) = ids.get(name) {
        return i;
    }
    let i = ids.len();
    ids.insert(name.to_owned(), i);
    i
}

impl Prepared {
    pub fn enrich(
        &self,
        cfg: &Config,
        path: &Path,
        selected: &Selection,
        dir: &Path,
    ) -> Result<()> {
        let mut ids = HashMap::new();
        let mut pairs = Vec::with_capacity(self.graph.edges.len());
        for edge in &self.graph.edges {
            let a = intern(&mut ids, &self.rows[edge.a].name);
            let b = intern(&mut ids, &self.rows[edge.b].name);
            pairs.push((a, b));
        }
        let mut names = vec![String::new(); ids.len()];
        for (name, &i) in &ids {
            names[i] = name.clone();
        }
        let mut outgoing = vec![Vec::new(); ids.len()];
        for (i, &(a, b)) in pairs.iter().enumerate() {
            outgoing[a].push((i, b));
        }
        let mut table = Table::open(path)?;
        ensure!(
            table.header.len() >= 3,
            "expected gene, pathway and annotation in {}",
            path.display()
        );
        let mut row = StringRecord::new();
        let mut path_ids = HashMap::new();
        let mut paths = Vec::new();
        while table.read(&mut row)? {
            let i = intern(&mut path_ids, &row[1]);
            if i == paths.len() {
                paths.push(Pathway {
                    name: row[1].to_owned(),
                    annotation: row[2].to_owned(),
                    ..Pathway::default()
                });
            }
            paths[i].genes.push(intern(&mut ids, &row[0]));
        }
        // only inspect edges incident on the pathway's background genes
        paths.retain_mut(|p| {
            p.genes.sort_unstable();
            p.genes.dedup();
            p.size = p.genes.len();
            p.genes.retain(|&g| g < names.len());
            if p.genes.len() as f64 / (p.size as f64) < cfg.bg_prop {
                return false;
            }
            for &a in &p.genes {
                for &(i, b) in &outgoing[a] {
                    if p.genes.binary_search(&b).is_ok() {
                        p.edges.push(i);
                    }
                }
            }
            p.genes.sort_unstable_by_key(|&i| &names[i]);
            p.edges.len() >= cfg.min_bg_size
        });
        paths.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        for (label, signatures) in self.samples.labels.iter().zip(&selected.signatures) {
            for (direction, signature) in ["up", "down"].into_iter().zip(signatures) {
                let active: HashSet<_> = signature.iter().copied().collect();
                let mut genes = vec![false; names.len()];
                for &i in signature {
                    genes[pairs[i].0] = true;
                    genes[pairs[i].1] = true;
                }
                let path = dir.join(format!("{label}_Enrichment_{direction}.txt"));
                write_file(&path, |out| {
                    writeln!(
                        out,
                        "Pathway\tPathAnnotation\tHypergeoPval\tNumGene_inPathway\tNumGenes_inbg\tPropPathway\tNumEdgesformed_inbg\tEnriched_Edgesize\tGeneset_Enriched"
                    )?;
                    for p in &paths {
                        let hits = p.edges.iter().filter(|&e| active.contains(e)).count();
                        if hits < cfg.min_sig_size {
                            continue;
                        }
                        let prob = hypergeo(pairs.len(), p.edges.len(), active.len(), hits);
                        let prop = p.genes.len() as f64 / p.size as f64;
                        let common: Vec<_> = p
                            .genes
                            .iter()
                            .filter(|&&g| genes[g])
                            .map(|&g| names[g].as_str())
                            .collect();
                        writeln!(
                            out,
                            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                            p.name,
                            p.annotation,
                            Num(prob),
                            p.size,
                            p.genes.len(),
                            Num(prop),
                            p.edges.len(),
                            hits,
                            common.join(";")
                        )?;
                    }
                    Ok(())
                })?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inclusive_hypergeometric_tail() {
        assert_eq!(hypergeo(10, 4, 3, 0), 1.);
        assert_eq!(hypergeo(10, 9, 8, 7), 1.);
        assert!((hypergeo(10, 4, 3, 2) - 40. / 120.).abs() < 1e-14);
        assert!((hypergeo(10, 4, 3, 3) - 4. / 120.).abs() < 1e-14);
        assert_eq!(hypergeo(1000000, 10, 10, 10), 0.);
    }

    #[test]
    fn tiny_enrichment_tails_match_the_boost_cdf() {
        for (n, marked, draws, hits, expected) in [
            (3322, 382, 1141, 194, "1.51545e-12"),
            (5060, 441, 1691, 228, "0"),
            (3476, 353, 2236, 293, "2.22045e-16"),
            (5060, 306, 3750, 272, "3.73942e-11"),
        ] {
            assert_eq!(Num(hypergeo(n, marked, draws, hits)).to_string(), expected);
        }
    }
}
