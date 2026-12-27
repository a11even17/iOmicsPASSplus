use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::Path;

use anyhow::{Result, ensure};
use csv::StringRecord;

use super::data::{Assay, Feature};
use crate::Config;
use crate::output::write_file;
use crate::stats::correlation;
use crate::table::{Table, number};

pub struct Edge {
    pub key: String,
    pub a: usize,
    pub b: usize,
    pub sign: i8,
    pub between: bool,
}

impl Edge {
    pub fn kind(&self) -> &'static str {
        if self.between { "BTW" } else { "WITHIN" }
    }
}

#[derive(Default)]
pub struct Links {
    pub between: Vec<usize>,
    pub within: Vec<usize>,
}

pub struct Graph {
    pub edges: Vec<Edge>,
    pub links: Vec<Links>,
}

fn read_edges(
    path: &Path,
    x: &Assay,
    other: &Assay,
    rows: &[Feature],
    allowed: Option<&HashSet<usize>>,
    edges: &mut BTreeMap<String, Edge>,
) -> Result<()> {
    let between = other.kind == 'Y';
    let mut table = Table::open(path)?;
    ensure!(
        table.header.len() >= 3,
        "{} requires two nodes and a direction",
        path.display()
    );
    let mut row = StringRecord::new();
    while table.read(&mut row)? {
        let dir = number(&row[2])?;
        ensure!(
            dir == 1. || dir == -1.,
            "direction must be 1 or -1 in {} for {} and {}",
            path.display(),
            &row[0],
            &row[1]
        );
        let (Some(&a), Some(&b)) = (x.by_name.get(&row[0]), other.by_name.get(&row[1])) else {
            continue;
        };
        if allowed.is_some_and(|set| !set.contains(&b)) {
            continue;
        }
        let rho = correlation(&rows[a].values, &rows[b].values);
        // only the between-network reader assigns zero correlation a positive sign
        let matches = if between {
            (rho >= 0.) == (dir > 0.)
        } else {
            rho * dir > 0.
        };
        if matches {
            let key = format!("{}___{}", rows[a].tag, rows[b].tag);
            edges.entry(key.clone()).or_insert(Edge {
                key,
                a,
                b,
                sign: dir as i8,
                between,
            });
        }
    }
    Ok(())
}

impl Graph {
    pub fn read(cfg: &Config, assays: &mut [Assay], rows: &[Feature], dir: &Path) -> Result<Self> {
        let mut all = BTreeMap::new();
        if let Some(path) = &cfg.within {
            read_edges(path, &assays[0], &assays[0], rows, None, &mut all)?;
        }
        let mut targets = &[][..];
        let matched;
        if cfg.analyze_z && (!cfg.analyze_y || cfg.normalize_by == 'X') {
            assays[0].order = assays[0].intersect_z(assays.last().unwrap(), rows);
        } else if cfg.analyze_y {
            if cfg.analyze_z {
                matched = assays[1].intersect_z(&assays[2], rows);
                targets = &matched;
            } else {
                targets = &assays[1].order;
            }
        }
        if cfg.analyze_y {
            let allowed = targets.iter().copied().collect();
            read_edges(
                cfg.between.as_ref().unwrap(),
                &assays[0],
                &assays[1],
                rows,
                Some(&allowed),
                &mut all,
            )?;
        }
        ensure!(
            !all.is_empty(),
            "no network edges matched the features and correlation directions"
        );
        let edges: Vec<_> = all.into_values().collect();
        write_file(&dir.join("BGlist.txt"), |out| {
            for edge in &edges {
                writeln!(out, "{}", edge.key)?;
            }
            Ok(())
        })?;

        let mut neighbors: Vec<_> = (0..rows.len()).map(|_| Links::default()).collect();
        let mut index = HashMap::with_capacity(edges.len());
        let x_names: HashSet<_> = assays[0].order.iter().copied().collect();
        for (i, e) in edges.iter().enumerate() {
            index.insert((e.a, e.b), i);
            if e.between {
                neighbors[e.a].between.push(e.b);
                neighbors[e.b].within.push(e.a);
            } else if x_names.contains(&e.a) && x_names.contains(&e.b) {
                neighbors[e.a].within.push(e.b);
                neighbors[e.b].within.push(e.a);
            }
        }
        // the reference keeps the last parent set when a y feature has no targets
        let mut previous: Option<usize> = None;
        for &y in targets {
            if neighbors[y].within.is_empty() {
                if let Some(p) = previous {
                    neighbors[y].within = neighbors[p].within.clone();
                }
            } else {
                previous = Some(y);
            }
        }
        let mut nodes: Vec<_> = (0..rows.len())
            .filter(|&i| !neighbors[i].between.is_empty() || !neighbors[i].within.is_empty())
            .collect();
        nodes.sort_unstable_by_key(|&i| &rows[i].tag);
        let mut links: Vec<_> = (0..rows.len()).map(|_| Links::default()).collect();
        write_file(&dir.join("Features_Neighbors.txt"), |out| {
            writeln!(out, "Feature\tGene\tType\tNeighbor_inData\tNumNeigh_inData")?;
            for i in nodes {
                let node = &rows[i];
                let adjacent = &mut neighbors[i];
                for list in [&mut adjacent.between, &mut adjacent.within] {
                    list.sort_unstable_by_key(|&j| &rows[j].tag);
                    list.dedup();
                }
                write!(out, "{}\t{}\tdat{}\t", node.tag, node.name, node.kind)?;
                for (n, &j) in adjacent.between.iter().chain(&adjacent.within).enumerate() {
                    if n > 0 {
                        write!(out, ";")?;
                    }
                    write!(out, "{}", rows[j].tag)?;
                }
                writeln!(out, "\t{}", adjacent.between.len() + adjacent.within.len())?;

                // a y node's incoming edges go in the second set, including the edge being scored
                let entry = &mut links[i];
                entry
                    .between
                    .extend(adjacent.between.iter().filter_map(|&j| index.get(&(i, j))));
                entry.within.extend(
                    adjacent
                        .within
                        .iter()
                        .filter_map(|&j| index.get(&(i, j)).or_else(|| index.get(&(j, i)))),
                );
                entry.between.sort_unstable();
                entry.within.sort_unstable();
            }
            Ok(())
        })?;
        Ok(Self { edges, links })
    }
}
