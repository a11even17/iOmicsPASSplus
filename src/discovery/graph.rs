use std::collections::{HashMap, HashSet, hash_map::Entry};
use std::io::Write;
use std::path::Path;

use anyhow::{Result, ensure};
use csv::StringRecord;

use super::data::{Assay, Feature};
use crate::Config;
use crate::output::write_file;
use crate::stats::Observations;
use crate::table::number;

pub struct Edge {
    pub a: usize,
    pub b: usize,
    pub sign: i8,
    pub between: bool,
}

impl Edge {
    pub fn write_key(&self, rows: &[Feature], out: &mut impl Write) -> std::io::Result<()> {
        write!(out, "{}___{}", rows[self.a].tag, rows[self.b].tag)
    }

    pub fn kind(&self) -> &'static str {
        if self.between { "BTW" } else { "WITHIN" }
    }
}

#[derive(Default)]
pub struct Links {
    pub between: Vec<usize>,
    pub within: Vec<usize>,
}

type EdgeIndex = HashMap<(usize, usize), usize>;

impl Links {
    fn is_empty(&self) -> bool {
        self.between.is_empty() && self.within.is_empty()
    }

    fn resolve(&mut self, i: usize, adjacent: &Self, index: &EdgeIndex) {
        self.between.clear();
        self.within.clear();
        self.between
            .extend(adjacent.between.iter().filter_map(|&j| index.get(&(i, j))));
        // y nodes keep their incoming edges in the second set, including the edge being scored
        self.within.extend(
            adjacent
                .within
                .iter()
                .filter_map(|&j| index.get(&(i, j)).or_else(|| index.get(&(j, i)))),
        );
        self.between.sort_unstable();
        self.within.sort_unstable();
    }
}

pub struct Graph {
    pub edges: Vec<Edge>,
    links: Vec<Links>,
    partial: Option<(Vec<Links>, EdgeIndex)>,
}

fn read_edges(
    cfg: &Config,
    path: &Path,
    x: &Assay,
    other: &Assay,
    observations: &[Observations<'_>],
    allowed: Option<&HashSet<usize>>,
    edges: &mut HashMap<(usize, usize), i8>,
) -> Result<()> {
    let between = other.kind == 'Y';
    let mut table = cfg.input_table(path, 2)?;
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
        let Entry::Vacant(entry) = edges.entry((a, b)) else {
            continue;
        };
        let rho = observations[a].correlation(&observations[b]);
        // only the between-network reader assigns zero correlation a positive sign
        let matches = if between {
            (rho >= 0.) == (dir > 0.)
        } else {
            rho * dir > 0.
        };
        if matches {
            entry.insert(dir as i8);
        }
    }
    Ok(())
}

impl Graph {
    pub fn endpoints<'a>(&'a self, e: &Edge, scratch: &'a mut Links) -> (&'a Links, &'a Links) {
        let left = &self.links[e.a];
        if let Some((adjacent, index)) = &self.partial
            && adjacent[e.b].is_empty()
        {
            // fillPAMmap2 reuses the first node's neighbors if the second node dropped out of the z intersection
            scratch.resolve(e.b, &adjacent[e.a], index);
            return (left, scratch);
        }
        (left, &self.links[e.b])
    }

    pub fn read(cfg: &Config, assays: &mut [Assay], rows: &[Feature], dir: &Path) -> Result<Self> {
        let mut all = HashMap::new();
        let observations: Vec<_> = rows
            .iter()
            .map(|row| Observations::new(&row.values))
            .collect();
        let mut targets = &[][..];
        let matched;
        if cfg.analyze_z && (!cfg.analyze_y || cfg.normalize_by == 'X') {
            assays[0].order = assays[0].intersect_z(assays.last().unwrap(), rows);
            // only the older main.cpp intersects x and z before reading the within network
            if cfg.legacy {
                let allowed: HashSet<_> = assays[0].order.iter().copied().collect();
                assays[0].by_name.retain(|_, i| allowed.contains(i));
            }
        } else if cfg.analyze_y {
            if cfg.analyze_z {
                matched = assays[1].intersect_z(&assays[2], rows);
                targets = &matched;
            } else {
                targets = &assays[1].order;
            }
        }
        if let Some(path) = &cfg.within {
            read_edges(
                cfg,
                path,
                &assays[0],
                &assays[0],
                &observations,
                None,
                &mut all,
            )?;
        }
        if cfg.analyze_y {
            let allowed = targets.iter().copied().collect();
            read_edges(
                cfg,
                cfg.between.as_ref().unwrap(),
                &assays[0],
                &assays[1],
                &observations,
                Some(&allowed),
                &mut all,
            )?;
        }
        ensure!(
            !all.is_empty(),
            "no network edges matched the features and correlation directions"
        );
        // rank the feature tags once so sorting edges doesn't need a string per pair
        let mut nodes: Vec<_> = (0..rows.len()).collect();
        nodes.sort_unstable_by_key(|&i| &rows[i].tag);
        let mut rank = vec![0; rows.len()];
        for (pos, &i) in nodes.iter().enumerate() {
            rank[i] = pos;
        }
        let mut edges: Vec<_> = all
            .into_iter()
            .map(|((a, b), sign)| Edge {
                a,
                b,
                sign,
                between: rows[b].kind == 'Y',
            })
            .collect();
        if nodes
            .windows(2)
            .any(|w| rows[w[1]].tag.starts_with(&rows[w[0]].tag))
        {
            // a tag inside a longer feature name makes the separator part of the comparison
            edges.sort_by_cached_key(|e| format!("{}___{}", rows[e.a].tag, rows[e.b].tag));
        } else {
            edges.sort_unstable_by_key(|e| (rank[e.a], rank[e.b]));
        }
        write_file(&dir.join("BGlist.txt"), |out| {
            for edge in &edges {
                edge.write_key(rows, out)?;
                writeln!(out)?;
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
        nodes.retain(|&i| !neighbors[i].is_empty());
        let mut links: Vec<_> = (0..rows.len()).map(|_| Links::default()).collect();
        write_file(&dir.join("Features_Neighbors.txt"), |out| {
            writeln!(out, "Feature\tGene\tType\tNeighbor_inData\tNumNeigh_inData")?;
            for i in nodes {
                let node = &rows[i];
                let adjacent = &mut neighbors[i];
                for list in [&mut adjacent.between, &mut adjacent.within] {
                    list.sort_unstable_by_key(|&j| rank[j]);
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

                links[i].resolve(i, adjacent, &index);
            }
            Ok(())
        })?;
        let partial = (cfg.analyze_z && edges.iter().any(|e| neighbors[e.b].is_empty()))
            .then_some((neighbors, index));
        Ok(Self {
            edges,
            links,
            partial,
        })
    }
}
