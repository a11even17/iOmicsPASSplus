use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use csv::StringRecord;

use super::{Options, levels, round};
use crate::enrichment::node;
use crate::output::{RNum, write_file};
use crate::table::{Table, number};

struct TopEdge {
    a: String,
    b: String,
    magnitude: f64,
    score: f64,
    direction: Option<String>,
}

fn average(values: &[f64], columns: &[usize]) -> f64 {
    let mut total = 0.;
    let mut n = 0;
    for &i in columns {
        if !values[i].is_nan() {
            total += values[i];
            n += 1;
        }
    }
    total / n as f64
}

pub(super) fn summarize(input: &Path, dir: &Path, opts: &Options, base: f64) -> Result<usize> {
    let mut table = Table::open(&input.join("EdgesSelected_minThres.txt"))?;
    let nodes = [table.column("NodeA")?, table.column("NodeB")?];
    let genes = [table.column("GeneA")?, table.column("GeneB")?];
    let abs: Vec<_> = table
        .header
        .iter()
        .enumerate()
        .filter_map(|(i, key)| {
            key.to_ascii_lowercase()
                .ends_with("_absdiknew")
                .then_some(i)
        })
        .collect();
    ensure!(
        !abs.is_empty(),
        "no absolute dik columns in the selected edge table"
    );
    let find = |name: &str| table.header.iter().position(|s| s == name);
    let group = opts.group.as_deref().filter(|g| *g != "magnitude");
    let (ranking, direction) = if let Some(g) = group {
        let index =
            find(&format!("{g}_absdiknew")).with_context(|| format!("unknown group {g}"))?;
        (vec![index], find(&format!("{g}_dir")))
    } else {
        (abs.clone(), None)
    };
    // the app looks up lowercase _diknew literally, then falls back to the magnitude for _dikNew
    let signed: Vec<_> = ranking
        .iter()
        .filter_map(|&i| {
            let name = &table.header[i];
            find(&format!(
                "{}_diknew",
                &name[..name.len() - "_absdiknew".len()]
            ))
        })
        .collect();
    let numeric: Vec<_> = table
        .header
        .iter()
        .map(|s| {
            let name = s.to_ascii_lowercase();
            name.ends_with("_diknew") || name.ends_with("_absdiknew")
        })
        .collect();

    let mut degrees = HashMap::<String, usize>::new();
    let mut top = Vec::<TopEdge>::with_capacity(11);
    let mut count = 0;
    let mut values = vec![0.; numeric.len()];
    let mut row = StringRecord::new();
    write_file(&dir.join("EdgesSelected.txt"), |out| {
        writeln!(
            out,
            "{}",
            table.header.iter().collect::<Vec<_>>().join("\t")
        )?;
        while table.read(&mut row)? {
            for (i, &is_number) in numeric.iter().enumerate() {
                if is_number {
                    values[i] = number(&row[i])?;
                }
            }
            if let Some(threshold) = opts.threshold {
                let max = abs.iter().fold(f64::NEG_INFINITY, |m, &i| m.max(values[i]));
                if max + base <= threshold {
                    continue;
                }
            }
            count += 1;
            for i in nodes {
                if let Some(degree) = degrees.get_mut(&row[i]) {
                    *degree += 1;
                } else {
                    degrees.insert(row[i].to_owned(), 1);
                }
            }
            let magnitude = average(&values, &ranking);
            let rank =
                top.partition_point(|other| magnitude.is_nan() || other.magnitude >= magnitude);
            if rank < 10 {
                let score = if signed.is_empty() {
                    magnitude
                } else {
                    average(&values, &signed)
                };
                top.insert(
                    rank,
                    TopEdge {
                        a: row[genes[0]].to_string(),
                        b: row[genes[1]].to_string(),
                        magnitude,
                        score: round(score, 1000.),
                        direction: direction.map(|i| row[i].to_string()),
                    },
                );
                top.truncate(10);
            }
            for (i, s) in row.iter().enumerate() {
                if i != 0 {
                    write!(out, "\t")?;
                }
                if numeric[i] {
                    write!(out, "{}", RNum(values[i]))?;
                } else {
                    write!(out, "{s}")?;
                }
            }
            writeln!(out)?;
        }
        Ok(())
    })?;
    let mut hubs = levels(degrees.keys().cloned());
    hubs.sort_by_key(|name| std::cmp::Reverse(degrees[name]));
    write_file(&dir.join("TopNodes.txt"), |out| {
        writeln!(out, "Node\tType\tDegree")?;
        for name in hubs.iter().take(10) {
            let layer = if name.contains("datY") { "Y" } else { "X" };
            writeln!(out, "{}\tData {layer}\t{}", node(name).0, degrees[name])?;
        }
        Ok(())
    })?;
    write_file(&dir.join("TopEdges.txt"), |out| {
        write!(out, "GeneA\tGeneB\t{} dik*", group.unwrap_or("avg"))?;
        if direction.is_some() {
            write!(out, "\tDirection")?;
        }
        writeln!(out)?;
        for edge in top {
            write!(out, "{}\t{}\t{}", edge.a, edge.b, RNum(edge.score))?;
            if let Some(d) = edge.direction {
                write!(out, "\t{d}")?;
            }
            writeln!(out)?;
        }
        Ok(())
    })?;
    Ok(count)
}
