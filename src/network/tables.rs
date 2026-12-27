use super::{Dense, Layer, data::Data};
use crate::output::{RNum, write_file};
use anyhow::Result;
use std::io::Write;
use std::path::Path;

pub(super) fn matrix(path: &Path, data: &Data, matrix: &Dense) -> Result<()> {
    let keys: Vec<_> = (0..data.names.len()).map(|i| data.key(i)).collect();
    write_file(path, |out| {
        writeln!(out, "Key\tFeature\t{}", keys.join("\t"))?;
        for (i, key) in keys.iter().enumerate() {
            write!(out, "{key}\t{}", data.names[i])?;
            for x in matrix.row(i).iter() {
                write!(out, "\t{}", RNum(*x))?;
            }
            writeln!(out)?;
        }
        Ok(())
    })
}

pub(super) fn combined(path: &Path, data: &Data) -> Result<()> {
    write_file(path, |out| {
        writeln!(out, "Feature\t{}", data.samples.join("\t"))?;
        for (i, name) in data.names.iter().enumerate() {
            write!(out, "{name}")?;
            for &x in data.values.column(i).iter() {
                write!(out, "\t{}", RNum(x))?;
            }
            writeln!(out)?;
        }
        Ok(())
    })
}

pub(super) fn sign(x: f64) -> i8 {
    (x > 0.) as i8 - (x < 0.) as i8
}

pub(super) fn network(
    path: &Path,
    inputs: &[Layer],
    data: &Data,
    adjacency: &Dense,
    values: &Dense,
    report_correlation: bool,
) -> Result<usize> {
    let n = adjacency.nrows();
    let edges = || {
        (0..n).flat_map(|j| {
            (j + 1..n).filter_map(move |i| (adjacency[(i, j)] != 0.).then_some((i, j)))
        })
    };
    // r factors the two endpoint columns separately, so missing levels change the labels
    let mut seen_a = [false; 3];
    let mut seen_b = [false; 3];
    for (i, j) in edges() {
        seen_a[data.layers[i]] = true;
        seen_b[data.layers[j]] = true;
    }
    let label = |seen: &[bool], i: usize| {
        let rank = seen[..data.layers[i]].iter().filter(|&&v| v).count();
        &inputs[rank].name
    };
    let mut count = 0;
    write_file(path, |out| {
        write!(out, "nodeA\tnodeB\tdir")?;
        if report_correlation {
            write!(out, "\tpartialcor")?;
        }
        writeln!(out, "\tDatatypeA\tDatatypeB\tEdgeType")?;
        for (i, j) in edges() {
            let a = label(&seen_a, i);
            let b = label(&seen_b, j);
            let kind = if a == b { "Within" } else { "Between" };
            let value = values[(i, j)];
            write!(out, "{}\t{}\t{}", data.names[i], data.names[j], sign(value))?;
            if report_correlation {
                write!(out, "\t{}", RNum(value))?;
            }
            writeln!(out, "\t{a}\t{b}\t{kind}")?;
            count += 1;
        }
        Ok(())
    })?;
    Ok(count)
}
