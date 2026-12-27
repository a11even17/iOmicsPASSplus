mod binary;
mod multi;

use std::collections::HashSet;
use std::io::Write;
use std::path::Path;

use crate::output::{RNum, write_file};
use crate::table::{Table, number};
use anyhow::{Context, Result, ensure};
use csv::StringRecord;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0., |sum, (&x, &y)| x.mul_add(y, sum))
}

struct Clinical {
    header: StringRecord,
    data: Vec<StringRecord>,
}

impl Clinical {
    fn read(path: &Path) -> Result<Self> {
        let mut table = Table::open(path)?;
        ensure!(
            table.header.len() >= 2,
            "expected sample ids and clinical variables"
        );
        ensure!(
            table.header.iter().collect::<HashSet<_>>().len() == table.header.len(),
            "duplicate clinical column"
        );
        let mut row = StringRecord::new();
        let mut data = Vec::new();
        let mut ids = HashSet::new();
        while table.read(&mut row)? {
            ensure!(
                !row[0].is_empty() && ids.insert(row[0].to_owned()),
                "empty or repeated sample id {:?}",
                &row[0]
            );
            data.push(std::mem::take(&mut row));
        }
        ensure!(!data.is_empty(), "no clinical data in {}", path.display());
        Ok(Self {
            header: table.header,
            data,
        })
    }
    fn column(&self, name: &str) -> Result<usize> {
        self.header
            .iter()
            .position(|s| s == name)
            .filter(|&i| i > 0)
            .with_context(|| format!("missing clinical variable {name}"))
    }
    fn levels(&self, index: usize) -> (Vec<String>, bool) {
        let mut levels: Vec<_> = self
            .data
            .iter()
            .map(|r| &r[index])
            .filter(|v| !missing(v))
            .map(str::to_owned)
            .collect();
        let numeric = levels.iter().all(|s| s.parse::<f64>().is_ok());
        if numeric {
            levels.sort_by(|a, b| a.parse::<f64>().unwrap().total_cmp(&b.parse().unwrap()));
        } else {
            levels.sort_unstable();
        }
        levels.dedup();
        (levels, numeric)
    }
}

fn missing(s: &str) -> bool {
    matches!(s, "" | "NA" | "NaN")
}

struct Variable {
    name: String,
    levels: Vec<String>,
}

fn design(data: &Clinical, variables: &[Variable]) -> Result<Vec<Vec<f64>>> {
    let indices = variables
        .iter()
        .map(|v| data.column(&v.name))
        .collect::<Result<Vec<_>>>()?;
    data.data
        .iter()
        .map(|row| {
            let mut values = vec![1.];
            for (v, &i) in variables.iter().zip(&indices) {
                let value = &row[i];
                if missing(value) {
                    return Ok(Vec::new());
                }
                if v.levels.is_empty() {
                    let x = number(value)?;
                    ensure!(x.is_finite(), "invalid value for {} at {}", v.name, &row[0]);
                    values.push(x);
                } else {
                    ensure!(
                        v.levels.iter().any(|s| s == value),
                        "new level {value:?} for {}",
                        v.name
                    );
                    values.extend(v.levels.iter().skip(1).map(|s| f64::from(s == value)));
                }
            }
            Ok(values)
        })
        .collect()
}

pub struct Prior {
    pub groups: Vec<String>,
    pub ids: Vec<String>,
    pub probabilities: Vec<Vec<f64>>,
    pub converged: bool,
}

impl Prior {
    pub fn write(&self, path: &Path) -> Result<()> {
        write_file(path, |out| {
            writeln!(out, "ID\t{}", self.groups.join("\t"))?;
            for (id, probs) in self.ids.iter().zip(&self.probabilities) {
                write!(out, "{id}")?;
                for &p in probs {
                    write!(out, "\t{}", RNum(p))?;
                }
                writeln!(out)?;
            }
            Ok(())
        })
    }
}

pub fn create_prior(
    train: &Path,
    outcome: &str,
    categorical: &[String],
    test: Option<&Path>,
) -> Result<Prior> {
    let data = Clinical::read(train)?;
    let ycol = data.column(outcome)?;
    let (mut groups, _) = data.levels(ycol);
    ensure!(groups.len() >= 2, "at least two outcome levels required");
    for name in categorical {
        ensure!(data.column(name)? != ycol, "outcome cannot be a predictor");
    }
    let mut variables = Vec::new();
    for (i, name) in data.header.iter().enumerate().skip(1) {
        if i == ycol {
            continue;
        }
        let (mut levels, numeric) = data.levels(i);
        if numeric && !categorical.iter().any(|s| s == name) {
            levels.clear();
        } else {
            ensure!(levels.len() >= 2, "factor {name} needs at least two levels");
        }
        variables.push(Variable {
            name: name.to_owned(),
            levels,
        });
    }
    let training = design(&data, &variables)?;
    let mut x = Vec::new();
    let mut y = Vec::new();
    for (row, values) in data.data.iter().zip(&training) {
        if !values.is_empty() && !missing(&row[ycol]) {
            x.push(values.clone());
            y.push(groups.iter().position(|s| s == &row[ycol]).unwrap());
        }
    }
    ensure!(
        y.iter().copied().collect::<HashSet<_>>().len() == groups.len(),
        "some outcomes have no complete training rows"
    );
    let binary = groups.len() == 2;
    let (beta, converged) = if binary {
        binary::fit(&x, &y)?
    } else {
        multi::fit(&x, &y, groups.len())?
    };
    // the r wrapper labels binary columns in first-seen order even though glm sorts the factor levels
    if binary
        && let Some(first) = data.data.iter().map(|r| &r[ycol]).find(|s| !missing(s))
        && first != groups[0]
    {
        groups.swap(0, 1);
    }
    let (target, rows) = if let Some(path) = test {
        let target = Clinical::read(path)?;
        let rows = design(&target, &variables)?;
        (target, rows)
    } else {
        (data, training)
    };
    let ids = target.data.iter().map(|r| r[0].to_owned()).collect();
    let probabilities = rows
        .iter()
        .map(|row| {
            let mut probs = vec![f64::NAN; groups.len()];
            if !row.is_empty() {
                if binary {
                    binary::predict(&beta, row, &mut probs);
                } else {
                    multi::predict(&beta, row, &mut probs);
                }
            }
            probs
        })
        .collect();
    Ok(Prior {
        groups,
        ids,
        probabilities,
        converged,
    })
}
