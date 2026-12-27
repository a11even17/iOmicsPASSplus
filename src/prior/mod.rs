mod binary;
mod multi;

use std::collections::HashSet;
use std::io::Write;
use std::path::Path;

use crate::output::{RNum, write_file};
use crate::table::{Table, number};
use anyhow::{Context, Result, ensure};
use csv::StringRecord;
use icu_collator::Collator;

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
    fn levels(&self, index: usize, categorical: bool) -> Levels {
        let values = || self.data.iter().map(|r| &r[index]).filter(|v| !missing(v));
        if values().all(|s| s.parse::<f64>().is_ok()) {
            if !categorical {
                return Levels::Continuous;
            }
            let mut nums: Vec<f64> = values().map(|s| s.parse().unwrap()).collect();
            nums.sort_unstable_by(f64::total_cmp);
            nums.dedup();
            return Levels::Numeric(nums);
        }
        // r's factor order sets the reference category, even when only the case differs
        let collator = Collator::try_new(Default::default(), Default::default())
            .expect("built-in root collation data");
        let mut seen = HashSet::new();
        let mut labels: Vec<_> = values()
            .filter(|v| seen.insert(*v))
            .map(str::to_owned)
            .collect();
        labels.sort_by(|a, b| collator.compare(a, b));
        Levels::Text(labels)
    }
}

fn missing(s: &str) -> bool {
    matches!(s, "" | "NA" | "NaN")
}

struct Variable {
    name: String,
    levels: Levels,
}

enum Levels {
    Continuous,
    Numeric(Vec<f64>),
    Text(Vec<String>),
}

impl Levels {
    fn len(&self) -> usize {
        match self {
            Self::Continuous => 0,
            Self::Numeric(v) => v.len(),
            Self::Text(v) => v.len(),
        }
    }

    fn index(&self, s: &str) -> Option<usize> {
        match self {
            Self::Continuous => None,
            Self::Text(v) => v.iter().position(|x| x == s),
            Self::Numeric(v) => {
                let value = s.parse::<f64>().ok()?;
                v.iter().position(|&x| x == value)
            }
        }
    }

    fn labels(self) -> Vec<String> {
        match self {
            Self::Continuous => Vec::new(),
            Self::Text(labels) => labels,
            Self::Numeric(v) => v.into_iter().map(|x| RNum(x).to_string()).collect(),
        }
    }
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
                if matches!(v.levels, Levels::Continuous) {
                    let x = number(value)?;
                    ensure!(x.is_finite(), "invalid value for {} at {}", v.name, &row[0]);
                    values.push(x);
                } else {
                    let code = v
                        .levels
                        .index(value)
                        .with_context(|| format!("new level {value:?} for {}", v.name))?;
                    values.extend((1..v.levels.len()).map(|i| f64::from(i == code)));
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
    let outcome = data.levels(ycol, true);
    ensure!(outcome.len() >= 2, "at least two outcome levels required");
    for name in categorical {
        ensure!(data.column(name)? != ycol, "outcome cannot be a predictor");
    }
    let mut variables = Vec::new();
    for (i, name) in data.header.iter().enumerate().skip(1) {
        if i == ycol {
            continue;
        }
        let levels = data.levels(i, categorical.iter().any(|s| s == name));
        ensure!(levels.len() != 1, "factor {name} needs at least two levels");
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
            y.push(outcome.index(&row[ycol]).context("invalid outcome")?);
        }
    }
    let first = data.data.iter().find_map(|row| outcome.index(&row[ycol]));
    let mut groups = outcome.labels();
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
    if binary && first == Some(1) {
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
