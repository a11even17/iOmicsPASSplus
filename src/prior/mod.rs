mod binary;
mod multi;

use crate::math::Fma;
use std::collections::HashSet;
use std::io::Write;
use std::path::Path;

use crate::output::{RNum, write_file};
use crate::table::{Identifier, Table, number, parse_numeric};
use anyhow::{Context, Result, ensure};
use csv::StringRecord;
use icu_collator::Collator;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0., |sum, (&x, &y)| x.fma(y, sum))
}

struct Clinical {
    header: StringRecord,
    data: Vec<StringRecord>,
}

impl Clinical {
    fn read(path: &Path) -> Result<Self> {
        let mut table = Table::input(path, 1)?;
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
        let kind = Identifier::infer(values());
        if matches!(
            kind,
            Identifier::Integer | Identifier::Real | Identifier::Unknown
        ) {
            if !categorical {
                return Levels::Continuous;
            }
            let mut nums: Vec<f64> = values().map(|s| parse_numeric(s).unwrap()).collect();
            nums.sort_unstable_by(f64::total_cmp);
            nums.dedup();
            return Levels::Numeric(nums, kind);
        }
        // r's factor order sets the reference category, even when only the case differs
        let collator = Collator::try_new(Default::default(), Default::default())
            .expect("built-in root collation data");
        let mut seen = HashSet::new();
        let mut labels: Vec<_> = values()
            .map(|v| kind.read(v))
            .filter(|v| seen.insert(v.clone()))
            .map(|v| v.into_owned())
            .collect();
        labels.sort_by(|a, b| collator.compare(a, b));
        Levels::Text(labels, kind)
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
    Numeric(Vec<f64>, Identifier),
    Text(Vec<String>, Identifier),
}

impl Levels {
    fn len(&self) -> usize {
        match self {
            Self::Continuous => 0,
            Self::Numeric(v, _) => v.len(),
            Self::Text(v, _) => v.len(),
        }
    }

    fn index(&self, s: &str) -> Option<usize> {
        match self {
            Self::Continuous => None,
            Self::Text(v, kind) => {
                let name = kind.read(s);
                v.iter().position(|x| x == &name)
            }
            Self::Numeric(v, _) => {
                let value = parse_numeric(s)?;
                v.iter().position(|&x| x == value)
            }
        }
    }

    fn labels(self) -> Vec<String> {
        match self {
            Self::Continuous => Vec::new(),
            Self::Text(labels, _) => labels,
            Self::Numeric(v, Identifier::Integer) => {
                v.into_iter().map(|x| (x as i32).to_string()).collect()
            }
            Self::Numeric(v, _) => v.into_iter().map(|x| RNum(x).to_string()).collect(),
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
    pub multinomial: bool,
}

impl Prior {
    pub fn drops_dimensions(&self) -> bool {
        self.multinomial && (self.groups.len() == 2 || self.ids.len() == 1)
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        write_file(path, |out| {
            // predict.multinom drops singleton dimensions, keep the full matrix in memory and reproduce the vector on disk
            if self.drops_dimensions() {
                writeln!(out, "ID\ty.pred")?;
                for (id, probs) in self.ids.iter().zip(&self.probabilities) {
                    let start = usize::from(self.groups.len() == 2);
                    for &p in &probs[start..] {
                        writeln!(out, "{id}\t{}", RNum(p))?;
                    }
                }
                return Ok(());
            }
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

fn drop_empty_groups(groups: &mut Vec<String>, y: &mut [usize]) -> Result<()> {
    let mut used = vec![false; groups.len()];
    for &class in y.iter() {
        used[class] = true;
    }
    ensure!(
        used.iter().filter(|&&v| v).count() >= 2,
        "at least two outcomes need complete training rows"
    );
    if used.contains(&false) {
        // multinom removes empty classes and keeps the original order of the rest
        let mut remap = vec![0; groups.len()];
        for (old, label) in std::mem::take(groups).into_iter().enumerate() {
            if used[old] {
                remap[old] = groups.len();
                groups.push(label);
            }
        }
        for class in y {
            *class = remap[*class];
        }
    }
    Ok(())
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
    ensure!(
        categorical.is_empty()
            || categorical
                .iter()
                .any(|name| data.column(name).is_ok_and(|i| i != ycol)),
        "no categorical predictors found in the training data"
    );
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
            x.push(values.as_slice());
            y.push(outcome.index(&row[ycol]).context("invalid outcome")?);
        }
    }
    // createPrior counts a missing outcome as a distinct value before dropping incomplete training rows
    let multinomial = outcome.len() > 2 || data.data.iter().any(|row| missing(&row[ycol]));
    let first = outcome.index(&data.data[0][ycol]);
    let mut groups = outcome.labels();
    drop_empty_groups(&mut groups, &mut y)?;
    let (beta, converged) = if multinomial {
        multi::fit(&x, &y, groups.len())?
    } else {
        binary::fit(&x, &y)?
    };
    // the r wrapper labels binary columns in first-seen order even though glm sorts the factor levels
    if !multinomial && first == Some(1) {
        groups.swap(0, 1);
    }
    let (target, rows) = if let Some(path) = test {
        let target = Clinical::read(path)?;
        ensure!(
            target.header.len() == variables.len() + 1,
            "expected the same predictors in training and test data"
        );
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
                if multinomial {
                    multi::predict(&beta, row, &mut probs);
                } else {
                    binary::predict(&beta, row, &mut probs);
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
        multinomial,
    })
}
