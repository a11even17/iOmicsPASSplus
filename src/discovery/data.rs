use crate::math::{self, Fma};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use csv::StringRecord;

use crate::Config;
use crate::output::{Num, write_file};
use crate::stats::{NA, mean};

pub struct Samples {
    pub ids: Vec<String>,
    pub labels: Vec<String>,
    pub class: Vec<usize>,
    pub groups: Vec<Vec<usize>>,
    pub common: Vec<usize>,
    prior: Option<Vec<Vec<f64>>>,
}

impl Samples {
    pub fn read(cfg: &Config) -> Result<Self> {
        let path = &cfg.phenotype;
        let mut table = cfg.input_table(path, 2)?;
        ensure!(
            table.header.len() >= 2,
            "expected sample and class in {}",
            path.display()
        );
        let mut assignments = BTreeMap::new();
        let mut labels = BTreeSet::new();
        let mut row = StringRecord::new();
        while table.read(&mut row)? {
            let id = &row[0];
            let label = row[1].replace(' ', "_");
            ensure!(
                !id.is_empty() && !label.is_empty(),
                "empty sample or class in {}",
                path.display()
            );
            ensure!(!label.contains(['/', '\\']), "invalid class name {label:?}");
            if let Some(prev) = assignments.insert(id.to_owned(), label.clone()) {
                ensure!(label == prev, "sample {id} occurs in more than one class");
            }
            labels.insert(label);
        }
        ensure!(
            labels.len() >= 2,
            "at least two phenotypic groups are required"
        );
        let labels: Vec<_> = labels.into_iter().collect();
        let (ids, class): (Vec<_>, Vec<_>) = assignments
            .into_iter()
            .map(|(id, label)| (id, labels.binary_search(&label).unwrap()))
            .unzip();
        let mut groups = vec![Vec::new(); labels.len()];
        for (i, &g) in class.iter().enumerate() {
            groups[g].push(i);
        }
        Ok(Self {
            ids,
            labels,
            class,
            groups,
            common: Vec::new(),
            prior: None,
        })
    }

    // keep the original sample indices so the correlation filter runs before prior exclusions
    pub fn align(&mut self, assays: &[Assay], cfg: &Config) -> Result<()> {
        if let Some(path) = cfg.prior.as_deref().filter(|_| cfg.use_prior) {
            let mut table = cfg.input_table(path, 1)?;
            let cols: Vec<_> = table
                .header
                .iter()
                .enumerate()
                .skip(1)
                .map(|(col, name)| (col, self.labels.binary_search(&name.replace(' ', "_")).ok()))
                .collect();
            let mut priors = vec![Vec::new(); self.ids.len()];
            let mut row = StringRecord::new();
            while table.read(&mut row)? {
                let Ok(i) = self.ids.binary_search_by(|id| id.as_str().cmp(&row[0])) else {
                    continue;
                };
                let mut values = vec![1.; self.labels.len()];
                let mut present = false;
                for &(j, class) in &cols {
                    let x = cfg.number(&row[j])?;
                    present |= !x.is_nan() && x != NA;
                    if let Some(g) = class {
                        values[g] = if x.is_nan() { NA } else { x };
                    }
                }
                if present {
                    priors[i] = values;
                }
            }
            self.prior = Some(priors);
        }
        for assay in assays {
            ensure!(
                !assay.order.is_empty(),
                "no features passed the filters in data {}",
                assay.kind
            );
        }
        self.common = (0..self.ids.len())
            .filter(|&s| self.has_prior(s) && assays.iter().all(|a| a.present[s]))
            .collect();
        for (g, members) in self.groups.iter_mut().enumerate() {
            members.retain(|s| self.common.binary_search(s).is_ok());
            ensure!(
                !members.is_empty(),
                "no common samples in class {}",
                self.labels[g]
            );
        }
        ensure!(
            self.common.len() > self.labels.len(),
            "insufficient common samples for pooled variance"
        );
        Ok(())
    }

    pub fn has_prior(&self, i: usize) -> bool {
        self.prior.as_ref().is_none_or(|p| !p[i].is_empty())
    }

    pub fn prior(&self, sample: usize, group: usize, cv: bool) -> f64 {
        if let Some(p) = &self.prior {
            return p[sample][group];
        }
        // cv uses the reciprocal class size but the final model uses equal priors
        let n = if cv {
            self.groups[group].len()
        } else {
            self.groups.len()
        };
        1. / n as f64
    }
}

pub struct Feature {
    pub name: String,
    pub tag: String,
    pub kind: char,
    pub values: Vec<f64>,
}

pub struct Assay {
    pub kind: char,
    pub by_name: HashMap<String, usize>,
    pub order: Vec<usize>,
    pub in_table: Vec<bool>,
    pub present: Vec<bool>,
    pub missing: Vec<usize>,
}

impl Assay {
    pub fn read(
        path: &Path,
        index: usize,
        cfg: &Config,
        samples: &Samples,
        features: &mut Vec<Feature>,
    ) -> Result<Self> {
        let kind = ['X', 'Y', 'Z'][index];
        let log = cfg.log[index];
        let mut table = cfg.input_table(path, 1)?;
        let mut index_by_sample = vec![None; samples.ids.len()];
        for (col, name) in table.header.iter().enumerate().skip(1) {
            if let Ok(s) = samples.ids.binary_search_by(|id| id.as_str().cmp(name)) {
                index_by_sample[s].get_or_insert(col);
            }
        }
        let in_table = index_by_sample.iter().map(Option::is_some).collect();
        let mut columns = Vec::with_capacity(samples.ids.len());
        let mut sizes = vec![0; samples.groups.len()];
        for (s, index) in index_by_sample.into_iter().enumerate() {
            if let Some(j) = index {
                sizes[samples.class[s]] += 1;
                columns.push((s, j));
            }
        }
        ensure!(
            !columns.is_empty(),
            "no phenotype samples in {}",
            path.display()
        );
        let mut data = Self {
            kind,
            by_name: HashMap::new(),
            order: Vec::new(),
            in_table,
            present: vec![false; samples.ids.len()],
            missing: Vec::new(),
        };
        let mut row = StringRecord::new();
        let mut counts = vec![0; sizes.len()];
        let mut values = vec![NA; samples.ids.len()];
        while table.read(&mut row)? {
            let name = &row[0];
            ensure!(!name.is_empty(), "empty feature name in {}", path.display());
            counts.fill(0);
            let mut missing = false;
            for &(s, j) in &columns {
                let x = cfg.number(&row[j]).with_context(|| {
                    format!(
                        "{}: feature {name}, sample {}",
                        path.display(),
                        samples.ids[s]
                    )
                })?;
                if x.is_nan() || (log && x == 0.) {
                    // the file reader only counts a literal 0 as missing before the log transform
                    if cfg.legacy && log && x == 0. && &row[j] != "0" {
                        counts[samples.class[s]] += 1;
                    }
                    values[s] = NA;
                    missing = true;
                } else {
                    counts[samples.class[s]] += 1;
                    // match the order of operations in the data frame reader
                    values[s] = if log {
                        math::ln(x) / std::f64::consts::LN_2
                    } else {
                        x
                    };
                }
            }
            if counts
                .iter()
                .zip(&sizes)
                .any(|(&n, &size)| n < cfg.min_obs || n as f64 / (size as f64) < cfg.min_prop)
            {
                continue;
            }
            if missing {
                data.missing.push(data.order.len());
            }
            for &(s, _) in &columns {
                data.present[s] |= values[s] != NA;
            }
            let idx = *data.by_name.entry(name.to_owned()).or_insert_with(|| {
                let idx = features.len();
                features.push(Feature {
                    name: name.to_owned(),
                    tag: format!("{name}...dat{kind}"),
                    kind,
                    values: vec![NA; values.len()],
                });
                idx
            });
            // duplicate names share a single entry in the subject map
            for (to, &from) in features[idx].values.iter_mut().zip(&values) {
                if from != NA {
                    *to = from;
                }
            }
            data.order.push(idx);
        }
        Ok(data)
    }

    pub fn intersect_z(&self, z: &Assay, features: &[Feature]) -> Vec<usize> {
        // the original intersection reads at most as many z rows as the target contains
        let mut target = self.order.clone();
        let mut other = z.order[..z.order.len().min(target.len())].to_vec();
        target.sort_unstable_by_key(|&i| &features[i].name);
        other.sort_unstable_by_key(|&i| &features[i].name);
        // set_intersection consumes a matching row from both sides, including duplicates
        let mut remaining = other.into_iter().peekable();
        target.retain(|&i| {
            let name = &features[i].name;
            while remaining.next_if(|&j| &features[j].name < name).is_some() {}
            remaining.next_if(|&j| &features[j].name == name).is_some()
        });
        target
    }

    pub fn transform(&self, features: &mut [Feature], samples: &Samples, dir: &Path) -> Result<()> {
        let common = &samples.common;
        let path = dir.join(format!("Ztransform_data{}.txt", self.kind));
        write_file(&path, |out| {
            write!(out, "Feature")?;
            for &s in common {
                write!(out, "\t{}", samples.ids[s])?;
            }
            writeln!(out)?;
            for &i in &self.order {
                let feature = &mut features[i];
                let values = &mut feature.values;
                let mu = mean(common.iter().map(|&s| values[s]));
                // the original sd includes the missing sentinel even though the mean skips it
                let mut sum = 0.;
                // the reference rounds products in groups of four and fuses the remaining terms
                let (blocks, tail) = common.split_at(common.len() / 4 * 4);
                for &s in blocks {
                    let d = values[s] - mu;
                    sum += d * d;
                }
                for &s in tail {
                    let d = values[s] - mu;
                    sum = d.fma(d, sum);
                }
                let sd = (sum / (common.len() - 1) as f64).sqrt();
                write!(out, "{}", feature.tag)?;
                for &s in common {
                    values[s] = (values[s] - mu) / sd;
                    write!(out, "\t{}", Num(values[s]))?;
                }
                writeln!(out)?;
            }
            Ok(())
        })
    }
}
