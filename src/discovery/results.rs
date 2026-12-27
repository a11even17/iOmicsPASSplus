use crate::math;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use anyhow::Result;

use super::Prepared;
use super::pam::Fit;
use crate::output::{Num, write_file};

pub struct Selection {
    pub edges: Vec<usize>,
    pub signatures: Vec<[Vec<usize>; 2]>,
}

impl Prepared {
    pub fn select(&self, fit: &Fit, cut: &[f64], dir: &Path) -> Result<Selection> {
        let labels = &self.samples.labels;
        let mut selected = Vec::new();
        let mut signatures = vec![[Vec::new(), Vec::new()]; labels.len()];
        let mut nodes = BTreeMap::new();
        let mut survived = vec![false; self.rows.len() * labels.len()];
        let mut changes = vec![0.; labels.len()];
        write_file(&dir.join("EdgesSelected_minThres.txt"), |out| {
            write!(out, "Edge\tNodeA\tNodeB\tGeneA\tGeneB\tInteractionType")?;
            for g in labels {
                write!(out, "\t{g}_dikNew\t{g}_sigEdge\t{g}_dir\t{g}_absdiknew")?;
            }
            writeln!(out)?;
            for (i, e) in self.graph.edges.iter().enumerate() {
                let (a, b) = (&self.rows[e.a], &self.rows[e.b]);
                nodes.insert(&a.tag, e.a);
                nodes.insert(&b.tag, e.b);
                let mut keep = false;
                for (g, d) in changes.iter_mut().enumerate() {
                    *d = fit.shrink(i, g, cut);
                    if d.abs() > 0. {
                        keep = true;
                        signatures[g][usize::from(*d < 0.)].push(i);
                        survived[e.a * labels.len() + g] = true;
                        survived[e.b * labels.len() + g] = true;
                    }
                }
                if !keep {
                    continue;
                }
                selected.push(i);
                e.write_key(&self.rows, out)?;
                write!(
                    out,
                    "\t{}\t{}\t{}\t{}\t{}",
                    a.tag,
                    b.tag,
                    a.name,
                    b.name,
                    e.kind()
                )?;
                for &d in &changes {
                    let kind = if d != 0. { e.kind() } else { "died" };
                    let dir = if d > 0. {
                        "up"
                    } else if d < 0. {
                        "down"
                    } else {
                        "died"
                    };
                    write!(out, "\t{}\t{kind}\t{dir}\t{}", Num(d), Num(d.abs()))?;
                }
                writeln!(out)?;
            }
            Ok(())
        })?;

        write_file(&dir.join("PredictiveEdges_Parameters.txt"), |out| {
            write!(out, "GeneA\tGeneB\tInteractionType\tSign\tSi\tSo")?;
            for label in labels {
                write!(out, "\t{label}_Xikbar")?;
            }
            writeln!(out)?;
            for &i in &selected {
                let e = &self.graph.edges[i];
                write!(
                    out,
                    "{}\t{}\t{}\t{}\t{}\t{}",
                    self.rows[e.a].name,
                    self.rows[e.b].name,
                    e.kind(),
                    e.sign,
                    Num(fit.si[i]),
                    Num(fit.so)
                )?;
                for g in 0..labels.len() {
                    write!(out, "\t{}", Num(fit.centroid(i, g, fit.shrink(i, g, cut))))?;
                }
                writeln!(out)?;
            }
            Ok(())
        })?;

        write_file(&dir.join("AttributesTable.txt"), |out| {
            write!(out, "Node\tGene\tType")?;
            for label in labels {
                write!(out, "\t{label}_surv")?;
            }
            writeln!(out)?;
            for (tag, i) in nodes {
                let feature = &self.rows[i];
                write!(out, "{tag}\t{}\tdat{}", feature.name, feature.kind)?;
                for g in 0..labels.len() {
                    if survived[i * labels.len() + g] {
                        write!(out, "\tdat{}", feature.kind)?;
                    } else {
                        write!(out, "\tdied")?;
                    }
                }
                writeln!(out)?;
            }
            Ok(())
        })?;
        Ok(Selection {
            edges: selected,
            signatures,
        })
    }

    fn scores(&self, fit: &Fit, cut: &[f64], samples: &[usize], selected: &[usize]) -> Vec<f64> {
        let k = cut.len();
        let mut scores = vec![0.; samples.len() * k];
        let mut centroids = vec![0.; k];
        let edges = &self.graph.edges;
        for &i in selected {
            let sd = fit.si[i] + fit.so;
            let denom = sd * sd;
            for (g, mu) in centroids.iter_mut().enumerate() {
                *mu = fit.centroid(i, g, fit.shrink(i, g, cut));
            }
            for (&s, row) in samples.iter().zip(scores.chunks_exact_mut(k)) {
                let x = self.expression(&edges[i], s, true);
                for (score, mu) in row.iter_mut().zip(&centroids) {
                    let d = x - mu;
                    *score += d * d / denom;
                }
            }
        }
        for (&s, row) in samples.iter().zip(scores.chunks_exact_mut(k)) {
            for (g, val) in row.iter_mut().enumerate() {
                *val -= 2. * math::ln(self.samples.prior(s, g, false));
            }
        }
        scores
    }

    pub fn classify(
        &self,
        fit: &Fit,
        cut: &[f64],
        selection: &Selection,
        dir: &Path,
    ) -> Result<usize> {
        let data = &self.samples;
        let scores = self.scores(fit, cut, &data.common, &selection.edges);
        let mut errors = 0;
        let mut prob = vec![0.; data.labels.len()];
        write_file(&dir.join("SampleClass_Probabilities.txt"), |out| {
            write!(out, "Subject")?;
            for name in &data.labels {
                write!(out, "\tDiscriminantScore_{name}\tProb_{name}")?;
            }
            writeln!(out, "\tTrueClass\tPredictedClass")?;
            for (&s, row) in data
                .common
                .iter()
                .zip(scores.chunks_exact(data.labels.len()))
            {
                let max = row.iter().copied().fold(0., f64::max);
                let mut total = 0.;
                for (p, &score) in prob.iter_mut().zip(row) {
                    *p = math::exp(-0.5 * (score - max));
                    total += *p;
                }
                let mut best = 0;
                write!(out, "{}", data.ids[s])?;
                for g in 0..row.len() {
                    prob[g] /= total;
                    if prob[g] > prob[best] {
                        best = g;
                    }
                    write!(out, "\t{}\t{}", Num(row[g]), Num(prob[g]))?;
                }
                // std::to_string compares all scores at six decimal places for ties
                let first = format!("{:.6}", row[0]);
                let tie = row[1..].iter().all(|x| format!("{x:.6}") == first);
                let prediction = if tie { "Tie" } else { &data.labels[best] };
                if tie || best != data.class[s] {
                    errors += 1;
                }
                writeln!(out, "\t{}\t{prediction}", data.labels[data.class[s]])?;
            }
            Ok(())
        })?;
        Ok(errors)
    }
}
