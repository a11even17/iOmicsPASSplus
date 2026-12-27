use super::data::{Data, Pca};
use super::{Criterion, Layer, Score, calibrate};
use crate::report::pdf::{Axis, BLACK, Frame, Page, RED, Text};
use anyhow::Result;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default)]
pub struct Reports {
    pub tag: Option<String>,
    pub pca: bool,
    pub outliers: bool,
    pub calibration: bool,
    pub covariance: bool,
}

impl Reports {
    pub(super) fn path(&self, dir: &Path, name: &str, extension: &str) -> PathBuf {
        let suffix = self
            .tag
            .as_ref()
            .map(|t| format!("_{t}"))
            .unwrap_or_default();
        dir.join(format!("{name}{suffix}.{extension}"))
    }

    pub(super) fn calibration(&self, dir: &Path, scores: &[Score], folds: usize) -> Result<()> {
        let mut page = Page::new(828., 864.);
        for (i, c) in [
            Criterion::Aic,
            Criterion::Bic,
            Criterion::Ebic,
            Criterion::Cv,
        ]
        .into_iter()
        .enumerate()
        {
            let left = 68. + 414. * (i % 2) as f32;
            let bottom = 65. + 432. * (1 - i / 2) as f32;
            let lambda = |s: &Score| {
                if c == Criterion::Cv {
                    s.cv_lambda
                } else {
                    s.lambda
                }
            };
            let frame = Frame {
                bounds: (left, bottom, 318., 306.),
                horizontal: Axis::range(scores.iter().map(lambda)),
                vertical: Axis::range(scores.iter().map(|s| s.value(c))),
            };
            let title = match c {
                Criterion::Cv => format!("{folds}-fold Cross-validation"),
                Criterion::Ebic => "extended-BIC".into(),
                _ => c.label().into(),
            };
            frame.axes(
                &mut page,
                &title,
                Some("Lambda values"),
                if c == Criterion::Cv { "CV(rho)" } else { "" },
                10.,
            );
            let point = |s: &Score| frame.point(lambda(s), s.value(c));
            page.lines(scores.iter().map(point), 0xb3b3b3, 1.);
            for s in scores {
                page.dot(point(s), 0xb3b3b3, 2.6);
            }
            let best = &scores[calibrate::best(scores, c)];
            let (x, y) = point(best);
            page.cross((x, y), 0xff0000, 5.);
            let mut occupied = Vec::with_capacity(scores.len() + 1);
            occupied.push((x - 7., y - 7., 14., 14.));
            for pair in scores.windows(2) {
                let (ax, ay) = point(&pair[0]);
                let (bx, by) = point(&pair[1]);
                let pieces = (((bx - ax).abs().max((by - ay).abs())) / 10.).ceil() as usize;
                for i in 0..=pieces {
                    let t = i as f32 / pieces.max(1) as f32;
                    occupied.push((ax + (bx - ax) * t - 5., ay + (by - ay) * t - 5., 10., 10.));
                }
            }
            let (l, b, w, _) = frame.label_position(x, y, 72., &occupied);
            let label_x = l + w / 2.;
            let label_y = b + 17.;
            let style = Text::new(9.);
            page.text(
                (label_x, label_y),
                &format!("Lambda = {:.3}", lambda(best)),
                style,
            );
            page.text(
                (label_x, label_y - 11.),
                &format!("{} = {:.0}", c.label(), best.value(c)),
                style,
            );
        }
        page.save(&self.path(dir, "CalibrationPlots_glasso", "pdf"))
    }

    pub(super) fn pca(
        &self,
        dir: &Path,
        inputs: &[Layer],
        data: &Data,
        combined: &Pca,
    ) -> Result<()> {
        let mut page = Page::new(396. * (inputs.len() + 1) as f32, 360.);
        let ids: Vec<_> = (0..data.samples.len()).collect();
        let panel = |page: &mut Page, index: usize, name: &str, pca: &Pca, samples: &[usize]| {
            let [pc1, pc2] = &pca.coordinates;
            let [dx, dy] = pca.percentages;
            let frame = Frame {
                bounds: (396. * index as f32 + 65., 64., 305., 236.),
                horizontal: Axis::range(pc1.iter().copied()),
                vertical: Axis::range(pc2.iter().copied()),
            };
            frame.axes(
                page,
                &format!("PCA on {name} data"),
                Some(&format!("PC1 ({dx:.1}%)")),
                &format!("PC2 ({dy:.1}%)"),
                10.,
            );
            for (i, &sample) in samples.iter().enumerate() {
                let (x, y) = frame.point(pc1[i], pc2[i]);
                if combined.outliers[sample] {
                    page.dot((x, y), RED, 3.2);
                    let style = Text::new(9.).color(RED);
                    let id = &data.samples[sample];
                    if x + style.width(id) + 8. > frame.bounds.0 + frame.bounds.2 {
                        page.text((x - 6., y - 3.), id, style.right());
                    } else {
                        page.text((x + 6., y - 3.), id, style.left());
                    }
                } else {
                    page.dot((x, y), BLACK, 2.8);
                }
            }
        };
        panel(&mut page, 0, "all", combined, &ids);
        for (i, layer) in inputs.iter().enumerate() {
            let features = layer_indices(data, i);
            let samples: Vec<_> = ids
                .iter()
                .copied()
                .filter(|&r| features.iter().all(|&c| data.values[(r, c)].is_finite()))
                .collect();
            if samples.len() >= 2 && features.len() >= 2 {
                let values = data.values.select_columns(&features).select_rows(&samples);
                panel(
                    &mut page,
                    i + 1,
                    &layer.name,
                    &Pca::compute(values)?,
                    &samples,
                );
            } else {
                page.text(
                    (396. * (i + 1) as f32 + 198., 180.),
                    &format!("{} has insufficient complete data for PCA", layer.name),
                    Text::new(11.),
                );
            }
        }
        page.save(&self.path(dir, "PCAplot", "pdf"))
    }

    pub(super) fn boxplots(
        &self,
        dir: &Path,
        inputs: &[Layer],
        data: &Data,
        combined: &Pca,
    ) -> Result<()> {
        let mut page = Page::new(864., 360. * inputs.len() as f32);
        let n = data.samples.len();
        for (i, layer) in inputs.iter().enumerate() {
            let cols = layer_indices(data, i);
            let boxes: Vec<_> = (0..n)
                .map(|j| {
                    let mut row: Vec<_> = cols
                        .iter()
                        .map(|&c| data.values[(j, c)])
                        .filter(|x| x.is_finite())
                        .collect();
                    box_stats(&mut row)
                })
                .collect();
            let bottom = 72. + 360. * (inputs.len() - 1 - i) as f32;
            let frame = Frame {
                bounds: (70., bottom, 768., 226.),
                horizontal: Axis {
                    low: 0.,
                    high: n as f64,
                },
                vertical: Axis::range(boxes.iter().flatten().flatten().copied()),
            };
            frame.axes(&mut page, &format!("{} data", layer.name), None, "", 10.);
            let width = 0.72 * frame.bounds.2 / n as f32;
            for (j, values) in boxes.iter().enumerate() {
                let x = frame.x(j as f64 + 0.5);
                let flagged = combined.outliers[j];
                if let Some(values) = values {
                    let [a, b, mid, c, d] = values.map(|v| frame.y(v));
                    page.dashed([(x, a), (x, d)]);
                    for h in [a, d] {
                        page.lines([(x - width / 4., h), (x + width / 4., h)], BLACK, 0.75);
                    }
                    page.rect(
                        (x - width / 2., b, width, c - b),
                        Some(if flagged { 0xff3030 } else { 0xb3b3b3 }),
                    );
                    page.lines([(x - width / 2., mid), (x + width / 2., mid)], BLACK, 1.7);
                }
                if flagged || n <= 100 {
                    let id = &data.samples[j];
                    let size = 8f32.min(110. / id.chars().count().max(1) as f32);
                    page.text(
                        (x + 2., bottom - 8.),
                        id,
                        Text::new(size)
                            .right()
                            .vertical()
                            .color(if flagged { RED } else { BLACK }),
                    );
                }
            }
        }
        page.save(&self.path(dir, "Boxplot_outliers", "pdf"))
    }
}

fn layer_indices(data: &Data, layer: usize) -> Vec<usize> {
    (0..data.names.len())
        .filter(|&i| data.layers[i] == layer)
        .collect()
}

fn box_stats(values: &mut [f64]) -> Option<[f64; 5]> {
    let n = values.len();
    if n == 0 {
        return None;
    }
    values.sort_unstable_by(f64::total_cmp);
    // tukey hinges use the median of each half, including the center for odd lengths
    let at = |twice: usize| (values[twice / 2] + values[twice.div_ceil(2)]) * 0.5;
    let hinge = (n - 1) / 2;
    let q1 = at(hinge);
    let q3 = at(2 * (n - 1) - hinge);
    let limit = 1.5 * (q3 - q1);
    let low = values.iter().find(|&&v| v >= q1 - limit)?;
    let high = values.iter().rev().find(|&&v| v <= q3 + limit)?;
    Some([*low, q1, at(n - 1), q3, *high])
}

#[test]
fn hinges_exclude_isolated_points_from_whiskers() {
    assert_eq!(
        box_stats(&mut [1., 5., 2., 3., 4., 40.]),
        Some([1., 2., 3.5, 5., 5.])
    );
    assert_eq!(
        box_stats(&mut [1., 2., 3., 4., 5.]),
        Some([1., 2., 3., 4., 5.])
    );
}
