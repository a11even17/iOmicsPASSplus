use std::path::Path;

use anyhow::{Result, ensure};

use super::pdf::{Axis, Text};
use super::raster::Bitmap;
use crate::enrichment::{Analysis, Correction, Options, Results};

const INK: u32 = 0x333333;
const GRID: u32 = 0xe6e6e6;
const OVERALL: u32 = 0x1a6faf;
const UP: u32 = 0xe74c3c;
const DOWN: u32 = 0x3498db;
const GROUPS: [u32; 5] = [UP, 0x2ecc71, 0x9b59b6, 0xf39c12, 0x1abc9c];

struct Plot {
    x: Axis,
    left: f32,
    right: f32,
    top: f32,
    bottom: f32,
}

impl Plot {
    fn x(&self, value: f64) -> f32 {
        self.left + self.x.scale(value) * (self.right - self.left)
    }

    fn axes(&self, image: &mut Bitmap, title: &str) -> Result<()> {
        for (value, label) in self.x.ticks() {
            let x = self.x(value);
            image.stroke((x, self.top), (x, self.bottom), GRID, 1., false);
            image.label((x, self.bottom + 38.), &label, Text::new(26.), 165.)?;
        }
        image.stroke(
            (self.left, self.top),
            (self.left, self.bottom),
            INK,
            2.,
            false,
        );
        image.stroke(
            (self.left, self.bottom),
            (self.right, self.bottom),
            INK,
            2.,
            false,
        );
        image.label(
            ((self.left + self.right) / 2., self.bottom + 95.),
            title,
            Text::new(32.),
            self.right - self.left,
        )
    }

    fn marker(&self, image: &mut Bitmap, value: f64, color: u32) {
        if (self.x.low..=self.x.high).contains(&value) {
            let x = self.x(value);
            image.stroke((x, self.top), (x, self.bottom), color, 3., true);
        }
    }
}

pub fn plot_cv_image(
    input: &Path,
    path: &Path,
    fitted: Option<f64>,
    selected: Option<f64>,
) -> Result<()> {
    let (groups, rows) = super::read_cv(input)?;
    let fitted = fitted.unwrap_or_else(|| {
        rows.iter()
            .min_by(|a, b| a.error.total_cmp(&b.error))
            .unwrap()
            .threshold
    });
    ensure!(
        fitted.is_finite() && selected.is_none_or(f64::is_finite),
        "expected finite thresholds"
    );
    ensure!(
        rows.iter().all(|r| (0.0..=1.).contains(&r.error)
            && r.group_errors
                .iter()
                .all(|x| x.is_nan() || (0.0..=1.).contains(x))),
        "CV errors must be between 0 and 1"
    );
    let mut image = Bitmap::new(1500, 1000);
    let plot = Plot {
        x: Axis::range(rows.iter().map(|r| r.threshold)),
        left: 150.,
        right: 1110.,
        top: 125.,
        bottom: 855.,
    };
    let y = |value: f64| plot.bottom - (value as f32 + 0.04) / 1.08 * (plot.bottom - plot.top);
    image.label(
        (750., 70.),
        "Cross-Validation: Threshold Selection",
        Text::new(40.).bold(),
        1400.,
    )?;
    image.label(
        (55., 490.),
        "Mean CV Misclassification Error",
        Text::new(31.).vertical(),
        740.,
    )?;
    for tick in 0..=5 {
        let v = f64::from(tick) / 5.;
        image.stroke((plot.left, y(v)), (plot.right, y(v)), GRID, 1., false);
        image.label(
            (132., y(v) + 9.),
            &format!("{v:.1}"),
            Text::new(26.).right(),
            75.,
        )?;
    }
    plot.axes(&mut image, "Threshold (λ)")?;
    let mut legend = vec![("Overall CV error".to_owned(), OVERALL)];
    for (i, name) in groups.iter().enumerate() {
        let color = GROUPS[i % GROUPS.len()];
        legend.push((format!("CVerror_{name}"), color));
        for pair in rows.windows(2) {
            let [a, b] = [&pair[0], &pair[1]].map(|r| (plot.x(r.threshold), y(r.group_errors[i])));
            if a.1.is_finite() && b.1.is_finite() {
                image.stroke(a, b, color, 3., true);
            }
        }
    }
    let mut last = None;
    for row in &rows {
        let point = (plot.x(row.threshold), y(row.error));
        if let Some(prev) = last {
            image.stroke(prev, point, OVERALL, 4., false);
        }
        image.disc(point, 7.5, OVERALL);
        last = Some(point);
    }
    plot.marker(&mut image, fitted, 0xc0392b);
    legend.push((
        format!("Optimal λ = {}", super::cv::rounded(fitted)),
        0xc0392b,
    ));
    if let Some(value) = selected {
        plot.marker(&mut image, value, 0x27ae60);
        legend.push((
            format!("Selected λ = {}", crate::stats::round(value, 100.)),
            0x27ae60,
        ));
    }
    let step = (680. / legend.len() as f32).min(48.);
    for (i, (text, color)) in legend.iter().enumerate() {
        let y = 153. + i as f32 * step;
        image.stroke((1140., y), (1208., y), *color, 4., i != 0);
        image.label(
            (1222., y + step * 0.18),
            text,
            Text::new((step * 0.75).min(25.)).left(),
            250.,
        )?;
    }
    image.save_report(path)
}

fn wrap(text: &str) -> Vec<String> {
    let mut lines = vec![String::new()];
    let mut length = 0;
    for word in text.split_whitespace() {
        // strwrap counts the space after the last word towards the width
        let width = word.chars().count() + 1;
        if length > 0 && length + width > 45 {
            lines.push(String::new());
            length = 0;
        }
        let last = lines.last_mut().unwrap();
        if length > 0 {
            last.push(' ');
        }
        last.push_str(word);
        length += width;
    }
    lines
}

fn bubble(image: &mut Bitmap, x: f32, y: f32, radius: f32, color: u32) {
    image.disc((x, y), radius + 1.4, INK);
    image.disc((x, y), radius, color);
}

pub fn plot_enrichment(results: &Results, opts: &Options, path: &Path) -> Result<()> {
    let gene = results.analysis == Analysis::Gene;
    if results.rows.is_empty() {
        let mut image = Bitmap::new(2000, 1000);
        let text = if gene {
            "No pathway enrichment results."
        } else {
            "No pathways found in the enrichment results."
        };
        image.label((1000., 500.), text, Text::new(40.).color(0x666666), 1800.)?;
        return image.save_report(path);
    }
    let rows = &results.rows[..results.rows.len().min(25)];
    let mut labels = Vec::new();
    let mut positions = Vec::new();
    for row in rows {
        let label = wrap(&row.annotation);
        let index = labels.iter().position(|s| s == &label).unwrap_or_else(|| {
            labels.push(label);
            labels.len() - 1
        });
        positions.push(index);
    }

    let longest = labels
        .iter()
        .flatten()
        .map(|s| s.chars().count())
        .max()
        .unwrap();
    let lines = labels.iter().map(Vec::len).max().unwrap();
    let margin = 27 * ((longest as f64 * 0.67 + 2.) as usize).max(14);
    let width = margin + 1500;
    let height = ((labels.len() + 1) * (23 * lines + 10) + 250).max(1000);
    ensure!(
        width.saturating_mul(height) <= 80_000_000,
        "pathway labels too large to plot"
    );
    let mut image = Bitmap::new(width, height);
    let height = height as f32;
    let width = width as f32;
    let title = if gene {
        "Gene Pathway Enrichment"
    } else {
        "Network Enrichment"
    };
    image.label(
        (width / 2., 65.),
        &format!("{} — {title}", opts.group),
        Text::new(43.).bold(),
        width - 80.,
    )?;
    if results.fallback {
        image.label(
            (width / 2., 112.),
            "(no significant pathways — top 15 shown)",
            Text::new(29.),
            width - 80.,
        )?;
    }

    let neg_log = |p: f64| -p.max(f64::from_bits(1)).log10();
    let max = rows.iter().map(|r| neg_log(r.adjusted)).fold(0., f64::max);
    let plot = Plot {
        x: Axis::range([0., if max > 0. { max * 1.1 } else { 1. }]),
        left: margin as f32,
        right: width - 65.,
        top: if results.fallback { 150. } else { 112. },
        bottom: height - 165.,
    };
    let title = if opts.correction == Correction::None {
        "−log₁₀(p)"
    } else {
        "−log₁₀(adj p)"
    };
    plot.axes(&mut image, title)?;
    if opts.p_value > 0. {
        plot.marker(&mut image, neg_log(opts.p_value), 0x888888);
    }

    // up and down rows with the same wrapped annotation share one axis label
    let mut axis = vec![0.; labels.len()];
    let mut position = 1.;
    for (i, label) in labels.iter().enumerate().rev() {
        axis[i] = position;
        if i != 0 {
            position += (label.len() as f32).max(1.5);
        }
    }
    let units = position + (lines as f32).max(1.5) * 0.5 - 0.5;
    let step = (plot.bottom - plot.top) / units;
    for (i, label) in labels.iter().enumerate() {
        let y = plot.bottom - (axis[i] - 0.5) * step;
        axis[i] = y;
        let line_height = step.min(31.);
        for (j, line) in label.iter().enumerate() {
            let dy = (j as f32 - (label.len() - 1) as f32 / 2. + 0.3) * line_height;
            image.label(
                (plot.left - 22., y + dy),
                line,
                Text::new(line_height * 0.9).right(),
                plot.left - 48.,
            )?;
        }
    }
    for (row, index) in rows.iter().zip(positions) {
        let x = plot.x(neg_log(row.adjusted));
        let color = if row.direction == "up" { UP } else { DOWN };
        let radius = 6. * (1.2 + (row.hits.max(1) as f32).sqrt() * 0.55);
        bubble(&mut image, x, axis[index], radius.min(step * 0.65), color);
    }
    for (i, (text, color)) in [("Up-regulated", UP), ("Down-regulated", DOWN)]
        .into_iter()
        .enumerate()
    {
        let x = plot.left + 430. + i as f32 * 310.;
        bubble(&mut image, x, height - 30., 11., color);
        image.label((x + 23., height - 21.), text, Text::new(24.).left(), 270.)?;
    }
    image.save_report(path)
}
