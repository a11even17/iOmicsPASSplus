use super::pdf::{Axis, BLACK, Frame, GRAY, PALETTE, Page, RED, Text};
use crate::matrix::moments;
use crate::table::{Table, number};
use anyhow::{Context, Result, ensure};
use csv::StringRecord;
use std::path::Path;

struct Row {
    threshold: f64,
    error: f64,
    group_errors: Vec<f64>,
    edges: String,
    mean_edges: String,
}

fn read(path: &Path) -> Result<(Vec<String>, Vec<Row>)> {
    let mut table = Table::open(path)?;
    let field = |name: &str| {
        table
            .header
            .iter()
            .position(|key| key == name)
            .with_context(|| format!("missing {name} in {}", path.display()))
    };
    let threshold = field("Threshold")?;
    let overall = field("CVerror")?;
    let selected = field("NumEdgesSelected")?;
    let mean = field("MeanCV_NumEdgesSelected")?;
    let (cols, groups): (Vec<_>, Vec<_>) = table
        .header
        .iter()
        .enumerate()
        .filter_map(|(i, key)| {
            key.strip_prefix("CVerror_")
                .map(|name| (i, name.to_owned()))
        })
        .unzip();
    let mut record = StringRecord::new();
    let mut rows = Vec::new();
    while table.read(&mut record)? {
        let threshold = number(&record[threshold])?;
        let error = number(&record[overall])?;
        ensure!(
            threshold.is_finite() && error.is_finite(),
            "missing threshold or overall error"
        );
        let group_errors = cols
            .iter()
            .map(|&i| number(&record[i]))
            .collect::<Result<_>>()?;
        rows.push(Row {
            threshold,
            error,
            group_errors,
            edges: record[selected].to_owned(),
            mean_edges: record[mean].to_owned(),
        });
    }
    ensure!(!rows.is_empty(), "empty cross-validation table");
    Ok((groups, rows))
}

fn rounded(value: f64) -> String {
    let label = format!("{value:.3}");
    label.trim_end_matches('0').trim_end_matches('.').to_owned()
}

pub fn plot_cv(input: &Path, output: &Path, compact: bool) -> Result<()> {
    let (groups, rows) = read(input)?;
    let min = rows
        .iter()
        .min_by(|a, b| a.error.total_cmp(&b.error))
        .unwrap();
    // both plotting functions exclude the last threshold from the sample sd
    let errors: Vec<_> = rows[..rows.len() - 1].iter().map(|r| r.error).collect();
    let guide = min.error + moments(&errors).1;
    let within = rows
        .iter()
        .filter(|r| r.error.abs() < guide)
        .max_by(|a, b| a.threshold.total_cmp(&b.threshold));
    let mut page = Page::new(504., 360.);
    let frame = Frame {
        bounds: (72., 72., 396., 216.),
        horizontal: Axis::range(rows.iter().map(|r| r.threshold)),
        vertical: Axis::range([0., 1.]),
    };
    frame.axes(
        &mut page,
        "",
        Some("Threshold"),
        "Mean misclassification error",
        10.,
    );
    page.text(
        (270., 334.),
        "Mean number of edges selected",
        Text::new(12.),
    );
    for row in &rows {
        let x = frame.x(row.threshold);
        page.lines([(x, 288.), (x, 295.)], BLACK, 0.75);
        page.text(
            (x + 3., 302.),
            &row.mean_edges,
            Text::new(10.).vertical().left(),
        );
    }
    let point = |row: &Row| frame.point(row.threshold, row.error);
    let mut occupied = Vec::new();
    let mut curve = |a: (f32, f32), b: (f32, f32), color, width| {
        occupied.push((
            a.0.min(b.0) - 2.,
            a.1.min(b.1) - 2.,
            (a.0 - b.0).abs() + 4.,
            (a.1 - b.1).abs() + 4.,
        ));
        page.lines([a, b], color, width);
    };
    for pair in rows.windows(2) {
        curve(point(&pair[0]), point(&pair[1]), BLACK, 1.875);
    }
    for i in 0..groups.len() {
        for pair in rows.windows(2) {
            if pair.iter().all(|r| r.group_errors[i].is_finite()) {
                let at = |r: &Row| frame.point(r.threshold, r.group_errors[i]);
                curve(at(&pair[0]), at(&pair[1]), PALETTE[(i + 1) % 8], 0.75);
            }
        }
    }
    let style = Text::new(10.).left();
    let labels: Vec<_> = std::iter::once("Overall")
        .chain(groups.iter().map(String::as_str))
        .collect();
    let width = labels
        .iter()
        .map(|label| style.width(label))
        .fold(0., f32::max)
        + 40.;
    let height = labels.len() as f32 * 12. + 10.;
    let legend = (72., 288. - height, width, height);
    occupied.push(legend);
    page.rect(legend, Some(0xffffff));
    for (i, label) in labels.iter().enumerate() {
        let y = 277. - i as f32 * 12.;
        page.lines([(81., y), (98., y)], PALETTE[i % 8], 3.);
        page.text((106., y - 3.5), label, style);
    }
    if guide.is_finite() && guide <= frame.vertical.high {
        let y = frame.y(guide);
        page.dashed([(72., y), (468., y)]);
        occupied.push((72., y - 1., 396., 2.));
        if !compact {
            occupied.push((82., y, 125., 14.));
            page.text(
                (82., y + 2.),
                "1 SD above minimum threshold",
                Text::new(8.).bold().color(GRAY).left(),
            );
        }
    }
    let mut mark = |r: &Row, first: bool| {
        let (x, y) = point(r);
        page.cross((x, y), RED, 3.);
        if !first && compact {
            return;
        }
        let edges = if first { &r.edges } else { &r.mean_edges };
        let t = rounded(r.threshold);
        let e = rounded(r.error);
        let lines = if compact {
            [
                format!("Min Threshold={t}"),
                format!("Error={e}"),
                format!("Edges={edges}"),
            ]
        } else {
            let prefix = if first {
                "Minimum Threshold"
            } else {
                "Threshold"
            };
            [
                format!("{prefix} = {t}"),
                format!("Classification Error = {e}"),
                format!("Selected Edges = {edges}"),
            ]
        };
        let style = Text::new(7.);
        let w = lines
            .iter()
            .map(|label| style.width(label))
            .fold(0., f32::max);
        let (left, bottom, w, h) = frame.label_position(x, y, w, &occupied);
        occupied.push((left, bottom, w, h));
        for (i, label) in lines.iter().enumerate() {
            page.text((left + w / 2., bottom + 21. - 9. * i as f32), label, style);
        }
    };
    mark(min, true);
    if let Some(row) = within
        && row.threshold != min.threshold
    {
        mark(row, false);
    }
    page.save(output)
}
