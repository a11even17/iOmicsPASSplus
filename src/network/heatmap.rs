use super::cluster::{Tree, complete_linkage};
use super::{Data, Dense, Layer};
use crate::report::raster::Bitmap;
use anyhow::Result;
use std::path::Path;

const LAYERS: [u32; 3] = [0x4169e1, 0x00ffff, 0x836fff];
// the original plots use reversed RdYlBu, bluered and reversed gray.colors
const CROSS: [u32; 20] = [
    0x313695, 0x3a53a3, 0x4371b2, 0x588cc0, 0x6fa7cd, 0x88bdd9, 0xa2d2e5, 0xbbe1ed, 0xd4edf4,
    0xe7eddc, 0xf6e4ab, 0xfdd586, 0xfdbd6f, 0xfba35c, 0xf7844e, 0xf06640, 0xe34932, 0xd42d26,
    0xbc1626, 0xa50026,
];
const DIVERGING: [u32; 20] = [
    0x0000ff, 0x1c1cff, 0x3939ff, 0x5555ff, 0x7171ff, 0x8e8eff, 0xaaaaff, 0xc6c6ff, 0xe3e3ff,
    0xffffff, 0xffffff, 0xffe3e3, 0xffc6c6, 0xffaaaa, 0xff8e8e, 0xff7171, 0xff5555, 0xff3939,
    0xff1c1c, 0xff0000,
];
const GRAY: [u32; 10] = [
    0xe6e6e6, 0xdbdbdb, 0xcfcfcf, 0xc3c3c3, 0xb5b5b5, 0xa7a7a7, 0x969696, 0x838383, 0x6c6c6c,
    0x4d4d4d,
];

#[derive(Clone, Copy)]
enum Scale {
    Covariance(f64),
    Continuous(f64),
    Binary,
    Gray,
}

impl Scale {
    fn color(self, value: f64, diagonal: bool) -> u32 {
        let bin = |limit: f64| (((value / limit + 1.) * 10.).ceil().clamp(1., 20.) as usize) - 1;
        match self {
            Self::Covariance(limit) => CROSS[bin(limit)],
            Self::Continuous(limit) => DIVERGING[bin(limit)],
            Self::Binary => {
                if value != 0. && !diagonal {
                    GRAY[9]
                } else {
                    GRAY[0]
                }
            }
            Self::Gray => GRAY[(value * 10.).ceil().clamp(1., 10.) as usize - 1],
        }
    }
}

fn quartiles(a: &Dense, nonzero: bool) -> (f64, f64) {
    let mut values: Vec<_> = a.iter().copied().filter(|v| !nonzero || *v != 0.).collect();
    let mut quantile = |fraction: f64| {
        let pos = (values.len() - 1) as f64 * fraction;
        let (_, &mut lower, right) = values.select_nth_unstable_by(pos as usize, f64::total_cmp);
        if pos.fract() == 0. {
            lower
        } else {
            let higher = right.iter().copied().fold(f64::INFINITY, f64::min);
            lower * (1. - pos.fract()) + higher * pos.fract()
        }
    };
    (quantile(0.25), quantile(0.75))
}

#[derive(Clone, Copy)]
struct Rect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

pub(super) struct Heatmap<'a> {
    tree: Tree,
    inputs: &'a [Layer],
    layers: &'a [usize],
}

impl<'a> Heatmap<'a> {
    pub fn new(covariance: &Dense, inputs: &'a [Layer], data: &'a Data) -> Self {
        Self {
            tree: complete_linkage(covariance),
            inputs,
            layers: &data.layers,
        }
    }

    fn draw(&self, image: &mut Bitmap, area: Rect, values: &Dense, scale: Scale) {
        let Rect { x, y, w, h } = area;
        let order = &self.tree.order;
        let n = order.len();
        let borders = w.min(h) > n * 12;
        for (i, &row) in order.iter().enumerate() {
            let top = y + i * h / n;
            let height = y + (i + 1) * h / n - top;
            for (j, &col) in order.iter().enumerate() {
                let left = x + j * w / n;
                let width = x + (j + 1) * w / n - left;
                image.rect(
                    left,
                    top,
                    width,
                    height,
                    scale.color(values[(row, col)], row == col),
                );
            }
        }
        if borders {
            for i in 0..=n {
                image.rect(x + i * w / n, y, 2, h, 0xaaaaaa);
                image.rect(x, y + i * h / n, w, 2, 0xaaaaaa);
            }
        }
        if self.inputs.len() > 1 {
            for (i, &feature) in order.iter().enumerate() {
                let color = LAYERS[self.layers[feature]];
                let left = x + i * w / n;
                let top = y + i * h / n;
                image.rect(left, y - 70, x + (i + 1) * w / n - left, 58, color);
                image.rect(x - 70, top, 58, y + (i + 1) * h / n - top, color);
            }
        }
    }

    fn legend(
        &self,
        image: &mut Bitmap,
        x: usize,
        y: usize,
        size: usize,
        hybrid: bool,
    ) -> Result<()> {
        if self.inputs.len() < 2 {
            return Ok(());
        }
        image.text((x, y), "DataType", size as f32, 320, false)?;
        for (i, input) in self.inputs.iter().enumerate() {
            let top = y + 20 + i * (size + 26);
            image.rect(x, top, size + 22, size + 22, LAYERS[i]);
            let name = if hybrid {
                super::data::CODES[i]
            } else {
                &input.name
            };
            image.text(
                (x + size + 34, top + size + 4),
                name,
                size as f32,
                265,
                false,
            )?;
        }
        Ok(())
    }

    fn dendrogram(&self, image: &mut Bitmap, area: Rect, offset: usize) {
        let Rect { x, y, w, h } = area;
        let n = self.tree.order.len();
        let mut nodes = vec![(0., 0.); n];
        for (i, &leaf) in self.tree.order.iter().enumerate() {
            nodes[leaf] = ((i as f64 + 0.5) / n as f64, 0.);
        }
        let max = self
            .tree
            .links
            .last()
            .map(|link| link.2)
            .unwrap_or(0.)
            .max(f64::MIN_POSITIVE);
        let mut branch = |a: (f64, f64), b: (f64, f64)| {
            let vertical = |(t, d): (f64, f64)| {
                (
                    x + (t * w as f64) as usize,
                    y - offset - (d * 214.) as usize,
                )
            };
            let horizontal = |(t, d): (f64, f64)| {
                (
                    x - offset - (d * 318.) as usize,
                    y + (t * h as f64) as usize,
                )
            };
            image.line(vertical(a), vertical(b), 3, 0);
            image.line(horizontal(a), horizontal(b), 3, 0);
        };
        for &(left, right, distance) in &self.tree.links {
            let (a, b) = (nodes[left], nodes[right]);
            let height = distance / max;
            branch(a, (a.0, height));
            branch((a.0, height), (b.0, height));
            branch(b, (b.0, height));
            nodes.push(((a.0 + b.0) * 0.5, height));
        }
    }

    pub fn cross(&self, path: &Path, covariance: &Dense) -> Result<()> {
        let mut image = Bitmap::new(3000, 2550);
        let (q1, q3) = quartiles(covariance, false);
        let limit = if q1.abs() > 0.4 || q3.abs() > 0.4 {
            q3.ceil().max(0.5)
        } else {
            0.5
        };
        let offset = if self.inputs.len() > 1 { 75 } else { 5 };
        let x = 335 + offset;
        let y = 312 + offset;
        let right = if self.inputs.len() > 1 { 2440 } else { 2760 };
        let area = Rect {
            x,
            y,
            w: right - x,
            h: 2525 - y,
        };
        self.draw(&mut image, area, covariance, Scale::Covariance(limit));
        self.dendrogram(&mut image, area, offset);
        image.text(
            (x + area.w / 2, 68),
            "Cross-Covariance Matrix",
            70.,
            area.w,
            true,
        )?;
        for (i, &color) in CROSS.iter().rev().enumerate() {
            image.rect(right + 22, y + i * 31, 43, 31, color);
        }
        for i in 0..=4 {
            let level = limit * (1. - i as f64 / 2.);
            image.text(
                (right + 80, y + 20 + 155 * i),
                &level.to_string(),
                52.,
                132,
                false,
            )?;
        }
        self.legend(&mut image, right + 210, y + 332, 56, false)?;
        image.save(path)
    }

    pub fn panels(
        &self,
        path: &Path,
        raw: &Dense,
        corrected: &Dense,
        precision: &Dense,
        hybrid: Option<(&Dense, &Dense, &Dense)>,
    ) -> Result<()> {
        let covariance = if hybrid.is_some() { raw } else { corrected };
        let span = quartiles(covariance, false).0.abs().ceil().max(1.);
        let (q1, q3) = quartiles(precision, true);
        let mag = if q1.abs().min(q3.abs()) > 0.01 {
            0.01
        } else {
            0.005
        };
        let mut panels = vec![("Sample covariance", raw, Scale::Continuous(span))];
        let (width, height, cols, size) = if let Some((prior, fused, binary)) = hybrid {
            panels.extend([
                (
                    "Estimated Precision matrix (glasso)",
                    precision,
                    Scale::Continuous(mag),
                ),
                ("Adjacency matrix (glasso)", precision, Scale::Binary),
                ("Prior Matrix", prior, Scale::Gray),
                ("Fused matrix (Hybrid)", fused, Scale::Continuous(1.)),
                ("Adjacency matrix (Hybrid)", binary, Scale::Gray),
            ]);
            (4950, 3000, 3, 48)
        } else {
            panels.extend([
                (
                    "Nearest semi-PD covariance",
                    corrected,
                    Scale::Continuous(span),
                ),
                (
                    "Estimated Precision matrix (GLASSO)",
                    precision,
                    Scale::Continuous(mag),
                ),
                ("Adjacency matrix (GLASSO)", precision, Scale::Binary),
            ]);
            (4200, 3600, 2, 60)
        };
        let mut image = Bitmap::new(width, height);
        let offset = if self.inputs.len() > 1 { 95 } else { 25 };
        let h = height / 2;
        let w = width / cols;
        for (i, (title, values, scale)) in panels.into_iter().enumerate() {
            let left = i % cols * w;
            let top = i / cols * h;
            let x = left + offset;
            let y = top + offset + size + 20;
            let right = left + w - if self.inputs.len() > 1 { 374 } else { 25 };
            let area = Rect {
                x,
                y,
                w: right - x,
                h: top + h - 25 - y,
            };
            self.draw(&mut image, area, values, scale);
            self.legend(
                &mut image,
                right + 24,
                top + h / 4,
                size - 6,
                hybrid.is_some(),
            )?;
            image.text(
                (x + area.w / 2, top + size + 6),
                title,
                size as f32 * 1.15,
                area.w,
                true,
            )?;
        }
        image.save(path)
    }
}
