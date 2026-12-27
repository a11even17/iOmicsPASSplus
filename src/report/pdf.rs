use super::font::{self, Subset};
use anyhow::{Context, Result};
use pdf_writer::{Content, Finish, Name, Pdf, Rect, Ref, Str, TextStr};
use std::path::Path;

pub type Point = (f32, f32);
pub const BLACK: u32 = 0;
pub const GRAY: u32 = 0x666666;
pub const RED: u32 = 0xdf536b;
pub const PALETTE: [u32; 8] = [
    BLACK, RED, 0x61d04f, 0x2297e6, 0x28e2e5, 0xcd0bbc, 0xf5c710, 0x9e9e9e,
];

pub struct Page {
    width: f32,
    height: f32,
    canvas: Content,
    subsets: [Subset; 2],
}

#[derive(Clone, Copy)]
pub struct Text {
    pub size: f32,
    pub color: u32,
    pub bold: bool,
    pub vertical: bool,
    pub align: f32,
}

impl Text {
    pub fn new(size: f32) -> Self {
        Self {
            size,
            color: BLACK,
            bold: false,
            vertical: false,
            align: 0.5,
        }
    }
    pub fn left(mut self) -> Self {
        self.align = 0.;
        self
    }
    pub fn right(mut self) -> Self {
        self.align = 1.;
        self
    }
    pub fn vertical(mut self) -> Self {
        self.vertical = true;
        self
    }
    pub fn bold(mut self) -> Self {
        self.bold = true;
        self
    }
    pub fn color(mut self, color: u32) -> Self {
        self.color = color;
        self
    }

    pub fn width(self, text: &str) -> f32 {
        if !text.is_ascii() {
            return font::width(text, self.bold, self.size);
        }
        // helvetica advances for printable ascii in thousandths of an em
        const WIDTHS: [u16; 95] = [
            278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556,
            556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667,
            667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722,
            667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500,
            556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278,
            556, 500, 722, 500, 500, 500, 334, 260, 334, 584,
        ];
        let units: f32 = text
            .chars()
            .map(|ch| *WIDTHS.get((ch as usize).wrapping_sub(32)).unwrap_or(&556) as f32)
            .sum();
        units * self.size * if self.bold { 0.00106 } else { 0.001 }
    }
}

fn rgb(color: u32) -> [f32; 3] {
    let [_, r, g, b] = color.to_be_bytes();
    [r, g, b].map(|x| x as f32 / 255.)
}

impl Page {
    pub fn new(width: f32, height: f32) -> Self {
        Self {
            width,
            height,
            canvas: Content::new(),
            subsets: Default::default(),
        }
    }

    pub fn save(self, path: &Path) -> Result<()> {
        let mut pdf = Pdf::new();
        let [catalog, pages, page_id, content, normal, bold] = [1, 2, 3, 4, 5, 6].map(Ref::new);
        pdf.catalog(catalog).pages(pages);
        pdf.pages(pages).kids([page_id]).count(1);
        let mut page = pdf.page(page_id);
        page.media_box(Rect::new(0., 0., self.width, self.height))
            .parent(pages)
            .contents(content);
        let fallback = [(Name(b"F3"), Ref::new(7)), (Name(b"F4"), Ref::new(12))];
        {
            let mut resources = page.resources();
            let mut fonts = resources.fonts();
            fonts.pair(Name(b"F1"), normal).pair(Name(b"F2"), bold);
            for (subset, (key, id)) in self.subsets.iter().zip(fallback) {
                if subset.used() {
                    fonts.pair(key, id);
                }
            }
        }
        page.finish();
        for (i, subset) in self.subsets.into_iter().enumerate() {
            if subset.used() {
                subset.embed(&mut pdf, fallback[i].1, i == 1)?;
            }
        }
        for (id, name) in [(normal, "Helvetica"), (bold, "Helvetica-Bold")] {
            pdf.type1_font(id)
                .base_font(Name(name.as_bytes()))
                .encoding_predefined(Name(b"WinAnsiEncoding"));
        }
        pdf.stream(content, &self.canvas.finish());
        std::fs::write(path, pdf.finish()).with_context(|| format!("writing {}", path.display()))
    }

    pub fn text(&mut self, (x, y): Point, text: &str, style: Text) {
        let [r, g, b] = rgb(style.color);
        let shift = style.width(text) * style.align;
        let transform = if style.vertical {
            [0., 1., -1., 0., x, y - shift]
        } else {
            [1., 0., 0., 1., x - shift, y]
        };
        let encoded;
        let (font, bytes) = if text.is_ascii() {
            (
                Name(if style.bold { b"F2" } else { b"F1" }),
                text.as_bytes(),
            )
        } else {
            encoded = self.subsets[style.bold as usize].encode(text, style.bold);
            // keep the original text searchable even when the font lacks a glyph
            self.canvas
                .begin_marked_content_with_properties(Name(b"Span"))
                .properties()
                .actual_text(TextStr(text));
            (
                Name(if style.bold { b"F4" } else { b"F3" }),
                encoded.as_slice(),
            )
        };
        self.canvas
            .set_fill_rgb(r, g, b)
            .begin_text()
            .set_font(font, style.size)
            .set_text_matrix(transform)
            .show(Str(bytes))
            .end_text();
        if !text.is_ascii() {
            self.canvas.end_marked_content();
        }
    }

    pub fn lines(&mut self, points: impl IntoIterator<Item = Point>, color: u32, width: f32) {
        let mut points = points.into_iter();
        let Some((x, y)) = points.next() else { return };
        let [r, g, b] = rgb(color);
        self.canvas
            .set_stroke_rgb(r, g, b)
            .set_line_width(width)
            .move_to(x, y);
        for (x, y) in points {
            self.canvas.line_to(x, y);
        }
        self.canvas.stroke();
    }

    pub fn dashed(&mut self, points: [Point; 2]) {
        self.canvas.set_dash_pattern([3., 3.], 0.);
        self.lines(points, GRAY, 0.75);
        self.canvas.set_dash_pattern([], 0.);
    }

    pub fn rect(&mut self, (x, y, w, h): Bounds, fill: Option<u32>) {
        self.canvas
            .set_stroke_rgb(0., 0., 0.)
            .set_line_width(0.75)
            .rect(x, y, w, h);
        if let Some(c) = fill {
            let [r, g, b] = rgb(c);
            self.canvas.set_fill_rgb(r, g, b).fill_nonzero_and_stroke();
        } else {
            self.canvas.stroke();
        }
    }

    pub fn cross(&mut self, (x, y): Point, color: u32, size: f32) {
        self.lines([(x - size, y - size), (x + size, y + size)], color, 1.5);
        self.lines([(x - size, y + size), (x + size, y - size)], color, 1.5);
    }

    pub fn dot(&mut self, (x, y): Point, color: u32, radius: f32) {
        let [r, g, b] = rgb(color);
        let a = radius * 0.5522848;
        self.canvas
            .set_fill_rgb(r, g, b)
            .move_to(x + radius, y)
            .cubic_to(x + radius, y + a, x + a, y + radius, x, y + radius)
            .cubic_to(x - a, y + radius, x - radius, y + a, x - radius, y)
            .cubic_to(x - radius, y - a, x - a, y - radius, x, y - radius)
            .cubic_to(x + a, y - radius, x + radius, y - a, x + radius, y)
            .fill_nonzero();
    }
}

pub type Bounds = (f32, f32, f32, f32);

#[derive(Clone, Copy)]
pub struct Axis {
    pub low: f64,
    pub high: f64,
}

impl Axis {
    pub fn range(values: impl IntoIterator<Item = f64>) -> Self {
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for x in values {
            if x.is_finite() {
                low = low.min(x);
                high = high.max(x);
            }
        }
        if !low.is_finite() {
            return Self { low: 0., high: 1. };
        }
        let pad = if low == high {
            low.abs().max(1.) * 0.4
        } else {
            (high - low) * 0.04
        };
        Self {
            low: low - pad,
            high: high + pad,
        }
    }

    pub(super) fn scale(self, x: f64) -> f32 {
        ((x - self.low) / (self.high - self.low)) as f32
    }

    pub(super) fn ticks(self) -> Vec<(f64, String)> {
        let ideal = (self.high - self.low) / 5.;
        let base = 10f64.powf(ideal.log10().floor());
        let ratio = ideal / base;
        let step = base
            * if ratio < 1.5 {
                1.
            } else if ratio < 3. {
                2.
            } else if ratio < 7. {
                5.
            } else {
                10.
            };
        let decimals = (-step.log10().floor()).clamp(0., 8.) as usize;
        let start = (self.low / step).ceil();
        (0..16)
            .map(|i| (start + i as f64) * step)
            .take_while(|&x| x <= self.high)
            .map(|x| (x, format!("{x:.decimals$}")))
            .collect()
    }
}

pub struct Frame {
    pub bounds: Bounds,
    pub horizontal: Axis,
    pub vertical: Axis,
}

impl Frame {
    // choose the nearest clear spot when the original position would clip or cover a curve
    pub fn label_position(&self, x: f32, y: f32, w: f32, occupied: &[Bounds]) -> Bounds {
        let (l, b, width, height) = self.bounds;
        let w = (w + 4.).min(width - 8.);
        let h = 29.;
        let mut best = (0., 0., w, h);
        let mut score = f32::INFINITY;
        for col in -8..=8 {
            let left = (x - w / 2. + col as f32 * 8.).clamp(l + 3., l + width - 3. - w);
            for row in -30..=30 {
                let bottom = (y - 36. + row as f32 * 6.).clamp(b + 3., b + height - 3. - h);
                let overlap = occupied
                    .iter()
                    .filter(|&&(a, b, c, d)| {
                        left < a + c && left + w > a && bottom < b + d && bottom + h > b
                    })
                    .count();
                let cost = overlap as f32 * 1e5
                    + (left + w / 2. - x).powi(2)
                    + (bottom + h / 2. - y).powi(2);
                if cost < score {
                    score = cost;
                    best = (left, bottom, w, h);
                }
            }
        }
        best
    }

    pub fn x(&self, value: f64) -> f32 {
        self.bounds.0 + self.bounds.2 * self.horizontal.scale(value)
    }
    pub fn y(&self, value: f64) -> f32 {
        self.bounds.1 + self.bounds.3 * self.vertical.scale(value)
    }
    pub fn point(&self, x: f64, y: f64) -> Point {
        (self.x(x), self.y(y))
    }

    pub fn axes(&self, page: &mut Page, title: &str, xlab: Option<&str>, ylab: &str, size: f32) {
        let (x, y, w, h) = self.bounds;
        page.rect(self.bounds, None);
        let style = Text::new(size);
        if let Some(label) = xlab {
            for (v, tick) in self.horizontal.ticks() {
                let tx = self.x(v);
                page.lines([(tx, y), (tx, y - 7.)], BLACK, 0.75);
                page.text((tx, y - 25.), &tick, style);
            }
            page.text((x + w * 0.5, y - 49.), label, Text::new(12.));
        }
        for (v, tick) in self.vertical.ticks() {
            let ty = self.y(v);
            page.lines([(x, ty), (x - 7., ty)], BLACK, 0.75);
            page.text((x - 17., ty), &tick, style.vertical());
        }
        page.text((x - 47., y + h * 0.5), ylab, Text::new(12.).vertical());
        if !title.is_empty() {
            page.text((x + w * 0.5, y + h + 24.), title, Text::new(14.).bold());
        }
    }
}
