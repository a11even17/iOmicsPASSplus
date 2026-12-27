use super::pdf::{Point, Text};
use crate::output::write_file;
use anyhow::{Result, anyhow, ensure};
use fontdue::Font;
use png::{BitDepth, ColorType, Compression, Encoder, PixelDimensions, Unit};
use std::path::Path;
use std::sync::OnceLock;

pub(crate) struct Bitmap {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

impl Bitmap {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            pixels: vec![255; width * height * 3],
        }
    }

    pub fn rect(&mut self, x: usize, y: usize, w: usize, h: usize, color: u32) {
        let right = (x + w).min(self.width);
        if right <= x {
            return;
        }
        let rgb = color.to_be_bytes();
        for row in y..(y + h).min(self.height) {
            let index = (row * self.width + x) * 3;
            for dst in self.pixels[index..index + 3 * (right - x)].chunks_exact_mut(3) {
                dst.copy_from_slice(&rgb[1..]);
            }
        }
    }

    pub fn line(&mut self, a: (usize, usize), b: (usize, usize), width: usize, color: u32) {
        self.rect(
            a.0.min(b.0),
            a.1.min(b.1),
            a.0.abs_diff(b.0) + width,
            a.1.abs_diff(b.1) + width,
            color,
        );
    }

    pub fn text(
        &mut self,
        point: (usize, usize),
        text: &str,
        size: f32,
        max_width: usize,
        centered: bool,
    ) -> Result<()> {
        let style = Text::new(size).bold();
        self.label(
            (point.0 as f32, point.1 as f32),
            text,
            if centered { style } else { style.left() },
            max_width as f32,
        )
    }

    pub(super) fn label(
        &mut self,
        point: Point,
        text: &str,
        style: Text,
        max_width: f32,
    ) -> Result<()> {
        static FONTS: [OnceLock<Font>; 2] = [OnceLock::new(), OnceLock::new()];
        let slot = &FONTS[style.bold as usize];
        if slot.get().is_none() {
            let bytes = if style.bold {
                dejavu::sans::bold()
            } else {
                dejavu::sans::regular()
            };
            let font = Font::from_bytes(bytes, Default::default()).map_err(|e| anyhow!(e))?;
            let _ = slot.set(font);
        }
        let font = slot.get().unwrap();
        let width: f32 = text
            .chars()
            .map(|ch| font.metrics(ch, style.size).advance_width)
            .sum();
        let factor = (max_width / width).min(1.);
        let mut x = -width * factor * style.align;
        for ch in text.chars() {
            let (metrics, coverage) = font.rasterize(ch, style.size * factor);
            let left = x.round() as isize + metrics.xmin as isize;
            let top = -metrics.ymin as isize - metrics.height as isize;
            for (i, alpha) in coverage.into_iter().enumerate() {
                if alpha == 0 {
                    continue;
                }
                let dx = left + (i % metrics.width) as isize;
                let dy = top + (i / metrics.width) as isize;
                let (dx, dy) = if style.vertical { (dy, -dx) } else { (dx, dy) };
                let px = (point.0.round() as isize + dx) as usize;
                let py = (point.1.round() as isize + dy) as usize;
                if px < self.width && py < self.height {
                    self.blend(px, py, style.color, alpha);
                }
            }
            x += metrics.advance_width;
        }
        Ok(())
    }

    fn blend(&mut self, x: usize, y: usize, color: u32, alpha: u8) {
        let index = 3 * (y * self.width + x);
        let alpha = u16::from(alpha);
        for (dst, &src) in self.pixels[index..index + 3]
            .iter_mut()
            .zip(&color.to_be_bytes()[1..])
        {
            *dst = ((u16::from(src) * alpha + u16::from(*dst) * (255 - alpha) + 127) / 255) as u8;
        }
    }

    pub(super) fn disc(&mut self, (cx, cy): Point, radius: f32, color: u32) {
        let r = radius + 0.5;
        for y in (cy - r) as usize..((cy + r).ceil() as usize).min(self.height) {
            for x in (cx - r) as usize..((cx + r).ceil() as usize).min(self.width) {
                let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
                self.blend(x, y, color, ((r - d) * 255.) as u8);
            }
        }
    }

    pub(super) fn stroke(&mut self, a: Point, b: Point, color: u32, width: f32, dashed: bool) {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let steps = dx.abs().max(dy.abs()).ceil().max(1.);
        let step = dx.hypot(dy) / steps;
        for i in 0..=steps as usize {
            if dashed && (i as f32 * step) % 24. >= 14. {
                continue;
            }
            let t = i as f32 / steps;
            self.disc((a.0 + dx * t, a.1 + dy * t), width * 0.5, color);
        }
    }

    pub(super) fn save_report(&self, path: &Path) -> Result<()> {
        let ext = path
            .extension()
            .unwrap_or_default()
            .to_string_lossy()
            .to_ascii_lowercase();
        if ext == "png" {
            return self.png(path, 7874);
        }
        ensure!(
            matches!(ext.as_str(), "jpg" | "jpeg"),
            "expected a .png, .jpg or .jpeg plot path"
        );
        write_file(path, |out| {
            let mut encoder = jpeg_encoder::Encoder::new(out, 95);
            encoder.set_density(jpeg_encoder::PixelDensity::dpi(200));
            encoder.encode(
                &self.pixels,
                self.width.try_into()?,
                self.height.try_into()?,
                jpeg_encoder::ColorType::Rgb,
            )?;
            Ok(())
        })
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        self.png(path, 11811)
    }

    fn png(&self, path: &Path, density: u32) -> Result<()> {
        write_file(path, |out| {
            let mut encoder = Encoder::new(out, self.width as u32, self.height as u32);
            encoder.set_depth(BitDepth::Eight);
            encoder.set_color(ColorType::Rgb);
            encoder.set_compression(Compression::Fast);
            encoder.set_pixel_dims(Some(PixelDimensions {
                xppu: density,
                yppu: density,
                unit: Unit::Meter,
            }));
            let mut writer = encoder.write_header()?;
            writer.write_image_data(&self.pixels)?;
            writer.finish()?;
            Ok(())
        })
    }
}
