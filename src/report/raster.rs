use crate::output::write_file;
use anyhow::{Result, anyhow};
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
        static FONT: OnceLock<Font> = OnceLock::new();
        if FONT.get().is_none() {
            let font = Font::from_bytes(dejavu::sans::bold(), Default::default())
                .map_err(|e| anyhow!(e))?;
            let _ = FONT.set(font);
        }
        let font = FONT.get().unwrap();
        let width: f32 = text
            .chars()
            .map(|ch| font.metrics(ch, size).advance_width)
            .sum();
        let factor = (max_width as f32 / width).min(1.);
        let mut x = point.0 as f32;
        if centered {
            x -= width * factor * 0.5;
        }
        for ch in text.chars() {
            let (metrics, coverage) = font.rasterize(ch, size * factor);
            let left = x.round() as isize + metrics.xmin as isize;
            let top = point.1 as isize - metrics.ymin as isize - metrics.height as isize;
            for (i, alpha) in coverage.into_iter().enumerate() {
                let px = (left + (i % metrics.width) as isize) as usize;
                let py = (top + (i / metrics.width) as isize) as usize;
                if px < self.width && py < self.height {
                    let index = 3 * (py * self.width + px);
                    self.pixels[index..index + 3].fill(255 - alpha);
                }
            }
            x += metrics.advance_width;
        }
        Ok(())
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        write_file(path, |out| {
            let mut encoder = Encoder::new(out, self.width as u32, self.height as u32);
            encoder.set_depth(BitDepth::Eight);
            encoder.set_color(ColorType::Rgb);
            encoder.set_compression(Compression::Fast);
            encoder.set_pixel_dims(Some(PixelDimensions {
                xppu: 11811,
                yppu: 11811,
                unit: Unit::Meter,
            }));
            let mut writer = encoder.write_header()?;
            writer.write_image_data(&self.pixels)?;
            writer.finish()?;
            Ok(())
        })
    }
}
