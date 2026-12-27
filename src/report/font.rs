use anyhow::{Context, Result};
use pdf_writer::types::{CidFontType, FontFlags, SystemInfo, UnicodeCmap};
use pdf_writer::{Finish, Name, Pdf, Rect, Ref, Str};
use std::collections::BTreeMap;
use std::sync::OnceLock;
use subsetter::GlyphRemapper;
use ttf_parser::{Face, GlyphId};

fn bytes(bold: bool) -> &'static [u8] {
    if bold {
        dejavu::sans::bold()
    } else {
        dejavu::sans::regular()
    }
}

fn face(bold: bool) -> &'static Face<'static> {
    static FACES: [OnceLock<Face<'static>>; 2] = [OnceLock::new(), OnceLock::new()];
    FACES[bold as usize].get_or_init(|| Face::parse(bytes(bold), 0).expect("bundled dejavu sans"))
}

pub(super) fn width(text: &str, bold: bool, size: f32) -> f32 {
    let font = face(bold);
    let units: f32 = text
        .chars()
        .map(|ch| {
            let id = font.glyph_index(ch).unwrap_or(GlyphId(0));
            font.glyph_hor_advance(id).unwrap_or(0) as f32
        })
        .sum();
    units * size / font.units_per_em() as f32
}

// keep helvetica for ascii and only embed the glyphs used by other labels
#[derive(Default)]
pub(super) struct Subset {
    ids: GlyphRemapper,
    chars: BTreeMap<u16, char>,
}

impl Subset {
    pub fn encode(&mut self, text: &str, bold: bool) -> Vec<u8> {
        let font = face(bold);
        let mut encoded = Vec::with_capacity(2 * text.len());
        for ch in text.chars() {
            let id = font.glyph_index(ch).unwrap_or(GlyphId(0));
            let code = self.ids.remap(id.0);
            self.chars.insert(code, ch);
            encoded.extend_from_slice(&code.to_be_bytes());
        }
        encoded
    }

    pub fn used(&self) -> bool {
        !self.chars.is_empty()
    }

    pub fn embed(self, pdf: &mut Pdf, mut id: Ref, bold: bool) -> Result<()> {
        let font = face(bold);
        let name = Name(if bold {
            b"IOMICB+DejaVuSans-Bold"
        } else {
            b"IOMICR+DejaVuSans"
        });
        let info = SystemInfo {
            registry: Str(b"Adobe"),
            ordering: Str(b"Identity"),
            supplement: 0,
        };
        let [base, descendant, descriptor, file, unicode] = std::array::from_fn(|_| id.bump());
        pdf.type0_font(base)
            .base_font(name)
            .encoding_predefined(Name(b"Identity-H"))
            .descendant_font(descendant)
            .to_unicode(unicode);
        let ratio = 1000. / font.units_per_em() as f32;
        let mut cid = pdf.cid_font(descendant);
        cid.subtype(CidFontType::Type2)
            .base_font(name)
            .system_info(info)
            .font_descriptor(descriptor)
            .cid_to_gid_map_predefined(Name(b"Identity"));
        cid.widths().consecutive(
            0,
            self.ids
                .remapped_gids()
                .map(|id| font.glyph_hor_advance(GlyphId(id)).unwrap_or(0) as f32 * ratio),
        );
        cid.finish();
        let bounds = font.global_bounding_box();
        let rect = Rect::new(
            bounds.x_min as f32 * ratio,
            bounds.y_min as f32 * ratio,
            bounds.x_max as f32 * ratio,
            bounds.y_max as f32 * ratio,
        );
        pdf.font_descriptor(descriptor)
            .name(name)
            .flags(FontFlags::SYMBOLIC)
            .bbox(rect)
            .italic_angle(0.)
            .ascent(font.ascender() as f32 * ratio)
            .descent(font.descender() as f32 * ratio)
            .cap_height(font.capital_height().unwrap_or(font.ascender()) as f32 * ratio)
            .stem_v(if bold { 140. } else { 80. })
            .font_file2(file);
        let data =
            subsetter::subset(bytes(bold), 0, &self.ids).context("embedding report labels")?;
        pdf.stream(file, &data)
            .pair(Name(b"Length1"), data.len() as i32);
        let mut cmap = UnicodeCmap::<u16>::new(Name(b"iOmicsPASS-UCS"), info);
        for (glyph, ch) in self.chars {
            cmap.pair(glyph, ch);
        }
        pdf.cmap(unicode, &cmap.finish());
        Ok(())
    }
}
