// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for generating unlimited, exactly
// labelled training imagery for recognition models for its clients. If your
// team needs expertise in synthetic data for computer vision then you can
// procure our services by sending an email to info@swedishembedded.com.

//! Procedural number plates: a plate face drawn flat at a fixed resolution
//! from a [`Layout`], with its transcription known exactly because it is the
//! input, never read back from pixels.
//!
//! Two Brazilian layouts: the grey plate of 1990-2018 (`LLL-NNNN` in black on
//! grey, a city strip above) and the Mercosur plate (`LLLNLNN` on white under
//! a blue `BRASIL` band). Glyph shapes come from the openly licensed condensed
//! fonts under `assets/fonts/`; everything else (colours, wear, screws,
//! spacing, separators) is drawn from the sample's own random stream.

use ab_glyph::{Font, FontVec, PxScale, ScaleFont};
use image::RgbImage;

use super::rng::Rng;

/// Plate face width and height in pixels (the 400 x 130 mm plate at 1 px/mm).
pub const FACE_W: u32 = 400;
pub const FACE_H: u32 = 130;

/// The plate designs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Grey plate, black `LLL-NNNN`, city strip on top.
    BrGrey,
    /// White Mercosur plate, black `LLLNLNN`, blue band on top.
    BrMercosur,
}

impl Layout {
    pub fn parse(name: &str) -> Result<Layout, String> {
        match name {
            "br-grey" => Ok(Layout::BrGrey),
            "br-mercosur" => Ok(Layout::BrMercosur),
            other => Err(format!(
                "unknown plate layout {other:?} (expected br-grey|br-mercosur)"
            )),
        }
    }

    /// A random transcription in this layout's grammar.
    /// A random transcription in this layout's grammar, each character drawn by
    /// its weight in `weights` (1 when not listed): a curriculum oversamples
    /// the characters a model confuses.
    pub fn random_text(
        self,
        rng: &mut Rng,
        weights: &std::collections::BTreeMap<char, f64>,
    ) -> String {
        let pick = |r: &mut Rng, chars: &[u8]| -> char {
            let w = |c: u8| weights.get(&(c as char)).copied().unwrap_or(1.0).max(0.0);
            let total: f64 = chars.iter().map(|&c| w(c)).sum();
            let mut x = r.uniform(0.0, total.max(f64::MIN_POSITIVE));
            for &c in chars {
                if x < w(c) {
                    return c as char;
                }
                x -= w(c);
            }
            chars[chars.len() - 1] as char
        };
        const LETTERS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";
        const DIGITS: &[u8] = b"0123456789";
        let letter = |r: &mut Rng| pick(r, LETTERS);
        let digit = |r: &mut Rng| pick(r, DIGITS);
        let mut s = String::new();
        for _ in 0..3 {
            s.push(letter(rng));
        }
        match self {
            Layout::BrGrey => (0..4).for_each(|_| s.push(digit(rng))),
            Layout::BrMercosur => {
                s.push(digit(rng));
                s.push(letter(rng));
                s.push(digit(rng));
                s.push(digit(rng));
            }
        }
        s
    }
}

/// The fonts plates are drawn in, each with its draw weight.
pub struct Fonts(Vec<(FontVec, f64)>);

impl Fonts {
    pub fn load(dir: &std::path::Path) -> Result<Fonts, String> {
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "ttf" || x == "otf"))
            .collect();
        paths.sort();
        // `fonts.json` may weigh fonts by file name (a font not listed weighs 1).
        let weights: serde_json::Map<String, serde_json::Value> =
            match std::fs::read(dir.join("fonts.json")) {
                Ok(bytes) => serde_json::from_slice(&bytes)
                    .map_err(|e| format!("{}: {e}", dir.join("fonts.json").display()))?,
                Err(_) => serde_json::Map::new(),
            };
        let fonts: Vec<(FontVec, f64)> = paths
            .iter()
            .map(|p| {
                let font = std::fs::read(p).map_err(|e| e.to_string()).and_then(|b| {
                    FontVec::try_from_vec(b).map_err(|e| format!("{}: {e}", p.display()))
                })?;
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
                let weight = weights
                    .get(name)
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or(1.0);
                if !(weight > 0.0 && weight.is_finite()) {
                    return Err(format!(
                        "fonts.json: {name} has weight {weight}; weights are positive"
                    ));
                }
                Ok((font, weight))
            })
            .collect::<Result<_, _>>()?;
        if fonts.is_empty() {
            return Err(format!("{} holds no .ttf or .otf font", dir.display()));
        }
        Ok(Fonts(fonts))
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// A font drawn by weight.
    fn pick(&self, rng: &mut Rng) -> &FontVec {
        let total: f64 = self.0.iter().map(|f| f.1).sum();
        let mut x = rng.uniform(0.0, total);
        for (font, w) in &self.0 {
            if x < *w {
                return font;
            }
            x -= w;
        }
        &self.0[self.0.len() - 1].0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

const CITIES: &[&str] = &[
    "SP - SAO PAULO",
    "RJ - RIO DE JANEIRO",
    "MG - BELO HORIZONTE",
    "BA - SALVADOR",
    "PR - CURITIBA",
    "RS - PORTO ALEGRE",
    "SC - FLORIANOPOLIS",
    "GO - GOIANIA",
    "PE - RECIFE",
    "CE - FORTALEZA",
    "DF - BRASILIA",
    "ES - VITORIA",
    "SP - CAMPINAS",
    "MG - UBERLANDIA",
    "PR - LONDRINA",
];

fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn put(img: &mut RgbImage, x: i64, y: i64, c: [f32; 3], alpha: f32) {
    if x < 0 || y < 0 || x >= img.width() as i64 || y >= img.height() as i64 || alpha <= 0.0 {
        return;
    }
    let p = img.get_pixel_mut(x as u32, y as u32);
    for k in 0..3 {
        p.0[k] = (p.0[k] as f32 * (1.0 - alpha) + c[k] * 255.0 * alpha)
            .round()
            .clamp(0.0, 255.0) as u8;
    }
}

fn fill_rect(img: &mut RgbImage, x0: i64, y0: i64, x1: i64, y1: i64, c: [f32; 3]) {
    for y in y0..y1 {
        for x in x0..x1 {
            put(img, x, y, c, 1.0);
        }
    }
}

/// Draw `text` so that its ink fills the box `(x0, y0)`-`(x1, y1)` horizontally
/// (characters spaced evenly, a `gap` between them) and vertically (glyph cap
/// height = box height). `bold` thickens strokes by that many pixels.
#[allow(clippy::too_many_arguments)]
fn draw_line(
    img: &mut RgbImage,
    font: &FontVec,
    text: &str,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    color: [f32; 3],
    bold: f32,
) {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return;
    }
    let h = y1 - y0;
    // Scale so a capital's height is the box height.
    let probe = font.as_scaled(PxScale::from(100.0));
    let cap = probe
        .outline_glyph(probe.scaled_glyph('H'))
        .map(|g| g.px_bounds().height())
        .unwrap_or(70.0)
        .max(1.0);
    let scale = PxScale::from(100.0 * h / cap);
    let sf = font.as_scaled(scale);
    // Natural advance widths, then a horizontal stretch so the line spans the box.
    let widths: Vec<f32> = chars
        .iter()
        .map(|&c| sf.h_advance(sf.glyph_id(c)))
        .collect();
    let natural: f32 = widths.iter().sum();
    let stretch = (x1 - x0) / natural.max(1.0);
    let mut x = x0;
    for (i, &c) in chars.iter().enumerate() {
        let mut g = sf.scaled_glyph(c);
        g.position = ab_glyph::point(0.0, 0.0);
        if let Some(outline) = sf.outline_glyph(g) {
            let b = outline.px_bounds();
            let cell = widths[i] * stretch;
            let gw = b.width() * stretch;
            let ox = x + (cell - gw) / 2.0;
            let r = bold.ceil() as i64;
            outline.draw(|gx, gy, cov| {
                let px = ox + gx as f32 * stretch;
                // Outline pixels are relative to the glyph's bounds; capitals sit on the baseline at y1.
                let py = y1 + b.min.y + gy as f32;
                let a = cov.clamp(0.0, 1.0);
                for dy in -r..=r {
                    for dx in -r..=r {
                        if (dx * dx + dy * dy) as f32 <= bold * bold + 0.01 {
                            // Cover the stretched span of this source pixel.
                            let span = stretch.ceil() as i64;
                            for s in 0..span.max(1) {
                                put(img, (px + s as f32) as i64 + dx, py as i64 + dy, color, a);
                            }
                        }
                    }
                }
            });
        }
        x += widths[i] * stretch;
    }
}

/// A rendered plate face and what it says.
pub struct Face {
    pub image: RgbImage,
    pub text: String,
}

/// Draw a plate of `layout` reading `text`.
pub fn render(layout: Layout, text: &str, fonts: &Fonts, rng: &mut Rng) -> Face {
    let font = fonts.pick(rng);
    let (w, h) = (FACE_W as i64, FACE_H as i64);
    let wear = rng.uniform(0.0, 0.25);
    let (bg, ink, band) = match layout {
        Layout::BrGrey => {
            let g = rng.uniform(0.62, 0.86);
            (
                [g, g, g * rng.uniform(0.96, 1.03)],
                [0.06, 0.06, 0.07],
                None,
            )
        }
        Layout::BrMercosur => (
            [0.95, 0.95, 0.94],
            [0.05, 0.05, 0.06],
            Some([0.05, 0.2, 0.55]),
        ),
    };
    let mut img = RgbImage::new(FACE_W, FACE_H);
    // Face with a soft vertical light gradient and wear.
    let (top, bottom) = (rng.uniform(0.9, 1.08) as f32, rng.uniform(0.82, 1.0) as f32);
    for y in 0..h {
        let t = y as f32 / h as f32;
        let k = top + (bottom - top) * t;
        for x in 0..w {
            let n = (rng.uniform(-1.0, 1.0) * wear * 0.08) as f32;
            let c = [
                (bg[0] as f32 * k + n).clamp(0.0, 1.0),
                (bg[1] as f32 * k + n).clamp(0.0, 1.0),
                (bg[2] as f32 * k + n).clamp(0.0, 1.0),
            ];
            put(&mut img, x, y, c, 1.0);
        }
    }
    // Border.
    let bw = rng.below(5) as i64 + 2;
    let border = mix(
        [ink[0] as f32, ink[1] as f32, ink[2] as f32],
        [0.5, 0.5, 0.5],
        rng.uniform(0.0, 0.6) as f32,
    );
    fill_rect(&mut img, 0, 0, w, bw, border);
    fill_rect(&mut img, 0, h - bw, w, h, border);
    fill_rect(&mut img, 0, 0, bw, h, border);
    fill_rect(&mut img, w - bw, 0, w, h, border);
    let ink = [ink[0] as f32, ink[1] as f32, ink[2] as f32];
    let bold = rng.uniform(0.0, 2.0) as f32;
    let (text_top, text_bottom) = match (layout, band) {
        (Layout::BrMercosur, Some(blue)) => {
            let bh = (h as f64 * rng.uniform(0.2, 0.26)) as i64;
            fill_rect(
                &mut img,
                bw,
                bw,
                w - bw,
                bw + bh,
                [blue[0] as f32, blue[1] as f32, blue[2] as f32],
            );
            draw_line(
                &mut img,
                font,
                "BRASIL",
                150.0,
                bw as f32 + bh as f32 * 0.2,
                250.0,
                bw as f32 + bh as f32 * 0.8,
                [0.97, 0.97, 0.97],
                0.0,
            );
            (
                (bw + bh) as f32 + rng.uniform(8.0, 14.0) as f32,
                h as f32 - rng.uniform(10.0, 18.0) as f32,
            )
        }
        _ => {
            // City strip.
            let city = CITIES[rng.below(CITIES.len() as u64) as usize];
            let strip = rng.uniform(16.0, 24.0) as f32;
            let half = city.len() as f32 * strip * 0.33;
            draw_line(
                &mut img,
                font,
                city,
                200.0 - half,
                bw as f32 + 5.0,
                200.0 + half,
                bw as f32 + 5.0 + strip,
                ink,
                0.0,
            );
            (
                bw as f32 + strip + rng.uniform(9.0, 15.0) as f32,
                h as f32 - rng.uniform(9.0, 16.0) as f32,
            )
        }
    };
    // The characters, with the grey plate's separator between letters and digits.
    let margin = rng.uniform(12.0, 26.0) as f32;
    let shown = match layout {
        Layout::BrGrey => {
            let sep = ["-", "·", " "][rng.below(3) as usize];
            format!("{}{sep}{}", &text[..3], &text[3..])
        }
        Layout::BrMercosur => text.to_string(),
    };
    draw_line(
        &mut img,
        font,
        &shown,
        margin,
        text_top,
        w as f32 - margin,
        text_bottom,
        ink,
        bold,
    );
    // Screws.
    if rng.below(2) == 0 {
        for sx in [w / 4, 3 * w / 4] {
            let r = 5;
            for dy in -r..=r {
                for dx in -r..=r {
                    if dx * dx + dy * dy <= r * r {
                        put(&mut img, sx + dx, bw + 10 + dy, [0.55, 0.55, 0.5], 0.9);
                    }
                }
            }
        }
    }
    // Dirt spots.
    for _ in 0..(rng.below(12) as f64 * wear * 4.0) as u32 {
        let (cx, cy, r) = (
            rng.below(FACE_W as u64) as i64,
            rng.below(FACE_H as u64) as i64,
            rng.below(4) as i64 + 1,
        );
        let dark = rng.uniform(0.2, 0.5) as f32;
        for dy in -r..=r {
            for dx in -r..=r {
                put(
                    &mut img,
                    cx + dx,
                    cy + dy,
                    [dark, dark * 0.95, dark * 0.9],
                    0.5,
                );
            }
        }
    }
    Face {
        image: img,
        text: text.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_texts_follow_each_layouts_grammar() {
        let mut rng = Rng::new(1);
        let none = std::collections::BTreeMap::new();
        for _ in 0..50 {
            let g = Layout::BrGrey.random_text(&mut rng, &none);
            assert!(
                g.len() == 7
                    && g[..3].chars().all(|c| c.is_ascii_uppercase())
                    && g[3..].chars().all(|c| c.is_ascii_digit()),
                "{g}"
            );
            let m: Vec<char> = Layout::BrMercosur
                .random_text(&mut rng, &none)
                .chars()
                .collect();
            assert!(
                m[3].is_ascii_digit() && m[4].is_ascii_uppercase() && m[5].is_ascii_digit(),
                "{m:?}"
            );
        }
    }
}
