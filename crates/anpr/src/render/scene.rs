// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for generating unlimited, exactly
// labelled training imagery for detection and recognition models for its
// clients. If your team needs expertise in synthetic data for computer vision
// then you can procure our services by sending an email to
// info@swedishembedded.com.

//! Scenes: a plate face (procedural, or a real crop with its known text)
//! projected through a random perspective onto a background, then degraded
//! like a camera would. The four projected corners are the plate's quad; its
//! enclosing box and its text complete the annotation. Nothing is read back
//! from pixels: every label is the generator's own input.

use std::path::PathBuf;

use image::{Rgb, RgbImage};

use super::plate::{self, Fonts, Layout};
use super::rng::Rng;

/// The distributions a run draws from.
#[derive(Clone, Debug)]
pub struct SceneOptions {
    /// Tight crops around the plate (recognition) instead of whole scenes (detection).
    pub tight: bool,
    /// Scene canvas width range in pixels (scenes); the height follows a 4:3 to 16:9 aspect.
    pub canvas: (u32, u32),
    /// Plate width as a fraction of the canvas width (scenes).
    pub plate_frac: (f64, f64),
    /// Plate width in pixels (tight crops).
    pub plate_px: (f64, f64),
    /// Largest rotation, degrees.
    pub rotate_deg: f64,
    /// Largest corner displacement for perspective, as a fraction of the plate height.
    pub tilt: f64,
    /// Fraction of plates that are real crops rather than procedural faces (when crops are given).
    pub real_fraction: f64,
    /// Fraction of procedural plates in the Mercosur layout.
    pub mercosur_fraction: f64,
    /// Fraction of scenes with no plate at all (detection negatives).
    pub negative_fraction: f64,
    /// Draw weights of procedural plate characters (1 when not listed).
    pub char_weights: std::collections::BTreeMap<char, f64>,
    /// Fraction of scenes made on a host photograph (when hosts are given).
    pub host_fraction: f64,
    /// JPEG quality range.
    pub jpeg: (u8, u8),
    /// Largest Gaussian-ish blur radius in pixels (box blur, applied twice).
    pub blur: f64,
    /// Largest noise standard deviation (0-1 scale).
    pub noise: f64,
}

impl SceneOptions {
    pub fn scenes() -> SceneOptions {
        SceneOptions {
            tight: false,
            canvas: (640, 1280),
            plate_frac: (0.08, 0.4),
            plate_px: (60.0, 320.0),
            rotate_deg: 8.0,
            tilt: 0.25,
            real_fraction: 0.5,
            mercosur_fraction: 0.2,
            negative_fraction: 0.05,
            jpeg: (55, 95),
            blur: 2.0,
            noise: 0.04,
            char_weights: std::collections::BTreeMap::new(),
            host_fraction: 0.5,
        }
    }

    pub fn lines() -> SceneOptions {
        SceneOptions {
            tight: true,
            negative_fraction: 0.0,
            ..SceneOptions::scenes()
        }
    }
}

/// What scenes are made from.
pub struct Sources {
    pub fonts: Fonts,
    /// Background photographs (any size, any content without readable plates).
    pub backgrounds: Vec<PathBuf>,
    /// Real plate crops and their texts.
    pub crops: Vec<(PathBuf, String)>,
    /// Real photographs with their plates' boxes: a rendered plate is drawn
    /// over each, so the scene keeps the real car around a plate of known text.
    pub hosts: Vec<(PathBuf, Vec<[f32; 4]>)>,
}

/// One generated scene.
pub struct Scene {
    pub image: RgbImage,
    /// `(quad, text)` per plate, the quad clockwise from top-left.
    pub plates: Vec<([[f32; 2]; 4], String)>,
}

/// The projective map taking `from[i]` to `to[i]`.
fn homography(from: &[[f64; 2]; 4], to: &[[f64; 2]; 4]) -> Option<[f64; 9]> {
    let mut a = [[0.0f64; 9]; 8];
    for i in 0..4 {
        let ([x, y], [u, v]) = (from[i], to[i]);
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }
    for col in 0..8 {
        let pivot = (col..8).max_by(|&p, &q| a[p][col].abs().total_cmp(&a[q][col].abs()))?;
        if a[pivot][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, pivot);
        let d = a[col][col];
        for v in &mut a[col][col..] {
            *v /= d;
        }
        for row in 0..8 {
            if row != col {
                let f = a[row][col];
                let pivot_row = a[col];
                for (v, p) in a[row][col..].iter_mut().zip(&pivot_row[col..]) {
                    *v -= f * p;
                }
            }
        }
    }
    Some([
        a[0][8], a[1][8], a[2][8], a[3][8], a[4][8], a[5][8], a[6][8], a[7][8], 1.0,
    ])
}

fn apply(h: &[f64; 9], x: f64, y: f64) -> (f64, f64) {
    let w = h[6] * x + h[7] * y + h[8];
    (
        (h[0] * x + h[1] * y + h[2]) / w,
        (h[3] * x + h[4] * y + h[5]) / w,
    )
}

fn sample(img: &RgbImage, x: f64, y: f64) -> Option<[f32; 3]> {
    let (w, h) = (img.width() as f64, img.height() as f64);
    let (fx, fy) = (x - 0.5, y - 0.5);
    if fx < -0.5 || fy < -0.5 || fx > w - 0.5 || fy > h - 0.5 {
        return None;
    }
    let (x0, y0) = (fx.floor().max(0.0), fy.floor().max(0.0));
    let (ax, ay) = (
        (fx - x0).clamp(0.0, 1.0) as f32,
        (fy - y0).clamp(0.0, 1.0) as f32,
    );
    let (xa, ya) = (x0 as u32, y0 as u32);
    let (xb, yb) = (
        (xa + 1).min(img.width() - 1),
        (ya + 1).min(img.height() - 1),
    );
    let p = |x: u32, y: u32| img.get_pixel(x, y).0;
    let mut out = [0.0f32; 3];
    for (k, o) in out.iter_mut().enumerate() {
        let top = p(xa, ya)[k] as f32 * (1.0 - ax) + p(xb, ya)[k] as f32 * ax;
        let bot = p(xa, yb)[k] as f32 * (1.0 - ax) + p(xb, yb)[k] as f32 * ax;
        *o = top * (1.0 - ay) + bot * ay;
    }
    Some(out)
}

/// A background of `w x h`: a random crop of a photograph, or clutter when there are none.
fn background(sources: &Sources, w: u32, h: u32, rng: &mut Rng) -> Result<RgbImage, String> {
    if !sources.backgrounds.is_empty() {
        let path = &sources.backgrounds[rng.below(sources.backgrounds.len() as u64) as usize];
        let src = image::open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .to_rgb8();
        let scale = (w as f64 / src.width() as f64).max(h as f64 / src.height() as f64)
            * rng.uniform(1.0, 1.6);
        let (cw, ch) = (w as f64 / scale, h as f64 / scale);
        let (x0, y0) = (
            rng.uniform(0.0, (src.width() as f64 - cw).max(0.0)),
            rng.uniform(0.0, (src.height() as f64 - ch).max(0.0)),
        );
        let mut out = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let c = sample(
                    &src,
                    x0 + (x as f64 + 0.5) / scale,
                    y0 + (y as f64 + 0.5) / scale,
                )
                .unwrap_or([0.0; 3]);
                out.put_pixel(x, y, Rgb(c.map(|v| v.round().clamp(0.0, 255.0) as u8)));
            }
        }
        return Ok(out);
    }
    let base = [
        rng.uniform(30.0, 220.0),
        rng.uniform(30.0, 220.0),
        rng.uniform(30.0, 220.0),
    ];
    let mut out = RgbImage::from_fn(w, h, |x, y| {
        let t = (x + y) as f64 / (w + h) as f64;
        Rgb(base.map(|b| (b * (0.7 + 0.6 * t)).clamp(0.0, 255.0) as u8))
    });
    for _ in 0..rng.below(20) {
        let (x0, y0) = (rng.below(w as u64) as u32, rng.below(h as u64) as u32);
        let (rw, rh) = (
            rng.below(w as u64 / 3 + 1) as u32 + 4,
            rng.below(h as u64 / 3 + 1) as u32 + 4,
        );
        let c = Rgb([
            rng.below(256) as u8,
            rng.below(256) as u8,
            rng.below(256) as u8,
        ]);
        for y in y0..(y0 + rh).min(h) {
            for x in x0..(x0 + rw).min(w) {
                out.put_pixel(x, y, c);
            }
        }
    }
    Ok(out)
}

/// A plate face and its text: a real crop or a procedural plate.
fn face(
    sources: &Sources,
    opts: &SceneOptions,
    rng: &mut Rng,
) -> Result<(RgbImage, String), String> {
    if !sources.crops.is_empty() && rng.uniform(0.0, 1.0) < opts.real_fraction {
        let (path, text) = &sources.crops[rng.below(sources.crops.len() as u64) as usize];
        let img = image::open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .to_rgb8();
        return Ok((img, text.clone()));
    }
    let layout = if rng.uniform(0.0, 1.0) < opts.mercosur_fraction {
        Layout::BrMercosur
    } else {
        Layout::BrGrey
    };
    let text = layout.random_text(rng, &opts.char_weights);
    let f = plate::render(layout, &text, &sources.fonts, rng);
    Ok((f.image, f.text))
}

fn box_blur(img: &mut RgbImage, r: i64) {
    if r <= 0 {
        return;
    }
    let (w, h) = (img.width() as i64, img.height() as i64);
    for pass in 0..2 {
        let src = img.clone();
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0u32; 3];
                for d in -r..=r {
                    let (xx, yy) = if pass == 0 {
                        ((x + d).clamp(0, w - 1), y)
                    } else {
                        (x, (y + d).clamp(0, h - 1))
                    };
                    let p = src.get_pixel(xx as u32, yy as u32).0;
                    for k in 0..3 {
                        acc[k] += p[k] as u32;
                    }
                }
                img.put_pixel(
                    x as u32,
                    y as u32,
                    Rgb(acc.map(|v| (v / (2 * r as u32 + 1)) as u8)),
                );
            }
        }
    }
}

/// Draw `face` into `img` through the projective map that takes its corners to
/// `quad` (clockwise from top-left), with a dark holder rim around it.
fn paste(img: &mut RgbImage, face: &RgbImage, quad: &[[f64; 2]; 4], rng: &mut Rng) -> Result<(), String> {
    let (cw, ch) = img.dimensions();
    let (fw, fh) = (face.width() as f64, face.height() as f64);
    let src = [[0.0, 0.0], [fw, 0.0], [fw, fh], [0.0, fh]];
    let to_face = homography(quad, &src).ok_or("degenerate plate placement")?;
    let (bx0, by0, bx1, by1) = quad.iter().fold((f64::MAX, f64::MAX, f64::MIN, f64::MIN), |a, p| (a.0.min(p[0]), a.1.min(p[1]), a.2.max(p[0]), a.3.max(p[1])));
    let rim = rng.uniform(0.0, 0.08) * fw;
    let shade = rng.uniform(0.5, 1.1) as f32;
    for y in (by0 - 4.0).max(0.0) as u32..((by1 + 4.0).max(0.0) as u32).min(ch) {
        for x in (bx0 - 4.0).max(0.0) as u32..((bx1 + 4.0).max(0.0) as u32).min(cw) {
            let (u, v) = apply(&to_face, x as f64 + 0.5, y as f64 + 0.5);
            if u >= 0.0 && v >= 0.0 && u < fw && v < fh {
                if let Some(p) = sample(face, u, v) {
                    img.put_pixel(x, y, Rgb(p.map(|q| (q * shade).round().clamp(0.0, 255.0) as u8)));
                }
            } else if u >= -rim && v >= -rim && u < fw + rim && v < fh + rim {
                img.put_pixel(x, y, Rgb([20, 20, 22]));
            }
        }
    }
    Ok(())
}

/// A camera's global exposure, noise and blur (`blur_scale` scales the blur radius).
fn camera(img: &mut RgbImage, opts: &SceneOptions, blur_scale: f64, rng: &mut Rng) {
    // Camera: global exposure, blur, noise.
    let gain = rng.uniform(0.6, 1.3) as f32;
    let bias = rng.uniform(-25.0, 25.0) as f32;
    let sigma = (rng.uniform(0.0, opts.noise) * 255.0) as f32;
    for p in img.pixels_mut() {
        for v in p.0.iter_mut() {
            let n = sigma * rng.gaussian() as f32;
            *v = (*v as f32 * gain + bias + n).round().clamp(0.0, 255.0) as u8;
        }
    }
    let r = (rng.uniform(0.0, opts.blur) * blur_scale).round() as i64;
    box_blur(img, r);
}

/// A scene on a host photograph: each of its plates covered by a rendered one
/// (its box's corners moved by up to 3% of the box), then the camera.
fn compose_on_host(sources: &Sources, opts: &SceneOptions, rng: &mut Rng) -> Result<Scene, String> {
    let (path, boxes) = &sources.hosts[rng.below(sources.hosts.len() as u64) as usize];
    let mut img = image::open(path).map_err(|e| format!("{}: {e}", path.display()))?.to_rgb8();
    let mut plates = Vec::new();
    for b in boxes {
        let [x, y, w, h] = b.map(f64::from);
        let jitter = |rng: &mut Rng, v: f64| v + rng.uniform(-0.03, 0.03) * w.max(h);
        let quad = [[jitter(rng, x), jitter(rng, y)], [jitter(rng, x + w), jitter(rng, y)], [jitter(rng, x + w), jitter(rng, y + h)], [jitter(rng, x), jitter(rng, y + h)]];
        let (face_img, text) = face(sources, opts, rng)?;
        paste(&mut img, &face_img, &quad, rng)?;
        plates.push((quad.map(|p| [p[0] as f32, p[1] as f32]), text));
    }
    camera(&mut img, opts, 1.0, rng);
    Ok(Scene { image: img, plates })
}

/// Generate one scene from `rng`.
pub fn compose(sources: &Sources, opts: &SceneOptions, rng: &mut Rng) -> Result<Scene, String> {
    if !opts.tight && !sources.hosts.is_empty() && rng.uniform(0.0, 1.0) < opts.host_fraction {
        return compose_on_host(sources, opts, rng);
    }
    let (face_img, text) = face(sources, opts, rng)?;
    let aspect = face_img.height() as f64 / face_img.width() as f64;
    let (cw, ch, pw) = if opts.tight {
        let pw = rng.uniform(opts.plate_px.0, opts.plate_px.1);
        let m = rng.uniform(1.15, 1.8);
        (
            (pw * m).round() as u32,
            (pw * aspect * m * rng.uniform(1.0, 1.6)).round().max(8.0) as u32,
            pw,
        )
    } else {
        let cw = rng
            .uniform(opts.canvas.0 as f64, opts.canvas.1 as f64)
            .round() as u32;
        let ch = (cw as f64 * rng.uniform(0.5625, 0.75)).round() as u32;
        (
            cw,
            ch,
            cw as f64 * rng.uniform(opts.plate_frac.0, opts.plate_frac.1),
        )
    };
    let mut img = background(sources, cw, ch, rng)?;
    let mut plates = Vec::new();
    let negative = !opts.tight && rng.uniform(0.0, 1.0) < opts.negative_fraction;
    if !negative {
        let ph = pw * aspect;
        let (cx, cy) = if opts.tight {
            (
                cw as f64 / 2.0 + rng.uniform(-0.05, 0.05) * pw,
                ch as f64 / 2.0 + rng.uniform(-0.1, 0.1) * ph,
            )
        } else {
            (
                rng.uniform(pw * 0.55, (cw as f64 - pw * 0.55).max(pw * 0.55 + 1.0)),
                rng.uniform(ph * 0.6, (ch as f64 - ph * 0.6).max(ph * 0.6 + 1.0)),
            )
        };
        let th = rng.uniform(-opts.rotate_deg, opts.rotate_deg).to_radians();
        let (c, s) = (th.cos(), th.sin());
        let mut quad = [[0.0f64; 2]; 4];
        for (i, (dx, dy)) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
            .into_iter()
            .enumerate()
        {
            let (x, y) = (dx * pw, dy * ph);
            quad[i] = [
                cx + x * c - y * s + rng.gaussian() * opts.tilt * ph * 0.4,
                cy + x * s + y * c + rng.gaussian() * opts.tilt * ph * 0.4,
            ];
        }
        paste(&mut img, &face_img, &quad, rng)?;
        plates.push((quad.map(|p| [p[0] as f32, p[1] as f32]), text));
    }
    camera(&mut img, opts, if opts.tight { pw / 200.0 } else { 1.0 }, rng);
    Ok(Scene { image: img, plates })
}

/// Clip `quad`'s enclosing box to a `w x h` image: `[x, y, w, h]`, or `None` if
/// less than half of it is inside.
pub fn visible_box(quad: &[[f32; 2]; 4], w: u32, h: u32) -> Option<[f32; 4]> {
    let (x0, y0, x1, y1) = quad
        .iter()
        .fold((f32::MAX, f32::MAX, f32::MIN, f32::MIN), |a, p| {
            (a.0.min(p[0]), a.1.min(p[1]), a.2.max(p[0]), a.3.max(p[1]))
        });
    let (cx0, cy0, cx1, cy1) = (x0.max(0.0), y0.max(0.0), x1.min(w as f32), y1.min(h as f32));
    let inside = (cx1 - cx0).max(0.0) * (cy1 - cy0).max(0.0);
    (inside >= 0.5 * (x1 - x0) * (y1 - y0) && cx1 > cx0 && cy1 > cy0).then_some([
        cx0,
        cy0,
        cx1 - cx0,
        cy1 - cy0,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn homography_maps_corners_and_visible_box_clips() {
        let from = [[0.0, 0.0], [10.0, 0.0], [10.0, 5.0], [0.0, 5.0]];
        let to = [[3.0, 2.0], [20.0, 4.0], [19.0, 11.0], [2.0, 9.0]];
        let h = homography(&from, &to).unwrap();
        for i in 0..4 {
            let (x, y) = apply(&h, from[i][0], from[i][1]);
            assert!((x - to[i][0]).abs() < 1e-9 && (y - to[i][1]).abs() < 1e-9);
        }
        let q = [[-2.0f32, 1.0], [8.0, 1.0], [8.0, 5.0], [-2.0, 5.0]];
        assert_eq!(visible_box(&q, 20, 20), Some([0.0, 1.0, 8.0, 4.0]));
        let off = [[-12.0f32, 1.0], [2.0, 1.0], [2.0, 5.0], [-12.0, 5.0]];
        assert_eq!(visible_box(&off, 20, 20), None);
    }

    #[test]
    fn a_scene_is_reproducible_from_its_seed_and_its_plate_is_inside() {
        let fonts = Fonts::load(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/fonts"),
        )
        .unwrap();
        let sources = Sources {
            fonts,
            backgrounds: vec![],
            crops: vec![],
            hosts: vec![],
        };
        let opts = SceneOptions {
            negative_fraction: 0.0,
            ..SceneOptions::scenes()
        };
        let a = compose(&sources, &opts, &mut Rng::for_sample(7, 3)).unwrap();
        let b = compose(&sources, &opts, &mut Rng::for_sample(7, 3)).unwrap();
        assert_eq!(a.image.as_raw(), b.image.as_raw());
        assert_eq!(a.plates[0].1, b.plates[0].1);
        assert!(visible_box(&a.plates[0].0, a.image.width(), a.image.height()).is_some());
    }

    /// A host scene is the host photograph with one rendered plate over each
    /// of its labelled plates, each new label within 3% of the old box.
    #[test]
    fn a_host_scene_relabels_each_host_plate() {
        let dir = std::env::temp_dir().join(format!("anpr-host-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let host = dir.join("car.png");
        RgbImage::from_pixel(320, 240, image::Rgb([40, 160, 40]))
            .save(&host)
            .unwrap();
        let boxes = vec![[40.0f32, 50.0, 80.0, 26.0], [200.0, 150.0, 90.0, 30.0]];
        let fonts = Fonts::load(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/fonts"),
        )
        .unwrap();
        let sources = Sources {
            fonts,
            backgrounds: vec![],
            crops: vec![],
            hosts: vec![(host, boxes.clone())],
        };
        let opts = SceneOptions {
            host_fraction: 1.0,
            ..SceneOptions::scenes()
        };
        let scene = compose(&sources, &opts, &mut Rng::for_sample(11, 0)).unwrap();
        assert_eq!((scene.image.width(), scene.image.height()), (320, 240));
        assert_eq!(scene.plates.len(), 2);
        for ((quad, text), b) in scene.plates.iter().zip(&boxes) {
            assert!(!text.is_empty());
            let slack = 0.03 * b[2].max(b[3]) + 1e-3;
            let corners = [[b[0], b[1]], [b[0] + b[2], b[1]], [b[0] + b[2], b[1] + b[3]], [b[0], b[1] + b[3]]];
            for (p, c) in quad.iter().zip(corners) {
                assert!((p[0] - c[0]).abs() <= slack && (p[1] - c[1]).abs() <= slack, "{p:?} vs {c:?}");
            }
        }
        // Far from both plates the host shows through (camera noise aside).
        let far = scene.image.get_pixel(160, 10);
        assert!(far[1] > 100 && far[0] < 110, "{far:?}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
