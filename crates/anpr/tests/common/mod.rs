// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Test fixtures: temporary directories and small encoded images.
#![allow(dead_code)]

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use image::{ImageFormat, RgbImage};

static NEXT: AtomicUsize = AtomicUsize::new(0);

/// A directory under the system temp dir, removed on drop.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new() -> TempDir {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("anpr-test-{}-{n}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        TempDir(path)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Encoded bytes of a `w` x `h` image whose content depends on `seed`.
pub fn image_bytes(w: u32, h: u32, seed: u8, format: ImageFormat) -> Vec<u8> {
    let img = RgbImage::from_fn(w, h, |x, y| {
        image::Rgb([
            seed.wrapping_add(x as u8),
            seed.wrapping_mul(3).wrapping_add(y as u8),
            seed,
        ])
    });
    let mut out = Cursor::new(Vec::new());
    img.write_to(&mut out, format).unwrap();
    out.into_inner()
}

pub fn jpeg(w: u32, h: u32, seed: u8) -> Vec<u8> {
    image_bytes(w, h, seed, ImageFormat::Jpeg)
}

/// A plate box with its text.
pub type Plate<'a> = ([f32; 4], &'a str);
/// `(id, split, region, plates)`.
pub type Entry<'a> = (&'a str, &'a str, &'a str, Vec<Plate<'a>>);

/// Write a valid one-sample-per-image dataset: each entry is
/// `(id, split, region, plate boxes with text)` on a 100x60 JPEG.
pub fn write_dataset(dir: &Path, entries: &[Entry]) {
    fs::create_dir_all(dir.join("images")).unwrap();
    let mut lines = String::new();
    for (n, (id, split, region, plates)) in entries.iter().enumerate() {
        fs::write(dir.join(format!("images/{id}.jpg")), jpeg(100, 60, n as u8)).unwrap();
        let objects: Vec<String> = plates
            .iter()
            .map(|(b, t)| {
                format!(
                    r#"{{"class":0,"box":[{},{},{},{}],"text":"{t}"}}"#,
                    b[0], b[1], b[2], b[3]
                )
            })
            .collect();
        lines.push_str(&format!(
            r#"{{"id":"{id}","image":"images/{id}.jpg","width":100,"height":60,"split":"{split}","objects":[{}],"meta":{{"region":"{region}"}}}}"#,
            objects.join(",")
        ));
        lines.push('\n');
    }
    fs::write(dir.join("samples.jsonl"), lines).unwrap();
    fs::write(
        dir.join("dataset.json"),
        format!(
            r#"{{"schema":"vision.dataset/v1","name":"t","classes":["plate"],"count":{}}}"#,
            entries.len()
        ),
    )
    .unwrap();
}
