// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for bringing third-party annotated
// imagery into a verifiable training pipeline for its clients. If your team
// needs expertise in dataset ingestion and provenance then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Import a COCO detection export (`<split>/_annotations.coco.json` beside its
//! images, the layout Roboflow exports) as a `vision.dataset/v1` directory.
//!
//! Every category whose name contains `plate` becomes class 0 (`plate`); other
//! categories are ignored and counted. Sample ids are content digests, so the
//! same image imported twice (or found in another dataset) has the same id,
//! which is what the leakage check compares. Images are copied byte for byte.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::dataset::{
    write_jsonl, Manifest, Object, Sample, Split, IMAGES_DIR, MANIFEST_FILE, SAMPLES_FILE, SCHEMA,
};
use crate::validate::{validate, SLACK_PX};
use crate::Rejected;

/// The COCO file each split directory holds.
pub const COCO_FILE: &str = "_annotations.coco.json";
/// How a COCO split directory maps onto a dataset split.
pub const SPLITS: [(&str, Split); 3] = [
    ("train", Split::Train),
    ("valid", Split::Val),
    ("test", Split::Test),
];

#[derive(Deserialize)]
struct Coco {
    images: Vec<CocoImage>,
    annotations: Vec<CocoAnnotation>,
    categories: Vec<CocoCategory>,
}

#[derive(Deserialize)]
struct CocoImage {
    id: u64,
    file_name: String,
    width: u32,
    height: u32,
}

#[derive(Deserialize)]
struct CocoAnnotation {
    image_id: u64,
    category_id: u64,
    bbox: [f32; 4],
}

#[derive(Deserialize)]
struct CocoCategory {
    id: u64,
    name: String,
}

/// What the import did.
#[derive(Debug, Default, Serialize)]
pub struct CocoReport {
    pub images: BTreeMap<String, usize>,
    pub plates: usize,
    pub ignored_annotations: usize,
    /// Boxes clipped to their image (overhang at most a few pixels).
    pub clipped: usize,
    /// Boxes dropped: outside the image beyond the slack, or of no area.
    pub dropped: usize,
    /// Byte-identical images met again (kept once, under their first split).
    pub duplicates: usize,
}

fn id_of(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))[..24].to_string()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// A box clipped into a `w x h` image when it overhangs by at most
/// `crate::import_openalpr::CLIP_PX`; `None` when it is further out or empty.
fn clip(b: [f32; 4], w: u32, h: u32, clipped: &mut usize) -> Option<[f32; 4]> {
    let [x, y, bw, bh] = b;
    if !(bw > 0.0 && bh > 0.0) || b.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let (iw, ih) = (w as f32, h as f32);
    let overhang = (-x).max(-y).max(x + bw - iw).max(y + bh - ih);
    if overhang <= SLACK_PX {
        return Some(b);
    }
    if overhang > crate::import_openalpr::CLIP_PX {
        return None;
    }
    *clipped += 1;
    let (x0, y0) = (x.max(0.0), y.max(0.0));
    Some([x0, y0, (x + bw).min(iw) - x0, (y + bh).min(ih) - y0])
}

/// Import the COCO export under `source` into `out` (absent or empty).
pub fn import(source: &Path, name: &str, out: &PathBuf) -> Result<CocoReport> {
    if out.exists() && fs::read_dir(out)?.next().is_some() {
        return Err(Rejected(format!("{} exists and is not empty", out.display())).into());
    }
    let mut report = CocoReport::default();
    let mut samples: BTreeMap<String, (Sample, PathBuf)> = BTreeMap::new();
    for (dir, split) in SPLITS {
        let file = source.join(dir).join(COCO_FILE);
        if !file.is_file() {
            continue;
        }
        let coco: Coco = serde_json::from_slice(
            &fs::read(&file).with_context(|| format!("reading {}", file.display()))?,
        )
        .with_context(|| format!("parsing {}", file.display()))?;
        let plate_categories: Vec<u64> = coco
            .categories
            .iter()
            .filter(|c| c.name.to_lowercase().contains("plate"))
            .map(|c| c.id)
            .collect();
        let mut objects: BTreeMap<u64, Vec<Object>> = BTreeMap::new();
        let sizes: BTreeMap<u64, (u32, u32)> = coco
            .images
            .iter()
            .map(|i| (i.id, (i.width, i.height)))
            .collect();
        for a in &coco.annotations {
            if !plate_categories.contains(&a.category_id) {
                report.ignored_annotations += 1;
                continue;
            }
            let Some(&(w, h)) = sizes.get(&a.image_id) else {
                bail!(
                    "{}: annotation of unknown image {}",
                    file.display(),
                    a.image_id
                )
            };
            match clip(a.bbox, w, h, &mut report.clipped) {
                Some(bbox) => objects.entry(a.image_id).or_default().push(Object {
                    class: 0,
                    bbox,
                    quad: None,
                    text: None,
                }),
                None => report.dropped += 1,
            }
        }
        for image in &coco.images {
            let path = source.join(dir).join(&image.file_name);
            let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
            let id = id_of(&bytes);
            if samples.contains_key(&id) {
                report.duplicates += 1;
                continue;
            }
            let objs = objects.remove(&image.id).unwrap_or_default();
            report.plates += objs.len();
            *report.images.entry(split.as_str().to_string()).or_default() += 1;
            let ext = Path::new(&image.file_name)
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("jpg")
                .to_lowercase();
            let sample = Sample {
                id: id.clone(),
                image: format!("{IMAGES_DIR}/{id}.{ext}"),
                width: image.width,
                height: image.height,
                split,
                group: None,
                objects: objs,
                meta: Some(BTreeMap::from([("source".to_string(), name.to_string())])),
            };
            samples.insert(id, (sample, path));
        }
    }
    if samples.is_empty() {
        return Err(Rejected(format!(
            "{} holds no {COCO_FILE} under train/, valid/ or test/",
            source.display()
        ))
        .into());
    }
    fs::create_dir_all(out.join(IMAGES_DIR))?;
    for (sample, path) in samples.values() {
        fs::copy(path, out.join(&sample.image))
            .with_context(|| format!("copying {}", path.display()))?;
    }
    let ordered: Vec<&Sample> = samples.values().map(|(s, _)| s).collect();
    write_jsonl(&out.join(SAMPLES_FILE), &ordered)?;
    let manifest = Manifest {
        schema: SCHEMA.to_string(),
        name: name.to_string(),
        classes: vec!["plate".to_string()],
        count: ordered.len(),
    };
    fs::write(
        out.join(MANIFEST_FILE),
        serde_json::to_string_pretty(&manifest)? + "\n",
    )?;
    fs::write(
        out.join("import-report.json"),
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    let issues = validate(out)?;
    if !issues.is_empty() {
        bail!(
            "the imported dataset is invalid: {}",
            issues
                .iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join("; ")
        );
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_keeps_inside_boxes_clips_small_overhangs_and_drops_the_rest() {
        let mut n = 0;
        assert_eq!(
            clip([1.0, 1.0, 5.0, 5.0], 10, 10, &mut n),
            Some([1.0, 1.0, 5.0, 5.0])
        );
        assert_eq!(
            clip([-2.0, 1.0, 5.0, 5.0], 10, 10, &mut n),
            Some([0.0, 1.0, 3.0, 5.0])
        );
        assert_eq!(n, 1);
        assert_eq!(clip([-20.0, 1.0, 25.0, 5.0], 10, 10, &mut n), None);
        assert_eq!(clip([1.0, 1.0, 0.0, 5.0], 10, 10, &mut n), None);
    }
}
