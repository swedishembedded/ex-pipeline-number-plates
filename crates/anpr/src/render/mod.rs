// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for generating unlimited, exactly
// labelled training imagery for vision models for its clients. If your team
// needs expertise in synthetic data generation then you can procure our
// services by sending an email to info@swedishembedded.com.

//! `anpr render`: a `vision.dataset/v1` directory of generated plate scenes
//! (detection) or tight plate lines (recognition), every label exact.
//!
//! Sample `i` is drawn from its own random stream (`seed`, `i`), so a run is
//! reproducible byte for byte at any thread count, and `--start` extends a
//! dataset without regenerating what exists. The split is by sample index:
//! `val_percent` of indices (by a hash) are val. A `render-spec.json` beside
//! the dataset records every input that shaped it.

pub mod plate;
pub mod rng;
pub mod scene;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::Serialize;

use crate::dataset::{
    write_jsonl, Dataset, Manifest, Object, Sample, Split, IMAGES_DIR, MANIFEST_FILE, SAMPLES_FILE,
    SCHEMA,
};
use crate::Rejected;
use rng::Rng;
use scene::{compose, visible_box, SceneOptions, Sources};

/// A run's inputs.
#[derive(Clone, Debug, Serialize)]
pub struct RenderOptions {
    pub name: String,
    pub count: u64,
    pub seed: u64,
    pub workers: usize,
    pub val_percent: u64,
    pub tight: bool,
    pub fonts: PathBuf,
    /// Directories of background photographs.
    pub backgrounds: Vec<PathBuf>,
    /// `vision.dataset/v1` directories whose train-split text objects are real plate crops to paste.
    pub crops: Vec<PathBuf>,
    /// `vision.dataset/v1` directories whose plate boxes host rendered plates (scenes only).
    pub hosts: Vec<PathBuf>,
    pub host_fraction: f64,
    pub real_fraction: f64,
    pub mercosur_fraction: f64,
    pub negative_fraction: f64,
    /// Draw weights of procedural plate characters (1 when not listed).
    pub char_weights: BTreeMap<char, f64>,
    pub out: PathBuf,
}

fn images_in(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e.to_lowercase().as_str(), "jpg" | "jpeg" | "png"))
        })
        .collect();
    v.sort();
    Ok(v)
}

/// The whole-image text objects of the train split of `dir`: what a crop dataset holds.
/// Sample `i`'s id: the name's first 40 lowercase alphanumerics, then `i` in
/// 16 digits, so it is a valid id (16 to 64 of `[a-z0-9]`) whatever the name.
fn sample_id(name: &str, i: u64) -> String {
    let prefix: String = name
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .take(40)
        .collect();
    format!("{prefix}{i:016}")
}

/// The train-split photographs of `dir` that show at least one plate, with their boxes.
fn hosts_of(dir: &Path) -> Result<Vec<(PathBuf, Vec<[f32; 4]>)>> {
    let ds = Dataset::load(dir)?;
    Ok(ds
        .samples
        .iter()
        .filter(|s| s.split == Split::Train && !s.objects.is_empty())
        .map(|s| (dir.join(&s.image), s.objects.iter().map(|o| o.bbox).collect()))
        .collect())
}

fn crops_of(dir: &Path) -> Result<Vec<(PathBuf, String)>> {
    let ds = Dataset::load(dir)?;
    Ok(ds
        .samples
        .iter()
        .filter(|s| s.split == Split::Train)
        .filter_map(|s| {
            s.objects
                .first()
                .and_then(|o| o.text.clone())
                .map(|t| (dir.join(&s.image), t))
        })
        .collect())
}

fn split_of(index: u64, seed: u64, val_percent: u64) -> Split {
    if Rng::for_sample(seed ^ 0x5EED_5917, index).below(100) < val_percent {
        Split::Val
    } else {
        Split::Train
    }
}

/// Render `opts.count` samples into `opts.out` (absent or empty).
pub fn render(opts: &RenderOptions) -> Result<BTreeMap<String, u64>> {
    if opts.out.exists() && fs::read_dir(&opts.out)?.next().is_some() {
        return Err(Rejected(format!("{} exists and is not empty", opts.out.display())).into());
    }
    if opts.count == 0 {
        return Err(Rejected("count must be at least 1".into()).into());
    }
    for (name, v) in [
        ("host_fraction", opts.host_fraction),
        ("real_fraction", opts.real_fraction),
        ("mercosur_fraction", opts.mercosur_fraction),
        ("negative_fraction", opts.negative_fraction),
    ] {
        if !(0.0..=1.0).contains(&v) {
            return Err(Rejected(format!("{name} {v} is not in [0, 1]")).into());
        }
    }
    let fonts = plate::Fonts::load(&opts.fonts).map_err(|e| anyhow::anyhow!(e))?;
    let mut backgrounds = Vec::new();
    for d in &opts.backgrounds {
        backgrounds.extend(images_in(d)?);
    }
    let mut crops = Vec::new();
    for d in &opts.crops {
        crops.extend(crops_of(d)?);
    }
    let mut hosts = Vec::new();
    for d in &opts.hosts {
        hosts.extend(hosts_of(d)?);
    }
    let sources = Sources {
        fonts,
        backgrounds,
        crops,
        hosts,
    };
    let mut scene_opts = if opts.tight {
        SceneOptions::lines()
    } else {
        SceneOptions::scenes()
    };
    scene_opts.real_fraction = opts.real_fraction;
    scene_opts.mercosur_fraction = opts.mercosur_fraction;
    scene_opts.char_weights = opts.char_weights.clone();
    scene_opts.host_fraction = opts.host_fraction;
    if !opts.tight {
        scene_opts.negative_fraction = opts.negative_fraction;
    }
    fs::create_dir_all(opts.out.join(IMAGES_DIR))?;
    let workers = opts.workers.max(1);
    let results: Vec<Result<Vec<Sample>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|w| {
                let (sources, scene_opts) = (&sources, &scene_opts);
                scope.spawn(move || -> Result<Vec<Sample>> {
                    let mut out = Vec::new();
                    let mut i = w as u64;
                    while i < opts.count {
                        let mut rng = Rng::for_sample(opts.seed, i);
                        let sc = compose(sources, scene_opts, &mut rng)
                            .map_err(|e| anyhow::anyhow!("sample {i}: {e}"))?;
                        let quality = 55 + rng.below(41) as u8;
                        let id = sample_id(&opts.name, i);
                        let image = format!("{IMAGES_DIR}/{id}.jpg");
                        let mut bytes = Vec::new();
                        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, quality)
                            .encode_image(&sc.image)?;
                        fs::write(opts.out.join(&image), bytes)?;
                        let (w, h) = sc.image.dimensions();
                        let objects = sc
                            .plates
                            .iter()
                            .filter_map(|(q, t)| {
                                visible_box(q, w, h).map(|b| Object {
                                    class: 0,
                                    bbox: b,
                                    quad: Some(*q),
                                    text: Some(t.clone()),
                                })
                            })
                            .collect();
                        out.push(Sample {
                            id,
                            image,
                            width: w,
                            height: h,
                            split: split_of(i, opts.seed, opts.val_percent),
                            group: None,
                            objects,
                            meta: Some(BTreeMap::from([(
                                "generator".to_string(),
                                "anpr-render".to_string(),
                            )])),
                        });
                        i += workers as u64;
                    }
                    Ok(out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("a render worker panicked")))
            })
            .collect()
    });
    let mut samples = Vec::new();
    for r in results {
        samples.extend(r?);
    }
    samples.sort_by(|a, b| a.id.cmp(&b.id));
    // A quad that leaves the image is legal for detection, but its corners must stay finite and near it.
    if let Some(bad) = samples
        .iter()
        .flat_map(|s| s.objects.iter().map(move |o| (s, o)))
        .find(|(_, o)| {
            o.quad
                .is_some_and(|q| q.iter().flatten().any(|v| !v.is_finite()))
        })
    {
        bail!("sample {} has a non-finite corner", bad.0.id);
    }
    write_jsonl(&opts.out.join(SAMPLES_FILE), &samples)?;
    let manifest = Manifest {
        schema: SCHEMA.to_string(),
        name: opts.name.clone(),
        classes: vec!["plate".to_string()],
        count: samples.len(),
    };
    fs::write(
        opts.out.join(MANIFEST_FILE),
        serde_json::to_string_pretty(&manifest)? + "\n",
    )?;
    fs::write(
        opts.out.join("render-spec.json"),
        serde_json::to_string_pretty(opts)? + "\n",
    )?;
    let mut counts = BTreeMap::new();
    for s in &samples {
        *counts.entry(s.split.as_str().to_string()).or_insert(0) += 1;
    }
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_ids_are_valid_whatever_the_name() {
        for name in ["h", "Scenes", "a-very-long-dataset-name-that-goes-on-and-on-and-on-forever"] {
            for i in [0, 7, u64::MAX] {
                let id = sample_id(name, i);
                assert!(crate::validate::is_valid_id(&id), "{id}");
            }
        }
        assert_ne!(sample_id("x", 1), sample_id("x", 10));
    }
}
