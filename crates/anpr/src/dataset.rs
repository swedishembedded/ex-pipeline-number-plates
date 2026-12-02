// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements dataset contracts that keep computer-vision
// pipelines reproducible for its clients. If your team needs expertise in
// detection and recognition datasets then you can procure our services by
// sending an email to info@swedishembedded.com.

//! Typed `vision.dataset/v1` (see `docs/vision-dataset-v1.md`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

/// The schema string of `dataset.json`.
pub const SCHEMA: &str = "vision.dataset/v1";
/// The manifest file name.
pub const MANIFEST_FILE: &str = "dataset.json";
/// The samples file name.
pub const SAMPLES_FILE: &str = "samples.jsonl";
/// The directory holding the images.
pub const IMAGES_DIR: &str = "images";

/// `dataset.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub schema: String,
    pub name: String,
    pub classes: Vec<String>,
    pub count: usize,
}

/// The split a sample belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, PartialOrd, Ord)]
#[serde(rename_all = "lowercase")]
pub enum Split {
    Train,
    Val,
    Test,
}

impl Split {
    /// The split as written in `samples.jsonl`.
    pub fn as_str(self) -> &'static str {
        match self {
            Split::Train => "train",
            Split::Val => "val",
            Split::Test => "test",
        }
    }
}

impl std::str::FromStr for Split {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "train" => Ok(Split::Train),
            "val" => Ok(Split::Val),
            "test" => Ok(Split::Test),
            other => bail!("unknown split `{other}` (train, val or test)"),
        }
    }
}

/// One annotated object.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Object {
    pub class: u32,
    /// `[x, y, w, h]` in pixels, `x,y` the top-left corner.
    #[serde(rename = "box")]
    pub bbox: [f32; 4],
    /// Corners clockwise from top-left.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quad: Option<[[f32; 2]; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

/// One line of `samples.jsonl`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub id: String,
    pub image: String,
    pub width: u32,
    pub height: u32,
    pub split: Split,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    pub objects: Vec<Object>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<BTreeMap<String, String>>,
}

/// A dataset read from disk (images are not loaded).
#[derive(Clone, Debug)]
pub struct Dataset {
    pub manifest: Manifest,
    pub samples: Vec<Sample>,
}

impl Dataset {
    /// Read `dataset.json` and `samples.jsonl` of `dir`; the manifest's schema
    /// must be [`SCHEMA`]. Whether the content is valid is [`crate::validate`]'s concern.
    pub fn load(dir: &Path) -> Result<Dataset> {
        let manifest_path = dir.join(MANIFEST_FILE);
        let manifest: Manifest = serde_json::from_str(
            &fs::read_to_string(&manifest_path)
                .with_context(|| format!("reading {}", manifest_path.display()))?,
        )
        .with_context(|| format!("parsing {}", manifest_path.display()))?;
        if manifest.schema != SCHEMA {
            bail!(
                "{MANIFEST_FILE}: schema `{}`, expected `{SCHEMA}`",
                manifest.schema
            );
        }
        let samples = read_jsonl(&dir.join(SAMPLES_FILE))?;
        Ok(Dataset { manifest, samples })
    }
}

/// Parse a JSON-lines file into `T`, one value per non-empty line.
pub fn read_jsonl<T: serde::de::DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(n, line)| {
            serde_json::from_str(line).with_context(|| format!("{}:{}", path.display(), n + 1))
        })
        .collect()
}

/// Write `values` as JSON lines.
pub fn write_jsonl<T: Serialize>(path: &Path, values: &[T]) -> Result<()> {
    let mut out = String::new();
    for value in values {
        out.push_str(&serde_json::to_string(value)?);
        out.push('\n');
    }
    fs::write(path, out).with_context(|| format!("writing {}", path.display()))
}
