// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements dataset contracts that keep computer-vision
// pipelines reproducible for its clients. If your team needs expertise in
// detection and recognition datasets then you can procure our services by
// sending an email to info@swedishembedded.com.

//! The `vision.dataset/v1` validator.

use std::collections::BTreeSet;
use std::fmt;
use std::path::{Component, Path};

use anyhow::Result;

use crate::dataset::{Dataset, Object, Sample};

/// How far a box may stick out of the image (pixels), to absorb rounding in annotation tools.
pub const SLACK_PX: f32 = 0.5;

/// One violation of the contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Issue {
    /// The sample it concerns; `None` for the dataset as a whole.
    pub sample: Option<String>,
    pub message: String,
}

impl fmt::Display for Issue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.sample {
            Some(id) => write!(f, "{id}: {}", self.message),
            None => write!(f, "{}", self.message),
        }
    }
}

/// Whether `id` is `[a-z0-9]{16..64}`.
pub fn is_valid_id(id: &str) -> bool {
    (16..=64).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
}

fn is_safe_relative(path: &str) -> bool {
    let p = Path::new(path);
    !path.is_empty() && p.components().all(|c| matches!(c, Component::Normal(_)))
}

/// Check the dataset at `dir`; `Err` when it cannot be parsed at all, otherwise every violation found.
pub fn validate(dir: &Path) -> Result<Vec<Issue>> {
    let dataset = Dataset::load(dir)?;
    let mut issues = Vec::new();
    if dataset.manifest.count != dataset.samples.len() {
        issues.push(Issue {
            sample: None,
            message: format!(
                "manifest count {} but samples.jsonl has {} samples",
                dataset.manifest.count,
                dataset.samples.len()
            ),
        });
    }
    let mut seen = BTreeSet::new();
    for sample in &dataset.samples {
        let mut problems = Vec::new();
        if !is_valid_id(&sample.id) {
            problems.push(format!("malformed id `{}`", sample.id));
        }
        if !seen.insert(sample.id.as_str()) {
            problems.push("duplicate id".to_string());
        }
        check_image(dir, sample, &mut problems);
        for (n, object) in sample.objects.iter().enumerate() {
            check_object(&dataset, sample, n, object, &mut problems);
        }
        issues.extend(problems.into_iter().map(|message| Issue {
            sample: Some(sample.id.clone()),
            message,
        }));
    }
    Ok(issues)
}

fn check_image(dir: &Path, sample: &Sample, problems: &mut Vec<String>) {
    if !is_safe_relative(&sample.image) {
        problems.push(format!("unsafe image path `{}`", sample.image));
        return;
    }
    if sample.width == 0 || sample.height == 0 {
        problems.push("width and height must be positive".to_string());
    }
    let path = dir.join(&sample.image);
    match image::open(&path) {
        Ok(img) if (img.width(), img.height()) != (sample.width, sample.height) => {
            problems.push(format!(
                "image decodes to {}x{} but sample declares {}x{}",
                img.width(),
                img.height(),
                sample.width,
                sample.height
            ))
        }
        Ok(_) => {}
        Err(e) => problems.push(format!("image `{}` cannot be read: {e}", sample.image)),
    }
}

fn check_object(
    dataset: &Dataset,
    sample: &Sample,
    n: usize,
    object: &Object,
    problems: &mut Vec<String>,
) {
    let (w, h) = (sample.width as f32, sample.height as f32);
    let [x, y, bw, bh] = object.bbox;
    if object.class as usize >= dataset.manifest.classes.len() {
        problems.push(format!(
            "object {n}: class {} out of range ({} classes)",
            object.class,
            dataset.manifest.classes.len()
        ));
    }
    if !object.bbox.iter().all(|v| v.is_finite()) || bw <= 0.0 || bh <= 0.0 {
        problems.push(format!(
            "object {n}: box {:?} must be finite with positive size",
            object.bbox
        ));
    } else if x < -SLACK_PX || y < -SLACK_PX || x + bw > w + SLACK_PX || y + bh > h + SLACK_PX {
        problems.push(format!(
            "object {n}: box {:?} outside the image {}x{}",
            object.bbox, sample.width, sample.height
        ));
    }
    if let Some(quad) = &object.quad {
        let outside = quad.iter().any(|[px, py]| {
            !px.is_finite()
                || !py.is_finite()
                || *px < -SLACK_PX
                || *py < -SLACK_PX
                || *px > w + SLACK_PX
                || *py > h + SLACK_PX
        });
        if outside {
            problems.push(format!(
                "object {n}: quad {quad:?} outside the image {}x{}",
                sample.width, sample.height
            ));
        }
    }
    if object.text.as_deref() == Some("") {
        problems.push(format!("object {n}: empty text"));
    }
}
