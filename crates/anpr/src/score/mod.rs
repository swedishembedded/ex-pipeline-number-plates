// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements evaluation protocols that make number-plate
// recognition results comparable and honest for its clients. If your team needs
// expertise in measuring detection and OCR pipelines then you can procure our
// services by sending an email to info@swedishembedded.com.

//! `anpr score`: the scoring protocol of `docs/scoring.md`.

mod matching;
mod metrics;
mod text;
mod timing;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::dataset::{read_jsonl, Dataset, Split};

pub use metrics::{Failure, FailureKind, Metrics};
pub use timing::StageTiming;

use metrics::{evaluate, failures, ImageData, PredictedPlate, TruthPlate};

/// The region reported for samples without `meta.region`.
const UNKNOWN_REGION: &str = "unknown";
/// The schema of the report.
pub const REPORT_SCHEMA: &str = "anpr.score/v1";

/// What to score.
#[derive(Clone, Debug)]
pub struct ScoreOptions {
    /// The truth dataset directory.
    pub truth: PathBuf,
    /// The predictions file (JSON lines).
    pub predictions: PathBuf,
    pub split: Split,
    /// The IoU a match needs, in (0, 1].
    pub iou: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PredictionLine {
    id: String,
    objects: Vec<PredictionObject>,
    timing_ms: Option<BTreeMap<String, f64>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PredictionObject {
    #[serde(rename = "box")]
    bbox: [f32; 4],
    score: f32,
    text: Option<String>,
    /// Carried for analysis; no metric uses it.
    #[allow(dead_code)]
    text_score: Option<f32>,
}

/// The scoring report.
#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub schema: &'static str,
    pub split: Split,
    pub iou: f32,
    pub images: usize,
    /// Prediction lines for samples of other splits, not scored.
    pub ignored_other_split: usize,
    pub overall: Metrics,
    pub regions: BTreeMap<String, Metrics>,
    pub timing_ms: BTreeMap<String, StageTiming>,
    pub failures: Vec<Failure>,
}

/// Score `options.predictions` against the truth dataset.
pub fn score(options: &ScoreOptions) -> Result<Report> {
    if !(options.iou > 0.0 && options.iou <= 1.0) {
        bail!("--iou must be in (0, 1], got {}", options.iou);
    }
    let dataset = Dataset::load(&options.truth)?;
    let mut images: BTreeMap<String, ImageData> = BTreeMap::new();
    let mut other_split: BTreeSet<&str> = BTreeSet::new();
    for sample in &dataset.samples {
        if sample.split != options.split {
            other_split.insert(&sample.id);
            continue;
        }
        let region = sample
            .meta
            .as_ref()
            .and_then(|m| m.get("region"))
            .map_or(UNKNOWN_REGION, String::as_str);
        let truth = sample
            .objects
            .iter()
            .map(|o| TruthPlate {
                bbox: o.bbox,
                text: o.text.clone(),
            })
            .collect();
        images.insert(
            sample.id.clone(),
            ImageData {
                id: sample.id.clone(),
                region: region.to_string(),
                truth,
                predictions: Vec::new(),
            },
        );
    }

    let mut seen = BTreeSet::new();
    let mut ignored_other_split = 0;
    let mut stage_samples: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (n, line) in read_jsonl::<PredictionLine>(&options.predictions)?
        .into_iter()
        .enumerate()
    {
        let at = format!("{}: prediction {}", options.predictions.display(), n + 1);
        if !seen.insert(line.id.clone()) {
            bail!("{at}: id {} appears twice", line.id);
        }
        let Some(image) = images.get_mut(&line.id) else {
            if other_split.contains(line.id.as_str()) {
                ignored_other_split += 1;
                continue;
            }
            bail!("{at}: unknown id {}", line.id);
        };
        for object in line.objects {
            let [x, y, w, h] = object.bbox;
            if ![x, y, w, h, object.score].iter().all(|v| v.is_finite()) || w <= 0.0 || h <= 0.0 {
                bail!(
                    "{at}: box {:?} with score {} must be finite with positive size",
                    object.bbox,
                    object.score
                );
            }
            image.predictions.push(PredictedPlate {
                bbox: object.bbox,
                score: object.score,
                text: object.text,
            });
        }
        for (stage, ms) in line.timing_ms.into_iter().flatten() {
            if !ms.is_finite() || ms < 0.0 {
                bail!("{at}: timing {stage} = {ms} must be a non-negative number");
            }
            stage_samples.entry(stage).or_default().push(ms);
        }
    }

    let all: Vec<&ImageData> = images.values().collect();
    let mut by_region: BTreeMap<&str, Vec<&ImageData>> = BTreeMap::new();
    for image in &all {
        by_region.entry(&image.region).or_default().push(image);
    }
    Ok(Report {
        schema: REPORT_SCHEMA,
        split: options.split,
        iou: options.iou,
        images: all.len(),
        ignored_other_split,
        overall: evaluate(&all, options.iou),
        regions: by_region
            .into_iter()
            .map(|(region, set)| (region.to_string(), evaluate(&set, options.iou)))
            .collect(),
        timing_ms: timing::summarise(stage_samples),
        failures: failures(&all, options.iou),
    })
}
