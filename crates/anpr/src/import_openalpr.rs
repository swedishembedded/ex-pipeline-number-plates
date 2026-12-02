// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements importers that turn third-party benchmark
// checkouts into reproducible, audited datasets for its clients. If your team
// needs expertise in dataset hygiene for detection and recognition models then
// you can procure our services by sending an email to info@swedishembedded.com.

//! Import of the OpenALPR benchmark (`endtoend/{br,eu,us}`) into `vision.dataset/v1`.
//!
//! Original file names are replaced by opaque ids (the first 24 hex characters of the SHA-256 of
//! the image bytes) and survive only in `provenance.jsonl`. Nothing is clipped or repaired
//! silently: every irregularity lands in the [`ImportReport`], and those that would make the
//! dataset wrong block the import unless `lenient` is set (then the offending annotation is
//! dropped, and the report says so).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::dataset::{
    write_jsonl, Manifest, Object, Sample, Split, IMAGES_DIR, MANIFEST_FILE, SAMPLES_FILE, SCHEMA,
};
use crate::validate::{validate, SLACK_PX};

/// The most a box may overhang the image, in pixels, and still be clipped to it rather than
/// rejected: annotation tools round a box drawn at the border to one pixel outside it.
pub const CLIP_PX: f32 = 4.0;
use crate::Rejected;

/// The only benchmark revision the importer accepts without `--allow-revision`.
pub const EXPECTED_REVISION: &str = "9790ed20d475be1e940a7e2a3f492a97c2ebed9b";
/// Where the provenance of every sample is written (the only file naming originals).
pub const PROVENANCE_FILE: &str = "provenance.jsonl";
/// The import report written next to the dataset.
pub const REPORT_FILE: &str = "import-report.json";
const ID_HEX_CHARS: usize = 24;

/// A benchmark region directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Region {
    Br,
    Eu,
    Us,
}

impl Region {
    pub const ALL: [Region; 3] = [Region::Br, Region::Eu, Region::Us];

    pub fn as_str(self) -> &'static str {
        match self {
            Region::Br => "br",
            Region::Eu => "eu",
            Region::Us => "us",
        }
    }
}

/// What to import and where to put it.
#[derive(Clone, Debug)]
pub struct ImportOptions {
    /// The benchmark checkout.
    pub source: PathBuf,
    pub regions: Vec<Region>,
    /// A directory that does not exist yet or is empty.
    pub out: PathBuf,
    /// A revision to accept besides [`EXPECTED_REVISION`].
    pub allow_revision: Option<String>,
    /// Drop annotations that are out of bounds or have empty text instead of failing.
    pub lenient: bool,
}

/// One line of `provenance.jsonl`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    pub id: String,
    /// Path of the image relative to the checkout.
    pub source: String,
    pub region: String,
    pub revision: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct RegionSummary {
    pub images: usize,
    pub plates: usize,
}

/// An image whose bytes equal an earlier image's; it is not imported.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Duplicate {
    /// Id of the imported sample with the same bytes.
    pub kept: String,
    /// Checkout-relative path of the skipped copy.
    pub skipped: String,
}

/// An annotation file that names another image than the jpg of its own stem; the image it
/// names is the one imported, since its boxes were drawn on that one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct NameMismatch {
    pub id: String,
    pub annotated: String,
}

/// An annotation that is out of bounds or has empty text.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BadAnnotation {
    pub id: String,
    pub bbox: [f32; 4],
    pub image_size: [u32; 2],
    pub reason: String,
    /// Whether `lenient` dropped it; otherwise the import is blocked.
    pub dropped: bool,
}

/// What an import found and did. Names of imported originals are never mentioned, only ids.
#[derive(Clone, Debug, Default, Serialize)]
pub struct ImportReport {
    pub revision: String,
    pub regions: BTreeMap<String, RegionSummary>,
    pub imported: usize,
    pub plates: usize,
    pub duplicates: Vec<Duplicate>,
    pub unmatched_images: Vec<String>,
    pub unmatched_annotations: Vec<String>,
    pub name_mismatches: Vec<NameMismatch>,
    pub out_of_bounds: Vec<BadAnnotation>,
    /// Boxes that overhung the image by at most [`CLIP_PX`] and were clipped to it; the
    /// plate is kept, so the benchmark keeps its denominator.
    pub clipped: Vec<BadAnnotation>,
    pub empty_text: Vec<BadAnnotation>,
    /// Whether the dataset was written.
    pub written: bool,
}

/// One annotation line, as read.
struct Plate {
    bbox: [f32; 4],
    text: String,
}

/// Import the benchmark per `options`. `Err(Rejected)` for a refused revision or output directory;
/// blocking anomalies are reported with `written == false` instead.
pub fn import(options: &ImportOptions) -> Result<ImportReport> {
    let revision = checked_revision(options)?;
    check_output_dir(&options.out)?;
    let mut report = ImportReport {
        revision: revision.clone(),
        ..Default::default()
    };
    let mut samples: BTreeMap<String, (Sample, Provenance, Vec<u8>)> = BTreeMap::new();

    for region in options.regions.iter().copied().collect::<BTreeSet<_>>() {
        let summary = read_region(options, region, &revision, &mut report, &mut samples)?;
        report.regions.insert(region.as_str().to_string(), summary);
    }
    report.imported = samples.len();
    report.plates = samples.values().map(|(s, _, _)| s.objects.len()).sum();

    let blocking = report
        .out_of_bounds
        .iter()
        .chain(&report.empty_text)
        .any(|a| !a.dropped);
    if blocking {
        return Ok(report);
    }
    write_dataset(&options.out, &samples, &report)?;
    report.written = true;
    fs::write(
        options.out.join(REPORT_FILE),
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    let issues = validate(&options.out)?;
    if !issues.is_empty() {
        bail!("imported dataset fails validation: {}", issues[0]);
    }
    Ok(report)
}

/// The file an export of the benchmark (a copy without `.git`, as a factory
/// captures its inputs) names its revision in.
pub const REVISION_FILE: &str = "REVISION";

fn checked_revision(options: &ImportOptions) -> Result<String> {
    if !options.source.join(".git").exists() {
        let named = fs::read_to_string(options.source.join(REVISION_FILE)).map_err(|_| {
            Rejected(format!(
                "{} is neither a git checkout nor an export naming its revision in {REVISION_FILE}",
                options.source.display()
            ))
        })?;
        return accept(named.trim().to_string(), options);
    }
    let output = Command::new("git")
        .arg("-C")
        .arg(&options.source)
        .args(["rev-parse", "HEAD"])
        .output()
        .context("running git")?;
    if !output.status.success() {
        bail!(
            "{} is not a git checkout: {}",
            options.source.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    accept(
        String::from_utf8(output.stdout)?.trim().to_string(),
        options,
    )
}

fn accept(revision: String, options: &ImportOptions) -> Result<String> {
    if revision != EXPECTED_REVISION && options.allow_revision.as_deref() != Some(revision.as_str())
    {
        return Err(Rejected(format!(
            "benchmark revision {revision} is not {EXPECTED_REVISION}; pass --allow-revision {revision} to import it anyway"
        ))
        .into());
    }
    Ok(revision)
}

fn check_output_dir(out: &Path) -> Result<()> {
    if out.exists() && fs::read_dir(out)?.next().is_some() {
        return Err(Rejected(format!("output directory {} is not empty", out.display())).into());
    }
    Ok(())
}

fn id_of(bytes: &[u8]) -> String {
    let hex: String = Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    hex[..ID_HEX_CHARS].to_string()
}

fn relative(source: &Path, path: &Path) -> String {
    path.strip_prefix(source)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

/// The extensions of the benchmark's images.
const IMAGE_EXTENSIONS: [&str; 2] = ["jpg", "png"];

/// File names of `dir` with one of the extensions `exts`, sorted.
fn names(dir: &Path, exts: &[&str]) -> Result<BTreeSet<String>> {
    let mut found = BTreeSet::new();
    for entry in fs::read_dir(dir).with_context(|| format!("listing {}", dir.display()))? {
        let path = entry?.path();
        let ext = path.extension().and_then(|e| e.to_str());
        if ext.is_some_and(|e| exts.contains(&e)) {
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                found.insert(name.to_string());
            }
        }
    }
    Ok(found)
}

fn read_region(
    options: &ImportOptions,
    region: Region,
    revision: &str,
    report: &mut ImportReport,
    samples: &mut BTreeMap<String, (Sample, Provenance, Vec<u8>)>,
) -> Result<RegionSummary> {
    let dir = options.source.join("endtoend").join(region.as_str());
    let mut unannotated = names(&dir, &IMAGE_EXTENSIONS)?;

    let mut summary = RegionSummary::default();
    for txt in names(&dir, &["txt"])? {
        let txt_path = dir.join(&txt);
        let shown = relative(&options.source, &txt_path);
        let (plates, annotated) = parse_annotations(&txt_path, &shown)?;
        // The boxes belong to the image the lines name: a stem can hold two different
        // photographs, a jpg and a png, and the box of one is not the plate of the other.
        let own = format!("{}.jpg", txt.trim_end_matches(".txt"));
        let image = annotated.first().cloned().unwrap_or_else(|| own.clone());
        if let Some(other) = annotated.iter().find(|name| **name != image) {
            return Err(Rejected(format!("{shown} names two images, {image} and {other}")).into());
        }
        if !unannotated.remove(&image) {
            report.unmatched_annotations.push(shown);
            continue;
        }
        let image_path = dir.join(&image);
        let source = relative(&options.source, &image_path);
        let bytes = fs::read(&image_path).with_context(|| format!("reading {source}"))?;
        let id = id_of(&bytes);
        if let Some((_, kept, _)) = samples.get(&id) {
            report.duplicates.push(Duplicate {
                kept: kept.id.clone(),
                skipped: source,
            });
            continue;
        }
        let (width, height) = image::ImageReader::new(Cursor::new(&bytes))
            .with_guessed_format()?
            .into_dimensions()
            .with_context(|| format!("decoding {source}"))?;
        if image != own {
            report.name_mismatches.push(NameMismatch {
                id: id.clone(),
                annotated: image.clone(),
            });
        }
        let annotated_plates = plates.len();
        let objects = plates
            .into_iter()
            .filter_map(|plate| keep_plate(plate, &id, [width, height], options.lenient, report))
            .collect::<Vec<_>>();
        summary.images += 1;
        summary.plates += objects.len();
        let mut meta = BTreeMap::from([("region".to_string(), region.as_str().to_string())]);
        if objects.len() < annotated_plates {
            // The image shows plates that are not annotated now; consumers can filter on this.
            meta.insert(
                "annotations_dropped".to_string(),
                (annotated_plates - objects.len()).to_string(),
            );
        }
        let sample = Sample {
            id: id.clone(),
            image: format!(
                "{IMAGES_DIR}/{id}.{}",
                image.rsplit('.').next().unwrap_or("jpg")
            ),
            width,
            height,
            split: Split::Test,
            group: None,
            objects,
            meta: Some(meta),
        };
        let provenance = Provenance {
            id: id.clone(),
            source,
            region: region.as_str().to_string(),
            revision: revision.to_string(),
        };
        samples.insert(id, (sample, provenance, bytes));
    }
    report.unmatched_images.extend(
        unannotated
            .iter()
            .map(|name| relative(&options.source, &dir.join(name))),
    );
    Ok(summary)
}

/// The annotation lines of a file and the image names they carry. A line that is not
/// `name<TAB>x<TAB>y<TAB>w<TAB>h<TAB>TEXT` rejects the input.
fn parse_annotations(path: &Path, shown: &str) -> Result<(Vec<Plate>, Vec<String>)> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {shown}"))?;
    let mut plates = Vec::new();
    let mut names = Vec::new();
    for (n, line) in text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
    {
        let reject = |why: &str| anyhow::Error::from(Rejected(format!("{shown}:{}: {why}", n + 1)));
        let fields: Vec<&str> = line.trim_end_matches('\r').split('\t').collect();
        let [name, x, y, w, h, plate_text] = fields[..] else {
            return Err(reject(&format!(
                "expected 6 tab-separated fields, found {}",
                fields.len()
            )));
        };
        let mut bbox = [0f32; 4];
        for (slot, field) in bbox.iter_mut().zip([x, y, w, h]) {
            *slot = field
                .trim()
                .parse()
                .map_err(|_| reject(&format!("`{field}` is not a number")))?;
        }
        names.push(name.to_string());
        plates.push(Plate {
            bbox,
            text: plate_text.trim().to_string(),
        });
    }
    Ok((plates, names))
}

/// The object for `plate`, or `None` when `lenient` drops it; anomalies are recorded either way.
fn keep_plate(
    plate: Plate,
    id: &str,
    size: [u32; 2],
    lenient: bool,
    report: &mut ImportReport,
) -> Option<Object> {
    let [x, y, w, h] = plate.bbox;
    let (iw, ih) = (size[0] as f32, size[1] as f32);
    let overhang = (-x).max(-y).max(x + w - iw).max(y + h - ih);
    let mut bbox = plate.bbox;
    if w > 0.0 && h > 0.0 && overhang > SLACK_PX && overhang <= CLIP_PX {
        let (x0, y0) = (x.max(0.0), y.max(0.0));
        bbox = [x0, y0, (x + w).min(iw) - x0, (y + h).min(ih) - y0];
        report.clipped.push(BadAnnotation {
            id: id.to_string(),
            bbox: plate.bbox,
            image_size: size,
            reason: format!("box overhung the image by {overhang} px; clipped to {bbox:?}"),
            dropped: false,
        });
    }
    let [x, y, w, h] = bbox;
    let inside = w > 0.0
        && h > 0.0
        && x >= -SLACK_PX
        && y >= -SLACK_PX
        && x + w <= size[0] as f32 + SLACK_PX
        && y + h <= size[1] as f32 + SLACK_PX;
    let record = |reason: &str| BadAnnotation {
        id: id.to_string(),
        bbox: plate.bbox,
        image_size: size,
        reason: reason.to_string(),
        dropped: lenient,
    };
    if !inside {
        report
            .out_of_bounds
            .push(record("box outside the image or without positive size"));
        return None;
    }
    let text = if plate.text.is_empty() {
        report.empty_text.push(record("empty plate text"));
        if lenient {
            None
        } else {
            return None;
        }
    } else {
        Some(plate.text)
    };
    Some(Object {
        class: 0,
        bbox,
        quad: None,
        text,
    })
}

fn write_dataset(
    out: &Path,
    samples: &BTreeMap<String, (Sample, Provenance, Vec<u8>)>,
    report: &ImportReport,
) -> Result<()> {
    fs::create_dir_all(out.join(IMAGES_DIR))?;
    for (sample, _, bytes) in samples.values() {
        fs::write(out.join(&sample.image), bytes)?;
    }
    let ordered: Vec<&Sample> = samples.values().map(|(s, _, _)| s).collect();
    write_jsonl(&out.join(SAMPLES_FILE), &ordered)?;
    let provenance: Vec<&Provenance> = samples.values().map(|(_, p, _)| p).collect();
    write_jsonl(&out.join(PROVENANCE_FILE), &provenance)?;
    let manifest = Manifest {
        schema: SCHEMA.to_string(),
        name: "openalpr".to_string(),
        classes: vec!["plate".to_string()],
        count: report.imported,
    };
    fs::write(
        out.join(MANIFEST_FILE),
        serde_json::to_string(&manifest)? + "\n",
    )
    .map_err(|e| anyhow!("writing {MANIFEST_FILE}: {e}"))
}
