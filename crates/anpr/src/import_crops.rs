// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for turning loosely labelled image
// collections into clean, leak-free OCR training sets for its clients. If your
// team needs expertise in OCR training data then you can procure our services
// by sending an email to info@swedishembedded.com.

//! Import a directory of plate crops whose file names carry their transcription
//! as a `vision.dataset/v1` directory: each crop is one image holding one plate
//! object covering it, with the text the name gives.
//!
//! The transcription is the first match of a caller-given pattern (see
//! [`PlatePattern`]); a file whose name has none is skipped and counted. The
//! train/val split is by plate text, so two crops of one plate never straddle
//! it, and a plate text listed in `--exclude-texts` (the benchmark's) is never
//! imported at all.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::dataset::{
    write_jsonl, Manifest, Object, Sample, Split, IMAGES_DIR, MANIFEST_FILE, SAMPLES_FILE, SCHEMA,
};
use crate::validate::validate;
use crate::Rejected;

/// A transcription pattern: a sequence of character classes, `L` a letter
/// A-Z, `N` a digit, `A` either; the text must be bounded by `_`, `.`, `-` or
/// the ends of the name.
#[derive(Clone, Debug)]
pub struct PlatePattern(Vec<Vec<String>>);

impl PlatePattern {
    /// Alternatives separated by `|`, e.g. `LLLNNNN|LLLNLNN`.
    pub fn parse(spec: &str) -> Result<PlatePattern> {
        let alts: Vec<Vec<String>> = spec.split('|').map(|a| vec![a.to_string()]).collect();
        for a in &alts {
            if a[0].is_empty() || !a[0].chars().all(|c| matches!(c, 'L' | 'N' | 'A')) {
                return Err(Rejected(format!(
                    "pattern {spec:?}: each alternative is a non-empty run of L, N and A"
                ))
                .into());
            }
        }
        Ok(PlatePattern(alts))
    }

    fn fits(class: char, c: char) -> bool {
        match class {
            'L' => c.is_ascii_uppercase(),
            'N' => c.is_ascii_digit(),
            _ => c.is_ascii_uppercase() || c.is_ascii_digit(),
        }
    }

    /// The first bounded match in `name`.
    pub fn find(&self, name: &str) -> Option<String> {
        let chars: Vec<char> = name.chars().collect();
        let bound = |i: Option<usize>| {
            i.is_none_or(|i| matches!(chars.get(i), None | Some('_' | '.' | '-')))
        };
        for start in 0..chars.len() {
            if !bound(start.checked_sub(1)) {
                continue;
            }
            for alt in &self.0 {
                let p: Vec<char> = alt[0].chars().collect();
                let end = start + p.len();
                if end <= chars.len()
                    && bound(Some(end))
                    && p.iter()
                        .zip(&chars[start..end])
                        .all(|(&k, &c)| Self::fits(k, c))
                {
                    return Some(chars[start..end].iter().collect());
                }
            }
        }
        None
    }
}

/// What an import did.
#[derive(Debug, Default, Serialize)]
pub struct CropsReport {
    pub imported: BTreeMap<String, usize>,
    pub texts: usize,
    pub unlabelled: usize,
    pub excluded: usize,
    pub duplicates: usize,
    pub undecodable: usize,
}

fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Import the crops in `source` (not recursive) into `out` (absent or empty).
/// `val_percent` of the distinct plate texts (chosen by their digest) go to val.
pub fn import(
    source: &Path,
    pattern: &PlatePattern,
    exclude: &BTreeSet<String>,
    val_percent: u32,
    name: &str,
    out: &Path,
) -> Result<CropsReport> {
    if out.exists() && fs::read_dir(out)?.next().is_some() {
        return Err(Rejected(format!("{} exists and is not empty", out.display())).into());
    }
    let mut report = CropsReport::default();
    let mut files: Vec<_> = fs::read_dir(source)
        .with_context(|| format!("reading {}", source.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    let mut samples: BTreeMap<String, Sample> = BTreeMap::new();
    let mut texts = BTreeSet::new();
    fs::create_dir_all(out.join(IMAGES_DIR))?;
    for path in files {
        let file = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_string();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_lowercase();
        if !matches!(ext.as_str(), "jpg" | "jpeg" | "png") {
            continue;
        }
        let Some(text) = pattern.find(&file) else {
            report.unlabelled += 1;
            continue;
        };
        if exclude.contains(&text) {
            report.excluded += 1;
            continue;
        }
        let bytes = fs::read(&path)?;
        let id = digest(&bytes)[..24].to_string();
        if samples.contains_key(&id) {
            report.duplicates += 1;
            continue;
        }
        let Ok((w, h)) = image::ImageReader::new(std::io::Cursor::new(&bytes))
            .with_guessed_format()?
            .into_dimensions()
        else {
            report.undecodable += 1;
            continue;
        };
        let split = if u32::from_str_radix(&digest(text.as_bytes())[..4], 16)? % 100 < val_percent {
            Split::Val
        } else {
            Split::Train
        };
        let image = format!("{IMAGES_DIR}/{id}.{ext}");
        fs::write(out.join(&image), &bytes)?;
        *report
            .imported
            .entry(split.as_str().to_string())
            .or_default() += 1;
        texts.insert(text.clone());
        samples.insert(
            id.clone(),
            Sample {
                id,
                image,
                width: w,
                height: h,
                split,
                group: Some(text.clone()),
                objects: vec![Object {
                    class: 0,
                    bbox: [0.0, 0.0, w as f32, h as f32],
                    quad: None,
                    text: Some(text),
                }],
                meta: Some(BTreeMap::from([("source".to_string(), name.to_string())])),
            },
        );
    }
    report.texts = texts.len();
    let ordered: Vec<&Sample> = samples.values().collect();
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
        anyhow::bail!(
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
    fn a_pattern_finds_a_bounded_transcription_only() {
        let p = PlatePattern::parse("LLLNNNN|LLLNLNN").unwrap();
        assert_eq!(
            p.find("##########_CC_011241_AXK3125.JPG_0000_0428")
                .as_deref(),
            Some("AXK3125")
        );
        assert_eq!(p.find("10_PVD8Q53.jpg").as_deref(), Some("PVD8Q53"));
        assert_eq!(p.find("pl_EKO8978.png").as_deref(), Some("EKO8978"));
        assert_eq!(p.find("XAXK3125.jpg"), None);
        assert_eq!(p.find("IMG_4485.jpg"), None);
        assert!(PlatePattern::parse("LLX").is_err());
    }
}
