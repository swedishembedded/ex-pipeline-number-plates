// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for assembling training mixtures
// from several data sources without copying terabytes for its clients. If your
// team needs expertise in dataset curation then you can procure our services
// by sending an email to info@swedishembedded.com.

//! Merge `vision.dataset/v1` directories into one: each input contributes the
//! splits it names (`DIR` takes every split, `DIR:train,val` only those), its
//! images hard-linked (copied across filesystems), its records unchanged. Ids
//! must be distinct across inputs; a clash is an error, never a silent drop,
//! and the classes must agree.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

use crate::dataset::{
    write_jsonl, Dataset, Manifest, Sample, Split, IMAGES_DIR, MANIFEST_FILE, SAMPLES_FILE, SCHEMA,
};
use crate::Rejected;

/// One input: a dataset and the splits taken from it.
#[derive(Clone, Debug)]
pub struct Input {
    pub dir: PathBuf,
    pub splits: Option<BTreeSet<Split>>,
    /// Each train sample taken this many times (oversampling a scarce source);
    /// val and test samples are never repeated.
    pub repeat: u32,
}

impl Input {
    /// `DIR`, `DIR:split[,split...]` or `DIR:split[,split...]:xN` (train samples taken N times).
    pub fn parse(spec: &str) -> Result<Input> {
        let (rest, repeat) = match spec.rsplit_once(':') {
            Some((rest, x))
                if x.strip_prefix('x')
                    .and_then(|n| n.parse::<u32>().ok())
                    .is_some_and(|n| n >= 1) =>
            {
                (rest, x[1..].parse().unwrap_or(1))
            }
            _ => (spec, 1),
        };
        match rest.rsplit_once(':') {
            Some((dir, list)) if !list.contains('/') => {
                let splits = list
                    .split(',')
                    .map(|s| {
                        s.parse::<Split>()
                            .map_err(|e| anyhow::anyhow!("{spec}: {e}"))
                    })
                    .collect::<Result<_>>()?;
                Ok(Input {
                    dir: PathBuf::from(dir),
                    splits: Some(splits),
                    repeat,
                })
            }
            _ if repeat > 1 => Err(Rejected(format!(
                "{spec}: a repeat needs the splits named (DIR:train:xN)"
            ))
            .into()),
            _ => Ok(Input {
                dir: PathBuf::from(rest),
                splits: None,
                repeat,
            }),
        }
    }
}

fn link_or_copy(from: &Path, to: &Path) -> Result<()> {
    if fs::hard_link(from, to).is_err() {
        fs::copy(from, to).with_context(|| format!("copying {}", from.display()))?;
    }
    Ok(())
}

/// Merge `inputs` into `out` (absent or empty); returns the sample count per split.
pub fn merge(inputs: &[Input], name: &str, out: &Path) -> Result<BTreeMap<String, usize>> {
    if out.exists() && fs::read_dir(out)?.next().is_some() {
        return Err(Rejected(format!("{} exists and is not empty", out.display())).into());
    }
    let mut classes: Option<Vec<String>> = None;
    let mut samples: Vec<Sample> = Vec::new();
    let mut ids = BTreeSet::new();
    fs::create_dir_all(out.join(IMAGES_DIR))?;
    for input in inputs {
        let ds = Dataset::load(&input.dir)?;
        match &classes {
            None => classes = Some(ds.manifest.classes.clone()),
            Some(c) if *c != ds.manifest.classes => bail!(
                "{} has classes {:?}; the merge has {c:?}",
                input.dir.display(),
                ds.manifest.classes
            ),
            Some(_) => {}
        }
        for mut s in ds.samples {
            if input
                .splits
                .as_ref()
                .is_some_and(|keep| !keep.contains(&s.split))
            {
                continue;
            }
            if !ids.insert(s.id.clone()) {
                return Err(
                    Rejected(format!("sample id {} appears in more than one input", s.id)).into(),
                );
            }
            let ext = Path::new(&s.image)
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("jpg")
                .to_string();
            let image = format!("{IMAGES_DIR}/{}.{ext}", s.id);
            link_or_copy(&input.dir.join(&s.image), &out.join(&image))?;
            s.image = image;
            // Oversampled copies share the image, under ids of their own and the
            // original's group, so a group-aware split never separates them.
            let copies = if s.split == Split::Train {
                input.repeat
            } else {
                1
            };
            for k in 1..copies {
                let mut copy = s.clone();
                copy.id = format!("{}-r{k}", s.id);
                copy.group = Some(s.group.clone().unwrap_or_else(|| s.id.clone()));
                if !ids.insert(copy.id.clone()) {
                    return Err(Rejected(format!(
                        "sample id {} appears in more than one input",
                        copy.id
                    ))
                    .into());
                }
                samples.push(copy);
            }
            samples.push(s);
        }
    }
    write_jsonl(&out.join(SAMPLES_FILE), &samples)?;
    let manifest = Manifest {
        schema: SCHEMA.to_string(),
        name: name.to_string(),
        classes: classes.unwrap_or_default(),
        count: samples.len(),
    };
    fs::write(
        out.join(MANIFEST_FILE),
        serde_json::to_string_pretty(&manifest)? + "\n",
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
    fn an_input_names_its_splits_after_a_colon() {
        let i = Input::parse("/data/a:train,val").unwrap();
        assert_eq!(i.dir, PathBuf::from("/data/a"));
        assert_eq!(i.splits.unwrap().len(), 2);
        assert!(Input::parse("/data/b").unwrap().splits.is_none());
        assert!(Input::parse("/data/c:bogus").is_err());
        let r = Input::parse("/data/r:train:x15").unwrap();
        assert_eq!((r.repeat, r.splits.unwrap().len()), (15, 1));
        assert!(Input::parse("/data/r:x15").is_err());
    }
}
