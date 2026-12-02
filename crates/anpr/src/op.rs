// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for turning data tools into
// reproducible, cached steps of a machine-learning factory for its clients. If
// your team needs expertise in ML pipeline orchestration then you can procure
// our services by sending an email to info@swedishembedded.com.

//! `anpr op MODE --request FILE`: every `anpr` step as a Splinter external
//! operator (`splinter.operator/v1`). The request names the step's params,
//! its input products by port and the directory it writes; the step writes
//! its product there and nothing else. Exit codes follow the operator
//! contract (3 rejects the input, the reason on the last line).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::Rejected;

/// The request Splinter hands an operator.
#[derive(Debug, Deserialize)]
pub struct Request {
    pub schema: String,
    #[serde(default)]
    pub params: Value,
    #[serde(default)]
    pub inputs: BTreeMap<String, Vec<PathBuf>>,
    pub out: PathBuf,
    #[serde(default)]
    pub repository: Option<PathBuf>,
}

impl Request {
    /// A copy with the same inputs, output and repository.
    fn clone_shallow(&self) -> Request {
        Request {
            schema: self.schema.clone(),
            params: self.params.clone(),
            inputs: self.inputs.clone(),
            out: self.out.clone(),
            repository: self.repository.clone(),
        }
    }

    pub fn read(path: &Path) -> Result<Request> {
        let r: Request = serde_json::from_slice(
            &std::fs::read(path).with_context(|| format!("reading {}", path.display()))?,
        )?;
        if r.schema != "splinter.operator-request/1" {
            bail!(
                "request schema {:?} is not splinter.operator-request/1",
                r.schema
            );
        }
        Ok(r)
    }

    fn param<T: serde::de::DeserializeOwned>(&self, name: &str) -> Result<Option<T>> {
        match self.params.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => Ok(Some(
                serde_json::from_value(v.clone()).with_context(|| format!("param {name}"))?,
            )),
        }
    }

    fn need<T: serde::de::DeserializeOwned>(&self, name: &str) -> Result<T> {
        self.param(name)?
            .ok_or_else(|| Rejected(format!("param {name} is required")).into())
    }

    /// The products bound to `port` (none when unbound), each at its content:
    /// a captured repository input holds its one entry under `files/`.
    pub fn input(&self, port: &str) -> Vec<PathBuf> {
        self.inputs
            .get(port)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .map(|p| content_root(&p))
            .collect()
    }

    fn one(&self, port: &str) -> Result<PathBuf> {
        let v = self.input(port);
        match v.as_slice() {
            [one] => Ok(one.clone()),
            other => Err(Rejected(format!(
                "port {port} takes one product; {} are bound",
                other.len()
            ))
            .into()),
        }
    }

    fn repo_path(&self, rel: &str) -> Result<PathBuf> {
        let root = self
            .repository
            .clone()
            .ok_or_else(|| anyhow::anyhow!("the request names no repository"))?;
        Ok(root.join(rel))
    }
}

/// Where a product's content is: under `files/` for a captured repository
/// input (a directory's entries, or one file), else the product directory.
pub fn content_root(product: &Path) -> PathBuf {
    let files = product.join("files");
    if files.is_dir() {
        files
    } else {
        product.to_path_buf()
    }
}

/// Write `value` as the product's `report.json`.
fn report(out: &Path, value: &impl serde::Serialize) -> Result<()> {
    std::fs::write(
        out.join("report.json"),
        serde_json::to_string_pretty(value)? + "\n",
    )?;
    Ok(())
}

/// The first file named `name` under `dir`.
fn find(dir: &Path, name: &str) -> Result<Option<PathBuf>> {
    let mut dirs = vec![dir.to_path_buf()];
    while let Some(d) = dirs.pop() {
        for entry in std::fs::read_dir(&d)? {
            let p = entry?.path();
            if p.is_dir() {
                dirs.push(p);
            } else if p.file_name().is_some_and(|n| n == name) {
                return Ok(Some(p));
            }
        }
    }
    Ok(None)
}

/// Run `mode` on `request`.
pub fn run(mode: &str, request: &Request) -> Result<()> {
    let out = &request.out;
    match mode {
        // A pinned OpenALPR benchmark checkout (input `source`) imported as a dataset.
        "import-openalpr" => {
            let regions = match request
                .param::<String>("region")?
                .as_deref()
                .unwrap_or("all")
            {
                "br" => vec![crate::import_openalpr::Region::Br],
                "eu" => vec![crate::import_openalpr::Region::Eu],
                "us" => vec![crate::import_openalpr::Region::Us],
                "all" => crate::import_openalpr::Region::ALL.to_vec(),
                other => {
                    return Err(Rejected(format!("region {other:?} is not br|eu|us|all")).into())
                }
            };
            let r = crate::import_openalpr::import(&crate::import_openalpr::ImportOptions {
                source: request.one("source")?,
                regions,
                out: out.clone(),
                allow_revision: request.param("allow_revision")?,
                lenient: request.param("lenient")?.unwrap_or(false),
            })?;
            if !r.written {
                return Err(Rejected("blocking annotations; nothing written".into()).into());
            }
        }
        "import-coco" => {
            crate::import_coco::import(
                &request.one("source")?,
                &request.need::<String>("name")?,
                out,
            )?;
        }
        "import-crops" => {
            let pattern =
                crate::import_crops::PlatePattern::parse(&request.need::<String>("pattern")?)?;
            let mut exclude = std::collections::BTreeSet::new();
            for truth in request.input("exclude") {
                let ds = crate::dataset::Dataset::load(&truth)?;
                exclude.extend(
                    ds.samples
                        .iter()
                        .flat_map(|s| s.objects.iter())
                        .filter_map(|o| o.text.clone()),
                );
            }
            let val = request.param::<u32>("val_percent")?.unwrap_or(10);
            crate::import_crops::import(
                &request.one("source")?,
                &pattern,
                &exclude,
                val,
                &request.need::<String>("name")?,
                out,
            )?;
        }
        "render" => {
            // A curriculum proposal (input `proposal`, its `render` object) overrides
            // the stage's own params; anything it does not name stays as given.
            let mut params = request.params.as_object().cloned().unwrap_or_default();
            if let Some(file) = request.input("proposal").first() {
                let file = if file.is_dir() {
                    find(file, "proposal.json")?
                        .or(find(file, "output.json")?)
                        .ok_or_else(|| Rejected(format!("{} holds no proposal", file.display())))?
                } else {
                    file.clone()
                };
                let proposal: Value = serde_json::from_slice(&std::fs::read(&file)?)
                    .with_context(|| format!("parsing {}", file.display()))?;
                let render = crate::proposal::render_overrides(&proposal)?;
                params.extend(render);
            }
            let request = &Request {
                params: Value::Object(params),
                ..request.clone_shallow()
            };
            let char_weights: BTreeMap<char, f64> = request
                .param::<BTreeMap<String, f64>>("char_weights")?
                .unwrap_or_default()
                .into_iter()
                .filter_map(|(k, v)| {
                    k.chars()
                        .next()
                        .filter(|_| k.chars().count() == 1)
                        .map(|c| (c, v))
                })
                .collect();
            let opts = crate::render::RenderOptions {
                name: request.need("name")?,
                count: request.need("count")?,
                seed: request.need("seed")?,
                workers: request.param("workers")?.unwrap_or(8),
                val_percent: request.param("val_percent")?.unwrap_or(5),
                tight: request.param("lines")?.unwrap_or(false),
                fonts: request.repo_path(
                    &request
                        .param::<String>("fonts")?
                        .unwrap_or_else(|| "assets/fonts".into()),
                )?,
                backgrounds: request.input("backgrounds"),
                crops: request.input("crops"),
                hosts: request.input("hosts"),
                host_fraction: request.param("host_fraction")?.unwrap_or(0.5),
                real_fraction: request.param("real_fraction")?.unwrap_or(0.5),
                mercosur_fraction: request.param("mercosur_fraction")?.unwrap_or(0.2),
                negative_fraction: request.param("negative_fraction")?.unwrap_or(0.05),
                char_weights,
                out: out.clone(),
            };
            let counts = crate::render::render(&opts)?;
            report(out, &counts)?;
        }
        "merge" => {
            // Each input port is one source; `splits` maps a port to the splits it contributes.
            let splits: Map<String, Value> = request.param("splits")?.unwrap_or_default();
            // Each port's train samples taken this many times (a scarce source oversampled).
            let repeat: Map<String, Value> = request.param("repeat")?.unwrap_or_default();
            let mut inputs = Vec::new();
            for port in request.inputs.keys() {
                for dir in request.input(port) {
                    let mut spec = dir.to_string_lossy().into_owned();
                    if let Some(list) = splits.get(port).and_then(Value::as_str) {
                        spec = format!("{spec}:{list}");
                        if let Some(n) = repeat.get(port).and_then(Value::as_u64).filter(|&n| n > 1)
                        {
                            spec = format!("{spec}:x{n}");
                        }
                    } else if repeat
                        .get(port)
                        .and_then(Value::as_u64)
                        .is_some_and(|n| n > 1)
                    {
                        return Err(Rejected(format!(
                            "repeat.{port} needs splits.{port}: only train samples are repeated"
                        ))
                        .into());
                    }
                    inputs.push(crate::merge::Input::parse(&spec)?);
                }
            }
            let counts = crate::merge::merge(&inputs, &request.need::<String>("name")?, out)?;
            std::fs::write(
                out.join("merge.json"),
                serde_json::to_string_pretty(&counts)? + "\n",
            )?;
        }
        // A dataset (input `dataset`) packed into one `vision.shard/v1` file by brain's own
        // packer (`brain data vision pack`, the format's one implementation; `brain` is the
        // machine's program, like a toolchain), the form a training job takes by digest.
        "pack" => {
            let dataset = request.one("dataset")?;
            let shard = out.join("dataset.vshard");
            let status = std::process::Command::new(
                request
                    .param::<String>("brain")?
                    .unwrap_or_else(|| "brain".into()),
            )
            .args(["data", "vision", "pack"])
            .arg(&dataset)
            .arg(&shard)
            .status()
            .context("running brain data vision pack")?;
            if !status.success() {
                bail!("brain data vision pack exited with {status}");
            }
        }
        // The predictions a reading model wrote (input `predictions`, a model.assess product whose
        // `predictions.jsonl` it holds) scored against the truth dataset (input `truth`).
        "score" => {
            let predictions = request.one("predictions")?;
            let file = if predictions.is_dir() {
                find(&predictions, "predictions.jsonl")?.ok_or_else(|| {
                    Rejected(format!(
                        "{} holds no predictions.jsonl",
                        predictions.display()
                    ))
                })?
            } else {
                predictions
            };
            let r = crate::score::score(&crate::score::ScoreOptions {
                truth: request.one("truth")?,
                predictions: file,
                split: request
                    .param::<String>("split")?
                    .as_deref()
                    .unwrap_or("test")
                    .parse()?,
                iou: request.param("iou")?.unwrap_or(0.5),
            })?;
            report(out, &r)?;
        }
        // The failure taxonomy of development readings (input `readings`: a product holding
        // readings.jsonl, as recognizer_eval returns it).
        "failures" => {
            let readings = request.one("readings")?;
            let file = if readings.is_dir() {
                find(&readings, "readings.jsonl")?.ok_or_else(|| {
                    Rejected(format!("{} holds no readings.jsonl", readings.display()))
                })?
            } else {
                readings
            };
            report(out, &crate::failures::taxonomy(&file)?)?;
        }
        other => return Err(Rejected(format!("unknown operator mode {other:?}")).into()),
    }
    Ok(())
}
