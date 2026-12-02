// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements number-plate recognition pipelines that are
// measured honestly and reproducible end to end, for its clients. If your team
// needs expertise in ANPR datasets and evaluation then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The `anpr` command line. Exit codes: 0 done, 3 input rejected (reason on the last line of
//! standard output), 1 failure.

use std::path::PathBuf;
use std::process::ExitCode;

use anpr::dataset::Split;
use anpr::import_openalpr::{import, ImportOptions, Region};
use anpr::score::{score, ScoreOptions};
use anpr::Rejected;
use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "anpr",
    version,
    about = "ANPR dataset contract, OpenALPR importer and scorer"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Check a `vision.dataset/v1` directory and list every violation.
    Validate {
        /// The dataset directory.
        dataset: PathBuf,
    },
    /// Import the OpenALPR benchmark (endtoend/{br,eu,us}) as a `vision.dataset/v1` directory.
    ImportOpenalpr {
        /// A checkout of the benchmark at the pinned revision.
        #[arg(long)]
        source: PathBuf,
        #[arg(long, value_enum)]
        region: RegionArg,
        /// The dataset directory to create (absent or empty).
        #[arg(long)]
        out: PathBuf,
        /// Accept this benchmark revision instead of the pinned one.
        #[arg(long, value_name = "SHA")]
        allow_revision: Option<String>,
        /// Drop out-of-bounds or empty-text annotations (recorded in the report) instead of failing.
        #[arg(long)]
        lenient: bool,
    },
    /// Import a COCO detection export (train/ valid/ test/ with _annotations.coco.json) as a
    /// `vision.dataset/v1` directory with one class, `plate`.
    ImportCoco {
        /// The export's root directory.
        #[arg(long)]
        source: PathBuf,
        /// The dataset's name, also recorded as each sample's `meta.source`.
        #[arg(long)]
        name: String,
        /// The dataset directory to create (absent or empty).
        #[arg(long)]
        out: PathBuf,
    },
    /// Import plate crops whose file names carry their transcription as a `vision.dataset/v1`
    /// directory, split train/val by plate text.
    ImportCrops {
        /// The directory of crops (not recursive).
        #[arg(long)]
        source: PathBuf,
        /// Transcription pattern alternatives: L letter, N digit, A either (e.g. LLLNNNN|LLLNLNN).
        #[arg(long)]
        pattern: String,
        /// A truth dataset whose plate texts must never be imported (the benchmark).
        #[arg(long)]
        exclude_texts_of: Vec<PathBuf>,
        /// Percent of distinct plate texts held out as val.
        #[arg(long, default_value_t = 10)]
        val_percent: u32,
        #[arg(long)]
        name: String,
        /// The dataset directory to create (absent or empty).
        #[arg(long)]
        out: PathBuf,
    },
    /// Generate a `vision.dataset/v1` directory of synthetic plate scenes (detection) or tight
    /// plate lines (recognition) with exact boxes, corners and texts.
    Render {
        #[arg(long)]
        name: String,
        #[arg(long)]
        count: u64,
        #[arg(long)]
        seed: u64,
        #[arg(long, default_value_t = 8)]
        workers: usize,
        #[arg(long, default_value_t = 5)]
        val_percent: u64,
        /// Tight plate lines for recognition instead of whole scenes.
        #[arg(long)]
        lines: bool,
        /// Directory of .ttf/.otf fonts the procedural plates are drawn in.
        #[arg(long, default_value = "assets/fonts")]
        fonts: PathBuf,
        /// Directory of background photographs (repeatable).
        #[arg(long)]
        backgrounds: Vec<PathBuf>,
        /// Crop dataset whose train-split plates are pasted as real faces (repeatable).
        #[arg(long)]
        crops: Vec<PathBuf>,
        /// Detection dataset whose train-split photographs host rendered plates over their own (repeatable).
        #[arg(long)]
        hosts: Vec<PathBuf>,
        #[arg(long, default_value_t = 0.5)]
        host_fraction: f64,
        #[arg(long, default_value_t = 0.5)]
        real_fraction: f64,
        #[arg(long, default_value_t = 0.2)]
        mercosur_fraction: f64,
        #[arg(long, default_value_t = 0.05)]
        negative_fraction: f64,
        #[arg(long)]
        out: PathBuf,
    },
    /// Merge datasets: each `--in DIR[:split,...]` contributes those splits, images hard-linked.
    Merge {
        #[arg(long = "in", required = true)]
        inputs: Vec<String>,
        #[arg(long)]
        name: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// Run one step as a Splinter external operator (`splinter.operator/v1`): MODE is
    /// import-openalpr, import-coco, import-crops, render, merge or score.
    Op {
        mode: String,
        #[arg(long)]
        request: PathBuf,
    },
    /// Score a predictions file against a truth dataset (see docs/scoring.md).
    Score {
        /// The truth dataset directory.
        #[arg(long)]
        truth: PathBuf,
        /// Predictions, one JSON object per line.
        #[arg(long)]
        predictions: PathBuf,
        /// Where to write the JSON report.
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "test")]
        split: Split,
        /// The IoU a detection needs to match a truth plate.
        #[arg(long, default_value_t = 0.5)]
        iou: f32,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum RegionArg {
    Br,
    Eu,
    Us,
    All,
}

impl RegionArg {
    fn regions(self) -> Vec<Region> {
        match self {
            RegionArg::Br => vec![Region::Br],
            RegionArg::Eu => vec![Region::Eu],
            RegionArg::Us => vec![Region::Us],
            RegionArg::All => Region::ALL.to_vec(),
        }
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Validate { dataset } => {
            let issues = anpr::validate::validate(&dataset)?;
            for issue in &issues {
                println!("{issue}");
            }
            if issues.is_empty() {
                println!("valid");
                Ok(())
            } else {
                Err(Rejected(format!("{} validation issue(s)", issues.len())).into())
            }
        }
        Command::ImportOpenalpr {
            source,
            region,
            out,
            allow_revision,
            lenient,
        } => {
            let report = import(&ImportOptions {
                source,
                regions: region.regions(),
                out,
                allow_revision,
                lenient,
            })?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if report.written {
                Ok(())
            } else {
                let blocked = report.out_of_bounds.len() + report.empty_text.len();
                Err(Rejected(format!("{blocked} blocking annotation(s); nothing written (fix the source or pass --lenient)")).into())
            }
        }
        Command::ImportCoco { source, name, out } => {
            let report = anpr::import_coco::import(&source, &name, &out)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Command::ImportCrops {
            source,
            pattern,
            exclude_texts_of,
            val_percent,
            name,
            out,
        } => {
            let mut exclude = std::collections::BTreeSet::new();
            for truth in &exclude_texts_of {
                let ds = anpr::dataset::Dataset::load(truth)?;
                exclude.extend(
                    ds.samples
                        .iter()
                        .flat_map(|s| s.objects.iter())
                        .filter_map(|o| o.text.clone()),
                );
            }
            let pattern = anpr::import_crops::PlatePattern::parse(&pattern)?;
            let report =
                anpr::import_crops::import(&source, &pattern, &exclude, val_percent, &name, &out)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Command::Render {
            name,
            count,
            seed,
            workers,
            val_percent,
            lines,
            fonts,
            backgrounds,
            crops,
            hosts,
            host_fraction,
            real_fraction,
            mercosur_fraction,
            negative_fraction,
            out,
        } => {
            let opts = anpr::render::RenderOptions {
                name,
                count,
                seed,
                workers,
                val_percent,
                tight: lines,
                fonts,
                backgrounds,
                crops,
                hosts,
                host_fraction,
                real_fraction,
                mercosur_fraction,
                negative_fraction,
                char_weights: Default::default(),
                out,
            };
            let counts = anpr::render::render(&opts)?;
            println!("{}", serde_json::to_string(&counts)?);
            Ok(())
        }
        Command::Merge { inputs, name, out } => {
            let inputs = inputs
                .iter()
                .map(|s| anpr::merge::Input::parse(s))
                .collect::<Result<Vec<_>>>()?;
            println!(
                "{}",
                serde_json::to_string(&anpr::merge::merge(&inputs, &name, &out)?)?
            );
            Ok(())
        }
        Command::Op { mode, request } => anpr::op::run(&mode, &anpr::op::Request::read(&request)?),
        Command::Score {
            truth,
            predictions,
            out,
            split,
            iou,
        } => {
            let report = score(&ScoreOptions {
                truth,
                predictions,
                split,
                iou,
            })?;
            std::fs::write(&out, serde_json::to_string_pretty(&report)? + "\n")
                .with_context(|| format!("writing {}", out.display()))?;
            let o = &report.overall;
            println!(
                "{} images, recall {}, precision {}, mAP50 {}, end-to-end recall {}, {} failures",
                report.images,
                show(o.detection.recall),
                show(o.detection.precision),
                show(o.map50),
                show(o.end_to_end.recall),
                report.failures.len()
            );
            Ok(())
        }
    }
}

fn show(value: Option<f64>) -> String {
    value.map_or_else(|| "n/a".to_string(), |v| format!("{v:.4}"))
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => match e.downcast_ref::<Rejected>() {
            Some(rejected) => {
                println!("{rejected}");
                ExitCode::from(3)
            }
            None => {
                eprintln!("anpr: {e:#}");
                ExitCode::from(1)
            }
        },
    }
}
