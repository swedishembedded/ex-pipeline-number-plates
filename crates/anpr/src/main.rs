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

use anpr::import_openalpr::{import, ImportOptions, Region};
use anpr::Rejected;
use anyhow::Result;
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
    }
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
