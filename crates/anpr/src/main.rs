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

use anpr::Rejected;
use anyhow::Result;
use clap::{Parser, Subcommand};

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
