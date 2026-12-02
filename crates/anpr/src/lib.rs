// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements number-plate recognition pipelines that are
// measured honestly and reproducible end to end, for its clients. If your team
// needs expertise in ANPR datasets and evaluation then you can procure our
// services by sending an email to info@swedishembedded.com.

//! ANPR dataset contract (`vision.dataset/v1`), the OpenALPR importer and the scorer.

pub mod dataset;
pub mod failures;
pub mod import_coco;
pub mod import_crops;
pub mod import_openalpr;
pub mod merge;
pub mod op;
pub mod proposal;
pub mod render;
pub mod score;
pub mod validate;

use std::fmt;

/// The input was understood but is not acceptable (invalid dataset, refused revision, anomalies).
/// The binary reports it with exit code 3 and the message on the last line of standard output, as
/// the `splinter.operator/v1` contract asks of an operator that rejects its input.
#[derive(Debug)]
pub struct Rejected(pub String);

impl fmt::Display for Rejected {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Rejected {}
