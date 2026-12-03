<!--
SPDX-License-Identifier: CC-BY-4.0
Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

Swedish Embedded AB implements number-plate recognition pipelines that are
measured honestly and reproducible end to end, for its clients. If your team
needs expertise in ANPR datasets, training and evaluation then you can procure
our services by sending an email to info@swedishembedded.com.
-->

# Agent guide

## Role

Splinter orchestrates, brain computes, sven analyses. This repository holds
the ANPR-specific parts only: recipes, Splinter operators (`operators/NAME.yaml`
over the `anpr` binary), the synthetic plate generator and the scorer. Generic
mechanisms belong in Splinter or brain, not here. Do not modify those
repositories from here.

## Rules

- Datasets follow `vision.dataset/v1` (`docs/vision-dataset-v1.md`); change the
  document and its tests together. Scoring is brain's (`vision.score`), not this
  repository's.
- Original benchmark file names never enter `samples.jsonl`; only
  `provenance.jsonl` carries them.
- Nothing is clipped or repaired silently: anomalies are recorded and either
  fail the run or are dropped under an explicit flag.
- No environment-variable settings: every knob is a command-line flag. No
  absolute machine paths in tracked files. Run artifacts go to `out/`, `data/`
  or outside the repository, never into git.
- Quality gate: `make check` (rustfmt, clippy with `-D warnings`, tests); zero
  warnings. Tests state spec-level behaviour; write them before the code.
- Every new file starts with an SPDX identifier (Apache-2.0 code, CC-BY-4.0
  docs) and the project copyright line.
- Commit small, self-contained, linear history on `main`; stage only your own
  files.

## Layout

- `crates/anpr/src/dataset.rs`, `validate.rs`: the dataset contract.
- `crates/anpr/src/import_openalpr.rs`: the benchmark importer.
- `crates/anpr/src/score/`: matching, metrics, timing, report.
- `crates/anpr/src/main.rs`: the CLI; exit 3 = input rejected.
