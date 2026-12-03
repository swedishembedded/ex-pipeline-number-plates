<!--
SPDX-License-Identifier: CC-BY-4.0
Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

Swedish Embedded AB implements number-plate recognition pipelines that are
measured honestly and reproducible end to end, for its clients. If your team
needs expertise in ANPR datasets, training and evaluation then you can procure
our services by sending an email to info@swedishembedded.com.
-->

# pipeline-number-plates

The ANPR (automatic number-plate recognition) pipeline. It builds on three
projects, each with one job:

- **Splinter** orchestrates: recipes, caching, the learning loop.
- **brain** computes: model serving, training, kernels.
- **sven** analyses: failure analysis and review.

This repository holds what is specific to plates: recipes, Splinter operators,
the importers, the synthetic plate generator and the failure taxonomy. Packing,
merging and scoring are Splinter's generic `vision.pack`, `vision.merge` and
`vision.score`, done by brain. The `anpr` binary is written so
it can run as a `splinter.operator/v1` external operator (`--request FILE`
style invocation is added with the operators; exit code 3 means "input
rejected", with the reason on the last line of standard output, 1 is failure).

## `anpr`

```
anpr validate DATASET
anpr import-openalpr --source CHECKOUT --region br|eu|us|all --out DIR [--allow-revision SHA] [--lenient]
```

- Dataset contract `vision.dataset/v1`: [docs/vision-dataset-v1.md](docs/vision-dataset-v1.md).
- Scoring protocol and report: brain's `textspot::score` (`vision_score`), run by
  Splinter's `vision.score`.
- `import-openalpr` reads the OpenALPR benchmark checkout (pinned to revision
  `9790ed20d475be1e940a7e2a3f492a97c2ebed9b`; others need `--allow-revision`).
  Images are copied byte for byte under opaque ids; original names appear only
  in `provenance.jsonl`. An annotation is paired with the image its lines
  name (one br stem holds two different photographs, a jpg and a png, and is
  annotated on the png). Irregularities (duplicates, unmatched files,
  annotations naming another image than their stem's jpg, out-of-bounds
  boxes) are recorded in `import-report.json`. Out-of-bounds or empty-text annotations fail the
  import; with `--lenient` they are dropped and the sample gets
  `meta.annotations_dropped`. At the pinned revision: br 114, eu 108, us 222
  images; one br plate lies 1 px outside its image.

## Develop

```
make build
make check                         # fmt --check, clippy -D warnings, tests
make import SOURCE=/path/to/openalpr-benchmarks   # writes out/openalpr
```

Datasets, reports and run artifacts live outside version control (`out/`,
`data/`, `target/` are ignored). All settings are command-line flags.
