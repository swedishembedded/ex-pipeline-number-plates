<!--
SPDX-License-Identifier: CC-BY-4.0
Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

Swedish Embedded AB implements evaluation protocols that make number-plate
recognition results comparable and honest for its clients. If your team needs
expertise in measuring detection and OCR pipelines then you can procure our
services by sending an email to info@swedishembedded.com.
-->

# Scoring protocol

`anpr score --truth DATASET --predictions FILE.jsonl --out report.json [--split test] [--iou 0.5]`

Truth is a `vision.dataset/v1` directory (see `vision-dataset-v1.md`); only the
samples of `--split` are scored.

## Predictions

One JSON object per line:

```json
{"id":"...","objects":[{"box":[x,y,w,h],"score":0.93,"text":"AB123","text_score":0.88}],"timing_ms":{"detect":12.5,"ocr":3.1}}
```

`box` is in pixels like the truth (`w,h` positive); `score` is finite;
`text` and `text_score` are optional (`text_score` is carried for analysis and
does not enter any metric); `timing_ms` is optional, stage to milliseconds.
Unknown keys are errors. A sample with no line has no detections. An id that is
not in the dataset, or a second line for one id, is an error. Lines for
samples of other splits are ignored.

## Matching

Per image, predictions are taken by descending score (ties keep file order).
Each takes the unmatched truth box of highest IoU, and is a true positive when
that IoU is at least the threshold (default 0.5); otherwise it is a false
positive. Each truth box matches at most once. Truth boxes left over are
misses. Matching is also run at IoU 0.4 solely for `recall_legacy_iou_0_4`.

## Metrics

All ratios are fractions in 0..1, `null` when the denominator is zero. The
same set is reported for the whole split (`overall`) and per `meta.region`
(`regions`; `unknown` when absent).

| key | definition |
|---|---|
| `detection.recall`, `precision` | TP / truth, TP / predictions at the IoU threshold |
| `detection.true_positives`, `false_positives`, `false_negatives` | counts |
| `detection.recall_legacy_iou_0_4` | recall with the threshold at 0.4 |
| `map50`, `map50_95` | COCO-style average precision with 101 recall points (0, 0.01 .. 1), precision made monotone from the right, over all images ranked by score together; `map50_95` averages IoU 0.50, 0.55 .. 0.95 |
| `ocr.accuracy_normalised`, `accuracy_raw` | among matched plates with truth text: predicted text equal after normalisation, resp. byte-for-byte (a missing predicted text is wrong) |
| `end_to_end.recall` | matched and text equal after normalisation, over truth plates that have text |
| `end_to_end.precision` | the same count over all predictions |
| `cer.matched` | sum of Levenshtein distances over matched plates with truth text, over the sum of their reference lengths |
| `cer.end_to_end` | as above, with every unmatched truth plate counted as an error of its full reference length; spurious predictions are not counted |
| `image_exact_match` | images where every truth plate is matched with equal text and there is no false positive (an image without truth is exact when nothing is predicted) |

Normalisation: uppercase, then drop spaces, `-` and `.`. Distances use the
normalised text, on Unicode scalar values.

## Timing

Per stage over the scored samples that have a prediction line with
`timing_ms`: `count`, `mean`, `p50`, `p95`, `p99`, `max` (percentiles by
nearest rank).

## Failures

`failures` lists every error for analysis: `{id, kind, truth_text,
predicted_text, box, score}` with `kind` one of `missed` (truth plate not
matched), `false_positive` (unmatched prediction) or `misread` (matched, text
differs after normalisation). `score` is the prediction's, absent for misses.
