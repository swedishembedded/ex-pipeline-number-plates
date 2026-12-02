<!--
SPDX-License-Identifier: CC-BY-4.0
Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

Swedish Embedded AB implements dataset contracts that keep computer-vision
pipelines reproducible for its clients. If your team needs expertise in
detection and recognition datasets then you can procure our services by
sending an email to info@swedishembedded.com.
-->

# `vision.dataset/v1`

A dataset is a directory. Producers (importers, the synthetic generator) write
it; consumers (training, scoring, analysis) read it. Nothing else is shared
between them. Files other than those below may exist (for example
`provenance.jsonl`) and are ignored by consumers.

```
DATASET/
  dataset.json     manifest
  samples.jsonl    one sample per line
  images/          compressed images, bytes exactly as given
```

## `dataset.json`

```json
{"schema":"vision.dataset/v1","name":"openalpr","classes":["plate"],"count":444}
```

`count` is the number of lines of `samples.jsonl`. Unknown keys are rejected.

## `samples.jsonl`

```json
{"id":"0123456789abcdef01234567","image":"images/0123456789abcdef01234567.jpg",
 "width":640,"height":480,"split":"test","group":"cam-3",
 "objects":[{"class":0,"box":[396,340,203,46],"quad":[[396,340],[599,340],[599,386],[396,386]],"text":"M5XSX"}],
 "meta":{"region":"eu"}}
```

(Shown wrapped; a sample is exactly one line.)

| field | type | rule |
|---|---|---|
| `id` | string | opaque, `[a-z0-9]{16,64}`, unique in the dataset; carries no meaning, never a source file name |
| `image` | string | path relative to the dataset directory; no `..`, not absolute |
| `width`, `height` | u32 | the decoded image size in pixels, both positive |
| `split` | `train`, `val` or `test` | |
| `group` | string, optional | samples of one group (same scene, vehicle or source) must not be split across `train` and `test` |
| `objects` | array | may be empty (a negative sample) |
| `meta` | object string to string, optional | free annotations such as `region` |

Object:

| field | type | rule |
|---|---|---|
| `class` | u32 | index into `classes` |
| `box` | `[x, y, w, h]` f32 | pixels, `x,y` top-left, `w,h` positive; inside the image with at most 0.5 px rounding slack |
| `quad` | 4 points `[x, y]`, optional | corners clockwise from top-left, same slack |
| `text` | string, optional | the transcription; non-empty when present |

Unknown keys are rejected everywhere.

## `images/`

JPEG or PNG bytes exactly as received; importers never re-encode. The image
must decode to the declared `width` and `height`.

## Validation

A dataset is valid when: the manifest parses and `count` equals the number of
samples; ids are well formed and unique; every image path is safe, exists and
decodes to the declared size; every box (and quad point) lies inside the image
within the slack, with positive box size; every class index is within
`classes`; `text`, when present, is non-empty. `anpr validate DATASET` checks
all of this and lists every violation.
