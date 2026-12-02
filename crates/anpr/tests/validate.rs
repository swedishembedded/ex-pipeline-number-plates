// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The `vision.dataset/v1` validator's spec.

mod common;

use std::fs;

use anpr::dataset::Dataset;
use anpr::validate::validate;
use common::{jpeg, write_dataset, TempDir};

const ID_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaa";
const ID_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbb";

fn valid(dir: &TempDir) {
    write_dataset(
        dir.path(),
        &[
            (
                ID_A,
                "test",
                "eu",
                vec![([10.0, 10.0, 40.0, 20.0], "AB123")],
            ),
            (ID_B, "train", "us", vec![]),
        ],
    );
}

fn issues(dir: &TempDir) -> Vec<String> {
    validate(dir.path())
        .unwrap()
        .into_iter()
        .map(|i| i.to_string())
        .collect()
}

fn rewrite_samples(dir: &TempDir, from: &str, to: &str) {
    let p = dir.path().join("samples.jsonl");
    let text = fs::read_to_string(&p).unwrap();
    assert!(text.contains(from), "fixture lacks {from}");
    fs::write(&p, text.replace(from, to)).unwrap();
}

#[test]
fn a_valid_dataset_has_no_issues() {
    let dir = TempDir::new();
    valid(&dir);
    assert_eq!(issues(&dir), Vec::<String>::new());
    assert_eq!(Dataset::load(dir.path()).unwrap().samples.len(), 2);
}

#[test]
fn boxes_may_exceed_the_image_by_half_a_pixel_only() {
    let dir = TempDir::new();
    valid(&dir);
    rewrite_samples(&dir, "[10,10,40,20]", "[10,10,90.5,50.5]");
    assert_eq!(issues(&dir), Vec::<String>::new());
    rewrite_samples(&dir, "[10,10,90.5,50.5]", "[10,10,90.6,20]");
    let found = issues(&dir);
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].contains("outside the image"), "{found:?}");
}

#[test]
fn rejects_each_kind_of_violation() {
    let cases: &[(&str, &str, &str)] = &[
        ("[10,10,40,20]", "[10,10,0,20]", "positive size"),
        ("\"class\":0", "\"class\":1", "class 1"),
        ("\"text\":\"AB123\"", "\"text\":\"\"", "empty text"),
        (
            "images/aaaaaaaaaaaaaaaaaaaaaaaa.jpg",
            "../x.jpg",
            "unsafe image path",
        ),
        (
            "images/aaaaaaaaaaaaaaaaaaaaaaaa.jpg",
            "/etc/passwd",
            "unsafe image path",
        ),
        (
            "images/aaaaaaaaaaaaaaaaaaaaaaaa.jpg",
            "images/missing.jpg",
            "cannot be read",
        ),
        (
            "\"width\":100,\"height\":60,\"split\":\"test\"",
            "\"width\":99,\"height\":60,\"split\":\"test\"",
            "decodes to 100x60",
        ),
        (
            "\"id\":\"aaaaaaaaaaaaaaaaaaaaaaaa\"",
            "\"id\":\"Short\"",
            "malformed id",
        ),
        (
            "\"id\":\"bbbbbbbbbbbbbbbbbbbbbbbb\"",
            "\"id\":\"aaaaaaaaaaaaaaaaaaaaaaaa\"",
            "duplicate id",
        ),
    ];
    for (from, to, expect) in cases {
        let dir = TempDir::new();
        valid(&dir);
        rewrite_samples(&dir, from, to);
        let found = issues(&dir);
        assert!(
            found.iter().any(|m| m.contains(expect)),
            "{from} -> {to}: expected `{expect}` in {found:?}"
        );
    }
}

#[test]
fn a_manifest_count_that_disagrees_with_the_samples_is_an_issue() {
    let dir = TempDir::new();
    valid(&dir);
    let p = dir.path().join("dataset.json");
    let text = fs::read_to_string(&p)
        .unwrap()
        .replace("\"count\":2", "\"count\":3");
    fs::write(&p, text).unwrap();
    assert!(issues(&dir).iter().any(|m| m.contains("count")));
}

#[test]
fn unknown_keys_are_rejected_when_loading() {
    let dir = TempDir::new();
    valid(&dir);
    rewrite_samples(&dir, "\"split\":\"test\"", "\"split\":\"test\",\"extra\":1");
    assert!(validate(dir.path()).is_err());
}

#[test]
fn undecodable_image_bytes_are_an_issue() {
    let dir = TempDir::new();
    valid(&dir);
    fs::write(
        dir.path().join(format!("images/{ID_A}.jpg")),
        b"not an image",
    )
    .unwrap();
    assert!(issues(&dir).iter().any(|m| m.contains("cannot be read")));
    fs::write(
        dir.path().join(format!("images/{ID_A}.jpg")),
        jpeg(100, 60, 1),
    )
    .unwrap();
    assert_eq!(issues(&dir), Vec::<String>::new());
}
