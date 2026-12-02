// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The OpenALPR importer's spec, against a small fake checkout.

mod common;

use std::fs;
use std::path::Path;
use std::process::Command;

use anpr::dataset::{read_jsonl, Dataset, Split};
use anpr::import_openalpr::{import, ImportOptions, Provenance, Region};
use anpr::validate::validate;
use common::{jpeg, TempDir};
use sha2::{Digest, Sha256};

fn put(root: &Path, rel: &str, bytes: &[u8]) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
}

fn git(root: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .args(["-c", "user.name=t", "-c", "user.email=t@example.invalid"])
        .arg("-C")
        .arg(root)
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

fn annotation(image: &str, b: [i32; 4], text: &str) -> String {
    format!("{image}\t{}\t{}\t{}\t{}\t{text}\n", b[0], b[1], b[2], b[3])
}

/// A checkout with two br images (one with two plates, one annotated on its png, not on the jpg
/// of the same stem), one eu image and every kind of stray file.
fn checkout() -> (TempDir, String) {
    let dir = TempDir::new();
    let root = dir.path();
    put(root, "endtoend/br/AAA1111.jpg", &jpeg(100, 60, 1));
    put(
        root,
        "endtoend/br/AAA1111.txt",
        (annotation("AAA1111.jpg", [10, 10, 30, 12], "AAA1111")
            + &annotation("AAA1111.jpg", [50, 30, 40, 20], "BBB2222"))
            .as_bytes(),
    );
    put(root, "endtoend/br/CCC3333.jpg", &jpeg(100, 60, 2));
    put(
        root,
        "endtoend/br/CCC3333.txt",
        annotation("CCC3333.png", [1, 1, 20, 10], "CCC3333").as_bytes(),
    );
    put(
        root,
        "endtoend/br/CCC3333.png",
        &common::image_bytes(100, 60, 3, image::ImageFormat::Png),
    );
    put(root, "endtoend/eu/eu1.jpg", &jpeg(100, 60, 4));
    put(
        root,
        "endtoend/eu/eu1.txt",
        annotation("eu1.jpg", [5, 5, 60, 20], "M5XSX").as_bytes(),
    );
    put(root, "endtoend/eu/eu2.jpg", &jpeg(100, 60, 5)); // no annotation
    put(
        root,
        "endtoend/eu/eu3.txt",
        annotation("eu3.jpg", [5, 5, 60, 20], "X").as_bytes(),
    ); // no image
    put(root, "endtoend/eu/eu1copy.jpg", &jpeg(100, 60, 4)); // identical bytes to eu1.jpg
    put(
        root,
        "endtoend/eu/eu1copy.txt",
        annotation("eu1copy.jpg", [5, 5, 60, 20], "M5XSX").as_bytes(),
    );
    put(root, "endtoend/us/us1.jpg", &jpeg(100, 60, 6));
    put(
        root,
        "endtoend/us/us1.txt",
        annotation("us1.jpg", [0, 0, 100, 60], "US1").as_bytes(),
    );
    git(root, &["init", "-q", "-b", "main"]);
    git(root, &["add", "-A"]);
    git(root, &["commit", "-q", "-m", "fixture"]);
    let rev = git(root, &["rev-parse", "HEAD"]);
    (dir, rev)
}

fn options(source: &Path, out: &Path, rev: &str, regions: Vec<Region>) -> ImportOptions {
    ImportOptions {
        source: source.to_path_buf(),
        regions,
        out: out.to_path_buf(),
        allow_revision: Some(rev.to_string()),
        lenient: false,
    }
}

fn id_of(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>()[..24]
        .to_string()
}

#[test]
fn imports_a_valid_dataset_with_opaque_ids_and_a_separate_provenance_file() {
    let (src, rev) = checkout();
    let out = TempDir::new();
    let target = out.path().join("ds");
    let report = import(&options(
        src.path(),
        &target,
        &rev,
        vec![Region::Br, Region::Eu, Region::Us],
    ))
    .unwrap();
    assert!(report.written);
    assert_eq!(validate(&target).unwrap(), vec![]);

    let ds = Dataset::load(&target).unwrap();
    assert_eq!(ds.manifest.classes, ["plate"]);
    assert_eq!(ds.manifest.count, 4); // AAA1111, CCC3333, eu1 (eu1copy is a duplicate), us1
    let original = fs::read(src.path().join("endtoend/br/AAA1111.jpg")).unwrap();
    let id = id_of(&original);
    let sample = ds
        .samples
        .iter()
        .find(|s| s.id == id)
        .expect("sample named by the hash of its bytes");
    assert_eq!(sample.split, Split::Test);
    assert_eq!(sample.objects.len(), 2);
    assert_eq!(sample.objects[1].text.as_deref(), Some("BBB2222"));
    assert_eq!(sample.objects[0].bbox, [10.0, 10.0, 30.0, 12.0]);
    assert_eq!(sample.meta.as_ref().unwrap()["region"], "br");
    assert_eq!((sample.width, sample.height), (100, 60));
    assert_eq!(
        fs::read(target.join(&sample.image)).unwrap(),
        original,
        "image bytes are copied, not re-encoded"
    );

    let samples_text = fs::read_to_string(target.join("samples.jsonl")).unwrap();
    // Plate texts may equal file stems (br names files after the plate), so look for file names.
    for name in [
        "AAA1111.jpg",
        "CCC3333.jpg",
        "eu1.jpg",
        "us1.jpg",
        "endtoend",
    ] {
        assert!(
            !samples_text.contains(name),
            "{name} leaked into samples.jsonl"
        );
    }
    let provenance: Vec<Provenance> = read_jsonl(&target.join("provenance.jsonl")).unwrap();
    assert_eq!(provenance.len(), 4);
    let p = provenance.iter().find(|p| p.id == id).unwrap();
    assert_eq!(
        (p.source.as_str(), p.region.as_str(), p.revision.as_str()),
        ("endtoend/br/AAA1111.jpg", "br", rev.as_str())
    );
}

#[test]
fn reports_every_anomaly_without_hiding_any() {
    let (src, rev) = checkout();
    let out = TempDir::new();
    let report = import(&options(
        src.path(),
        &out.path().join("ds"),
        &rev,
        vec![Region::Br, Region::Eu, Region::Us],
    ))
    .unwrap();
    assert_eq!(
        report.unmatched_images,
        ["endtoend/br/CCC3333.jpg", "endtoend/eu/eu2.jpg"]
    );
    assert_eq!(report.unmatched_annotations, ["endtoend/eu/eu3.txt"]);
    assert_eq!(report.duplicates.len(), 1);
    assert_eq!(report.duplicates[0].skipped, "endtoend/eu/eu1copy.jpg");
    assert_eq!(
        report.duplicates[0].kept,
        id_of(&fs::read(src.path().join("endtoend/eu/eu1.jpg")).unwrap())
    );
    assert_eq!(report.name_mismatches.len(), 1);
    assert_eq!(report.name_mismatches[0].annotated, "CCC3333.png");
    assert_eq!(
        (report.regions["br"].images, report.regions["br"].plates),
        (2, 3)
    );
    assert_eq!(report.regions["eu"].images, 1);
}

#[test]
fn a_region_selects_only_its_directory() {
    let (src, rev) = checkout();
    let out = TempDir::new();
    let report = import(&options(
        src.path(),
        &out.path().join("ds"),
        &rev,
        vec![Region::Us],
    ))
    .unwrap();
    assert_eq!(report.imported, 1);
    assert!(report.unmatched_images.is_empty());
}

/// The benchmark holds a stem with two different photographs, a jpg and a png, and the
/// annotation names the png: its box is the png's plate.
#[test]
fn an_annotation_is_paired_with_the_image_it_names() {
    let (src, rev) = checkout();
    let out = TempDir::new();
    let target = out.path().join("ds");
    import(&options(src.path(), &target, &rev, vec![Region::Br])).unwrap();
    let png = fs::read(src.path().join("endtoend/br/CCC3333.png")).unwrap();
    let ds = Dataset::load(&target).unwrap();
    let sample = ds
        .samples
        .iter()
        .find(|s| s.objects[0].text.as_deref() == Some("CCC3333"))
        .unwrap();
    assert_eq!(sample.id, id_of(&png));
    assert_eq!(fs::read(target.join(&sample.image)).unwrap(), png);
    assert_eq!(validate(&target).unwrap(), vec![]);
    let provenance: Vec<Provenance> = read_jsonl(&target.join("provenance.jsonl")).unwrap();
    let p = provenance.iter().find(|p| p.id == sample.id).unwrap();
    assert_eq!(p.source, "endtoend/br/CCC3333.png");
}

#[test]
fn refuses_an_unexpected_revision_unless_it_is_allowed() {
    let (src, _) = checkout();
    let out = TempDir::new();
    let mut opts = options(
        src.path(),
        &out.path().join("ds"),
        "unused",
        vec![Region::Us],
    );
    opts.allow_revision = None;
    let err = import(&opts).unwrap_err();
    assert!(err.downcast_ref::<anpr::Rejected>().is_some(), "{err:#}");
    assert!(!out.path().join("ds").exists());
}

#[test]
fn refuses_a_non_empty_output_directory() {
    let (src, rev) = checkout();
    let out = TempDir::new();
    fs::write(out.path().join("stray"), b"x").unwrap();
    assert!(import(&options(src.path(), out.path(), &rev, vec![Region::Us])).is_err());
}

#[test]
fn far_out_of_bounds_boxes_block_the_import_unless_lenient_and_are_never_clipped() {
    let (src, _) = checkout();
    put(src.path(), "endtoend/us/us2.jpg", &jpeg(100, 60, 7));
    put(
        src.path(),
        "endtoend/us/us2.txt",
        (annotation("us2.jpg", [90, 10, 30, 10], "OUT")
            + &annotation("us2.jpg", [1, 1, 20, 10], "IN"))
            .as_bytes(),
    );
    git(src.path(), &["add", "-A"]);
    git(src.path(), &["commit", "-q", "-m", "more"]);
    let rev = git(src.path(), &["rev-parse", "HEAD"]);

    let out = TempDir::new();
    let target = out.path().join("ds");
    let report = import(&options(src.path(), &target, &rev, vec![Region::Us])).unwrap();
    assert!(!report.written);
    assert_eq!(report.out_of_bounds.len(), 1);
    assert!(!report.out_of_bounds[0].dropped);
    assert!(!target.exists());

    let mut lenient = options(src.path(), &target, &rev, vec![Region::Us]);
    lenient.lenient = true;
    let report = import(&lenient).unwrap();
    assert!(report.written);
    assert!(report.out_of_bounds[0].dropped);
    let ds = Dataset::load(&target).unwrap();
    let kept: Vec<_> = ds
        .samples
        .iter()
        .flat_map(|s| s.objects.iter())
        .filter_map(|o| o.text.clone())
        .collect();
    assert!(
        kept.contains(&"IN".to_string()) && !kept.contains(&"OUT".to_string()),
        "{kept:?}"
    );
    assert_eq!(validate(&target).unwrap(), vec![]);
    let touched = ds
        .samples
        .iter()
        .find(|s| s.meta.as_ref().unwrap().contains_key("annotations_dropped"))
        .unwrap();
    assert_eq!(touched.meta.as_ref().unwrap()["annotations_dropped"], "1");
}

#[test]
fn a_box_overhanging_by_a_pixel_is_clipped_kept_and_recorded() {
    let (src, _) = checkout();
    put(src.path(), "endtoend/br/edge.jpg", &jpeg(100, 60, 3));
    put(
        src.path(),
        "endtoend/br/edge.txt",
        annotation("edge.jpg", [-1, 30, 40, 12], "EDG1234").as_bytes(),
    );
    git(src.path(), &["add", "-A"]);
    git(src.path(), &["commit", "-q", "-m", "edge"]);
    let rev = git(src.path(), &["rev-parse", "HEAD"]);

    let out = TempDir::new();
    let target = out.path().join("ds");
    let report = import(&options(src.path(), &target, &rev, vec![Region::Br])).unwrap();
    assert!(report.written, "{report:?}");
    assert!(report.out_of_bounds.is_empty());
    assert_eq!(report.clipped.len(), 1);
    let ds = Dataset::load(&target).unwrap();
    let edge = ds
        .samples
        .iter()
        .flat_map(|s| s.objects.iter())
        .find(|o| o.text.as_deref() == Some("EDG1234"))
        .unwrap();
    assert_eq!(edge.bbox, [0.0, 30.0, 39.0, 12.0]);
    assert_eq!(validate(&target).unwrap(), vec![]);
}

#[test]
fn an_export_without_git_names_its_revision_in_a_file() {
    let (src, rev) = checkout();
    fs::remove_dir_all(src.path().join(".git")).unwrap();
    let out = TempDir::new();
    let err = import(&options(
        src.path(),
        &out.path().join("a"),
        &rev,
        vec![Region::Br],
    ))
    .unwrap_err();
    assert!(err.to_string().contains("REVISION"), "{err}");
    put(src.path(), "REVISION", format!("{rev}\n").as_bytes());
    let report = import(&options(
        src.path(),
        &out.path().join("b"),
        &rev,
        vec![Region::Br],
    ))
    .unwrap();
    assert!(report.written);
    assert_eq!(report.revision, rev);
}
