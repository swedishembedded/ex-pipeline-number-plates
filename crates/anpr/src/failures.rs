// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for turning a model's mistakes into
// the training data that fixes them for its clients. If your team needs
// expertise in failure analysis and curriculum design then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The failure taxonomy of a recognizer's readings (truth beside prediction,
//! one JSON line each, as `brain/train`'s `recognizer_eval` writes them):
//! exact-match rate, errors by position, the most frequent character
//! confusions, each character's error rate where it was meant, length errors
//! and how confident the misreads were. It is computed on a development split,
//! never on the benchmark, and it is what a curriculum proposal is made from.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
struct Reading {
    truth: String,
    predicted: String,
    #[serde(default)]
    confidence: f32,
}

/// One confusion: what was meant, what was read, how often.
#[derive(Debug, Serialize, PartialEq)]
pub struct Confusion {
    pub truth: char,
    pub read: char,
    pub count: usize,
}

/// The taxonomy.
#[derive(Debug, Serialize)]
pub struct Taxonomy {
    pub lines: usize,
    pub exact: usize,
    pub accuracy: f64,
    /// Substitutions by position, for readings of the right length.
    pub errors_by_position: Vec<usize>,
    /// Readings longer (`insertions`) or shorter (`deletions`) than the truth.
    pub insertions: usize,
    pub deletions: usize,
    /// The most frequent substitutions, most frequent first (at most 30).
    pub confusions: Vec<Confusion>,
    /// Each character's substitution rate where it was meant (characters seen at least 5 times).
    pub char_error_rate: BTreeMap<char, f64>,
    /// Misreads by the reading's lowest character confidence: [<0.5, <0.9, >=0.9].
    pub misread_confidence: [usize; 3],
}

/// The taxonomy of the readings file `path`.
pub fn taxonomy(path: &Path) -> Result<Taxonomy> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let readings: Vec<Reading> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()
        .with_context(|| format!("parsing {}", path.display()))?;
    let mut t = Taxonomy {
        lines: readings.len(),
        exact: 0,
        accuracy: 0.0,
        errors_by_position: Vec::new(),
        insertions: 0,
        deletions: 0,
        confusions: Vec::new(),
        char_error_rate: BTreeMap::new(),
        misread_confidence: [0; 3],
    };
    let mut pairs: BTreeMap<(char, char), usize> = BTreeMap::new();
    let mut seen: BTreeMap<char, (usize, usize)> = BTreeMap::new();
    for r in &readings {
        let (truth, read): (Vec<char>, Vec<char>) =
            (r.truth.chars().collect(), r.predicted.chars().collect());
        if truth == read {
            t.exact += 1;
        } else {
            let bucket = if r.confidence < 0.5 {
                0
            } else if r.confidence < 0.9 {
                1
            } else {
                2
            };
            t.misread_confidence[bucket] += 1;
        }
        match read.len().cmp(&truth.len()) {
            std::cmp::Ordering::Greater => t.insertions += 1,
            std::cmp::Ordering::Less => t.deletions += 1,
            std::cmp::Ordering::Equal => {
                if t.errors_by_position.len() < truth.len() {
                    t.errors_by_position.resize(truth.len(), 0);
                }
                for (i, (&a, &b)) in truth.iter().zip(&read).enumerate() {
                    let e = seen.entry(a).or_default();
                    e.0 += 1;
                    if a != b {
                        e.1 += 1;
                        t.errors_by_position[i] += 1;
                        *pairs.entry((a, b)).or_default() += 1;
                    }
                }
            }
        }
    }
    t.accuracy = if t.lines == 0 {
        0.0
    } else {
        t.exact as f64 / t.lines as f64
    };
    let mut confusions: Vec<Confusion> = pairs
        .into_iter()
        .map(|((truth, read), count)| Confusion { truth, read, count })
        .collect();
    confusions.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then(a.truth.cmp(&b.truth))
            .then(a.read.cmp(&b.read))
    });
    confusions.truncate(30);
    t.confusions = confusions;
    t.char_error_rate = seen
        .into_iter()
        .filter(|(_, (n, _))| *n >= 5)
        .map(|(c, (n, e))| (c, e as f64 / n as f64))
        .collect();
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_taxonomy_counts_positions_confusions_and_lengths() {
        let dir = std::env::temp_dir().join(format!("anpr-failures-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("readings.jsonl");
        let lines = [
            r#"{"truth":"OBC1234","predicted":"DBC1234","confidence":0.95}"#,
            r#"{"truth":"OXY5678","predicted":"DXY5678","confidence":0.4}"#,
            r#"{"truth":"ABC1234","predicted":"ABC1234","confidence":0.99}"#,
            r#"{"truth":"ABC1234","predicted":"ABC12344","confidence":0.7}"#,
        ];
        std::fs::write(&file, lines.join("\n")).unwrap();
        let t = taxonomy(&file).unwrap();
        assert_eq!((t.lines, t.exact, t.insertions, t.deletions), (4, 1, 1, 0));
        assert_eq!(t.errors_by_position[0], 2);
        assert_eq!(
            t.confusions[0],
            Confusion {
                truth: 'O',
                read: 'D',
                count: 2
            }
        );
        assert_eq!(t.misread_confidence, [1, 1, 1]);
        std::fs::remove_dir_all(&dir).ok();
    }
}
