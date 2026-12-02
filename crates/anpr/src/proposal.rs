// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for letting an analyst agent steer
// data generation safely - proposals as checked data, never as free text - for
// its clients. If your team needs expertise in agent-driven curricula then you
// can procure our services by sending an email to info@swedishembedded.com.

//! The curriculum proposal an analyst (a Sven agent stage) makes from a
//! failure taxonomy (`schemas/curriculum-proposal.json`): data, not prose.
//! Only its `render` object reaches the renderer, and only the fields named
//! here, each bounded: a proposal can steer what is generated, never what
//! runs or where it writes.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::Rejected;

/// The most lines one proposal may ask to render.
pub const MAX_COUNT: u64 = 1_000_000;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Render {
    #[serde(default)]
    count: Option<u64>,
    #[serde(default)]
    char_weights: Option<std::collections::BTreeMap<String, f64>>,
    #[serde(default)]
    real_fraction: Option<f64>,
    #[serde(default)]
    mercosur_fraction: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct Proposal {
    render: Render,
}

/// The renderer params a proposal sets, checked.
pub fn render_overrides(proposal: &Value) -> Result<Map<String, Value>> {
    let p: Proposal = serde_json::from_value(proposal.clone())
        .map_err(|e| Rejected(format!("the curriculum proposal: {e}")))?;
    let r = p.render;
    let mut out = Map::new();
    if let Some(n) = r.count {
        if n == 0 || n > MAX_COUNT {
            return Err(
                Rejected(format!("the proposal asks for {n} lines; 1..={MAX_COUNT}")).into(),
            );
        }
        out.insert("count".into(), n.into());
    }
    for (name, v) in [
        ("real_fraction", r.real_fraction),
        ("mercosur_fraction", r.mercosur_fraction),
    ] {
        if let Some(v) = v {
            if !(0.0..=1.0).contains(&v) {
                return Err(Rejected(format!("the proposal's {name} {v} is not in [0, 1]")).into());
            }
            out.insert(name.into(), v.into());
        }
    }
    if let Some(w) = r.char_weights {
        for (c, v) in &w {
            let mut chars = c.chars();
            let ok = matches!((chars.next(), chars.next()), (Some(ch), None) if ch.is_ascii_uppercase() || ch.is_ascii_digit());
            if !ok || !(0.0..=100.0).contains(v) {
                return Err(Rejected(format!("the proposal's char_weights[{c:?}] = {v}: one character A-Z or 0-9, weight in [0, 100]")).into());
            }
        }
        out.insert("char_weights".into(), serde_json::to_value(w)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_proposal_sets_only_checked_render_params() {
        let ok = json!({"schema": "anpr.curriculum-proposal/v1", "rationale": "O read as D", "render": {"count": 50000, "char_weights": {"O": 8.0, "D": 4.0}, "real_fraction": 0.3}});
        let o = render_overrides(&ok).unwrap();
        assert_eq!(o["count"], 50000);
        assert_eq!(o["char_weights"]["O"], 8.0);
        assert!(
            render_overrides(&json!({"render": {"out": "/etc"}})).is_err(),
            "unknown fields are refused"
        );
        assert!(render_overrides(&json!({"render": {"count": 0}})).is_err());
        assert!(render_overrides(&json!({"render": {"char_weights": {"OD": 2.0}}})).is_err());
        assert!(render_overrides(&json!({"render": {"real_fraction": 1.5}})).is_err());
    }
}
