//! Frozen safe integer/mixed forward floor-division literals. These are opt-in requests,
//! independent of the default schedule and existing floating-floor/control row identities.

use super::{WorkItem, fmod_f64};
use crate::benchmark::timing::literal::{Literal, Pattern};
use crate::worker::{TimingPattern, TimingScope};

const PAIRS: [[&str; 2]; 6] = [
    ["i8", "i16"],
    ["i16", "i32"],
    ["i32", "i64"],
    ["u8", "i16"],
    ["i32", "f32"],
    ["i64", "f64"],
];

pub(super) fn grid(scopes: &[TimingScope]) -> Vec<WorkItem> {
    if !scopes.contains(&TimingScope::ForwardWarm) {
        return Vec::new();
    }
    let templates = fmod_f64::remainder_integer_grid(&[TimingScope::ForwardWarm]);
    let mut items: Vec<_> = templates
        .iter()
        .cloned()
        .map(|mut item| {
            item.case_id = item.case_id.replacen("remainder-", "div_floor-", 1);
            item.operation = "div_floor";
            item.class_name = "div_floor-integer-literal";
            item
        })
        .collect();
    let varied: Vec<_> = templates
        .iter()
        .filter(|item| {
            item.case_id.starts_with("remainder-i32-")
                && item.case_id.contains("-varied-")
                && !item.case_id.contains("-transposed")
        })
        .collect();
    for pair in PAIRS {
        for dtypes in [pair, [pair[1], pair[0]]] {
            for template in &varied {
                let layout = template.case_id.split('-').nth(3).unwrap();
                items.push(row(dtypes, layout, template));
            }
            for (name, left_scalar) in [("left0", true), ("right0", false)] {
                for workers in [1, 4] {
                    let mut template = WorkItem::base(String::new(), "div_floor", "");
                    template.workers = workers;
                    template.rank_a = u8::from(!left_scalar);
                    template.rank_b = u8::from(left_scalar);
                    template.dims_a = if left_scalar { [1; 3] } else { [9, 1, 1] };
                    template.dims_b = if left_scalar { [9, 1, 1] } else { [1; 3] };
                    items.push(row(dtypes, name, &template));
                }
            }
        }
    }
    items.extend(storage_rows());
    items
}

fn storage_rows() -> Vec<WorkItem> {
    let mut items = Vec::new();
    for dtypes in [
        ["i32", "i32"],
        ["i64", "i64"],
        ["i32", "f32"],
        ["f32", "i32"],
        ["i64", "f64"],
        ["f64", "i64"],
    ] {
        for (name, rank, dimensions) in [
            ("offset33", 1, [33, 1, 1]),
            ("transpose3x11", 2, [3, 11, 1]),
        ] {
            for workers in [1, 4] {
                let mut template = WorkItem::base(String::new(), "div_floor", "");
                template.workers = workers;
                template.rank_a = rank;
                template.rank_b = rank;
                template.dims_a = dimensions;
                template.dims_b = dimensions;
                let mut item = row(dtypes, name, &template);
                item.literal = item.literal.map(|literal| {
                    if rank == 1 {
                        literal.offset()
                    } else {
                        literal.transposed()
                    }
                });
                items.push(item);
            }
        }
    }
    items
}

pub(super) fn backward_grid() -> Vec<WorkItem> {
    grid(&[TimingScope::ForwardWarm])
        .into_iter()
        .filter(|item| {
            ["i32-f32", "f32-i32", "i64-f64", "f64-i64"]
                .iter()
                .any(|pair| item.case_id.contains(pair))
                && !item.case_id.contains("offset33")
                && !item.case_id.contains("transpose3x11")
        })
        .map(|mut item| {
            item.case_id = item.case_id.replacen("-fw-", "-fb-", 1);
            item.scope = TimingScope::ForwardBackward;
            item.tracking = if item.case_id.starts_with("div_floor-f") {
                1
            } else {
                2
            };
            item
        })
        .collect()
}

fn row(dtypes: [&'static str; 2], layout: &str, template: &WorkItem) -> WorkItem {
    let grant = if template.workers == 1 {
        "serial"
    } else {
        "workers4"
    };
    WorkItem {
        case_id: format!(
            "div_floor-{}-{}-fw-{layout}-varied-{grant}",
            dtypes[0], dtypes[1]
        ),
        operation: "div_floor",
        class_name: "div_floor-integer-mixed-literal",
        tracking: 0,
        literal: Some(Literal::new(
            dtypes,
            Pattern::Fmod(TimingPattern::FmodVaried),
            3,
        )),
        ..template.clone()
    }
}

#[cfg(test)]
mod tests;
