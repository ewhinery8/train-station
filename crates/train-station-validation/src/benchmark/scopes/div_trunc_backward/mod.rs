//! Finite plain rounded-division backward requests, separate from the frozen forward panel.

use crate::benchmark::scopes::WorkItem;
use crate::benchmark::timing::literal::{Literal, Pattern};
use crate::worker::TimingScope;

type Shape = (u8, [u32; 3]);

/// Complete plain layout panel, including both orders and scalar-result boundaries.
fn layouts(count: u32) -> Vec<(&'static str, [Shape; 2])> {
    let vector = (1, [count, 1, 1]);
    let single = (1, [1; 3]);
    let scalar = (0, [1; 3]);
    vec![
        ("vv", [vector, vector]),
        ("v1", [vector, single]),
        ("1v", [single, vector]),
        ("vz", [vector, scalar]),
        ("zv", [scalar, vector]),
        ("row", [(2, [3, 1, 1]), (2, [1, count, 1])]),
        ("column", [(2, [1, count, 1]), (2, [3, 1, 1])]),
    ]
}

pub(super) fn grid() -> Vec<WorkItem> {
    let mut shapes = Vec::new();
    for count in [17, 65_537] {
        shapes.extend(
            layouts(count)
                .into_iter()
                .map(|(name, pair)| (name, count, pair)),
        );
    }
    for (name, pair) in [
        ("zz", [(0, [1; 3]), (0, [1; 3])]),
        ("11", [(1, [1; 3]), (1, [1; 3])]),
        ("z1", [(0, [1; 3]), (1, [1; 3])]),
        ("1z", [(1, [1; 3]), (0, [1; 3])]),
    ] {
        shapes.push((name, 1, pair));
    }

    let mut rows = Vec::new();
    for dtype in ["f32", "f64"] {
        for &(name, count, [left, right]) in &shapes {
            for (label, pattern) in [
                ("varied", Pattern::TruncVaried),
                ("mixed", Pattern::TruncMixed),
            ] {
                for tracking in 1..=3 {
                    for workers in [1, 4] {
                        rows.push(WorkItem {
                            scope: TimingScope::ForwardBackward,
                            workers,
                            rank_a: left.0,
                            dims_a: left.1,
                            rank_b: right.0,
                            dims_b: right.1,
                            tracking,
                            literal: Some(Literal::new([dtype; 2], pattern, 3)),
                            ..WorkItem::base(
                                format!("div_trunc-bwd-{dtype}-{name}-{label}-n{count}-t{tracking}-w{workers}"),
                                "div_trunc",
                                "div-trunc-backward-literal",
                            )
                        });
                    }
                }
            }
        }
    }
    rows
}

#[cfg(test)]
mod tests;
