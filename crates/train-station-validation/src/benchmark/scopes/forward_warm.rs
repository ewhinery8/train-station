//! Single-row timing grids scheduled only for the warm forward scope: irregular layouts, repeated
//! and changing shapes, packed GEMM, projections, add bandwidth, owner fan-out and softmax axes.

use super::families::{SOFTMAX_LAST, SOFTMAX_OUTER};
use super::grids::add_bandwidth_grid;
use super::projection::{packed_gemm_grid, projection_bench};
use super::{WorkItem, owner_item};
use crate::worker::TimingPattern;

pub(super) fn forward_warm_rows() -> Vec<WorkItem> {
    let mut items = Vec::new();
    items.push(WorkItem {
        workers: 1,
        rank_a: 2,
        dims_a: [64, 64, 1],
        rank_b: 2,
        dims_b: [64, 64, 1],
        pattern: TimingPattern::Transposed,
        ..WorkItem::base("add-transposed64-serial".to_string(), "add", "irregular")
    });
    items.push(WorkItem {
        workers: 1,
        rank_a: 2,
        dims_a: [8, 2, 1],
        rank_b: 2,
        dims_b: [8, 2, 1],
        pattern: TimingPattern::AlternatingEqualShape,
        ..WorkItem::base(
            "add-repeated8x2-serial".to_string(),
            "add",
            "repeated-shape",
        )
    });
    items.push(WorkItem {
        workers: 1,
        rank_a: 2,
        dims_a: [8, 2, 1],
        rank_b: 2,
        dims_b: [8, 2, 1],
        pattern: TimingPattern::AlternatingShape,
        ..WorkItem::base(
            "add-changing8x2-2x8-serial".to_string(),
            "add",
            "changing-shape",
        )
    });
    items.extend(packed_gemm_grid());
    items.extend(projection_bench());
    items.extend(add_bandwidth_grid());
    items.push(owner_item("add-tiny-one-owner", 1, "one-owner"));
    items.push(owner_item("add-tiny-concurrent", 2, "concurrent"));
    items.push(owner_item("add-tiny-all-owners", u32::MAX, "all-owners"));
    items.push(owner_item("add-tiny-owners-24", 24, "owners-24"));
    items.push(owner_item("add-tiny-owners-48", 48, "owners-48"));
    items.push(WorkItem {
        workers: 1,
        rank_a: 2,
        dims_a: [64, 64, 1],
        pattern: TimingPattern::Transposed,
        ..WorkItem::base("relu-transposed64-serial".into(), "relu", "strided")
    });
    items.push(WorkItem {
        workers: 1,
        rank_a: 2,
        dims_a: [1024, 17, 1],
        attributes: &SOFTMAX_LAST,
        ..WorkItem::base(
            "softmax-axis-last-1024x17-serial".into(),
            "softmax",
            "axis-last",
        )
    });
    items.push(WorkItem {
        workers: 1,
        rank_a: 2,
        dims_a: [1024, 17, 1],
        attributes: &SOFTMAX_OUTER,
        ..WorkItem::base(
            "softmax-axis-outer-1024x17-serial".into(),
            "softmax",
            "axis-outer",
        )
    });

    items
}
