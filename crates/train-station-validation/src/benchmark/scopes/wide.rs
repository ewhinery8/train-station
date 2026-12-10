//! F64-matrix timing rows beyond the generic tiny / skinny / large classes:
//! lane and tile boundaries, an irregular layout, GEMM tile edges, a strided reduction and
//! the row-bias backward whose `sum_to` has no vector panel for F64.

use super::WorkItem;
use crate::worker::{TimingPattern, TimingScope};

/// Element counts around the 512-element (4096-byte) tile and the 4 and 8 lane widths.
const TILE_COUNTS: [u32; 5] = [7, 9, 511, 512, 513];

/// F64 boundary and irregular rows; the F32 twins carry the `bias` pair for the `sum_to` ratio.
pub(super) fn f64_grid(scopes: &[TimingScope]) -> Vec<WorkItem> {
    let mut items = Vec::new();
    if scopes.contains(&TimingScope::ForwardWarm) {
        items.extend(lane_and_tile_boundary_rows());
        items.extend(team_boundary_rows());
        items.extend(transposed_rows());
        items.extend(matmul_tile_rows());
        items.extend(packed_gemm_rows());
        items.extend(gemv_and_long_k_rows());
        items.extend(cast_size_rows());
    }
    if scopes.contains(&TimingScope::ForwardBackward) {
        items.extend(row_bias_backward_rows());
    }
    items
}

fn lane_and_tile_boundary_rows() -> Vec<WorkItem> {
    let mut items = Vec::new();
    for operation in ["add_f64", "mul_f64", "div_f64"] {
        for count in TILE_COUNTS {
            items.push(WorkItem {
                workers: 1,
                dims_a: [count, 1, 1],
                rank_b: 1,
                dims_b: [count, 1, 1],
                ..WorkItem::base(
                    format!("{operation}-boundary-n{count}-serial"),
                    operation,
                    "boundary",
                )
            });
        }
    }
    items
}

/// The 64 KiB-per-worker team cap reads issued bytes: F64 reaches a 2-worker team at half the
/// element count of F32. These rows time the same byte sizes in both dtypes.
fn team_boundary_rows() -> Vec<WorkItem> {
    let mut items = Vec::new();
    for (operation, counts) in [
        ("add_f64", [4096u32, 8192, 16384, 32768, 65536]),
        ("add", [8192, 16384, 32768, 65536, 131072]),
    ] {
        for count in counts {
            items.push(WorkItem {
                workers: 0,
                dims_a: [count, 1, 1],
                rank_b: 1,
                dims_b: [count, 1, 1],
                ..WorkItem::base(
                    format!("{operation}-team-n{count}-pooled"),
                    operation,
                    "team-boundary",
                )
            });
        }
    }
    items
}

fn transposed_rows() -> Vec<WorkItem> {
    let mut items = Vec::new();
    for operation in ["add_f64", "square_f64"] {
        items.push(WorkItem {
            workers: 1,
            rank_a: 2,
            dims_a: [64, 64, 1],
            rank_b: u8::from(operation == "add_f64") * 2,
            dims_b: [64, 64, 1],
            pattern: TimingPattern::Transposed,
            ..WorkItem::base(
                format!("{operation}-transposed64-serial"),
                operation,
                "irregular",
            )
        });
    }
    items.push(WorkItem {
        workers: 1,
        rank_a: 2,
        dims_a: [1024, 1024, 1],
        pattern: TimingPattern::Transposed,
        ..WorkItem::base(
            "sum_f64-transposed1024-serial".into(),
            "sum_f64",
            "irregular",
        )
    });
    items.push(WorkItem {
        workers: 1,
        rank_a: 2,
        dims_a: [1024, 1024, 1],
        pattern: TimingPattern::Transposed,
        ..WorkItem::base("sum-transposed1024-serial".into(), "sum", "irregular")
    });
    items
}

/// AVX2 F64 tile 6x8: below, exact and above the tile in each dimension.
fn matmul_tile_rows() -> Vec<WorkItem> {
    let mut items = Vec::new();
    for (name, rows, k, cols) in [
        ("below", 5u32, 7, 7),
        ("exact", 6, 8, 8),
        ("above", 7, 9, 9),
    ] {
        items.push(WorkItem {
            workers: 1,
            rank_a: 2,
            dims_a: [rows, k, 1],
            rank_b: 2,
            dims_b: [k, cols, 1],
            ..WorkItem::base(
                format!("matmul_f64-tile-{name}-serial"),
                "matmul_f64",
                "boundary",
            )
        });
    }
    items
}

fn packed_gemm_rows() -> Vec<WorkItem> {
    let mut items = Vec::new();
    for &n in &[64u32, 128, 256, 512, 1024] {
        for workers in [1u32, 0] {
            let grant = if workers == 1 { "serial" } else { "pooled" };
            items.push(WorkItem {
                workers,
                rank_a: 2,
                dims_a: [n, 64, 1],
                rank_b: 2,
                dims_b: [64, n, 1],
                ..WorkItem::base(
                    format!("matmul_f64-sq{n}-k64-{grant}"),
                    "matmul_f64",
                    "packed-gemm",
                )
            });
        }
    }
    items
}

/// GEMV and a long K: the shapes where a dgemm library leads most.
fn gemv_and_long_k_rows() -> Vec<WorkItem> {
    vec![
        WorkItem {
            workers: 1,
            rank_a: 2,
            dims_a: [1024, 1024, 1],
            rank_b: 2,
            dims_b: [1024, 1, 1],
            ..WorkItem::base(
                "matmul_f64-gemv1024-serial".into(),
                "matmul_f64",
                "packed-gemm-skinny",
            )
        },
        WorkItem {
            workers: 1,
            rank_a: 2,
            dims_a: [8, 4096, 1],
            rank_b: 2,
            dims_b: [4096, 8, 1],
            ..WorkItem::base(
                "matmul_f64-longk4096-serial".into(),
                "matmul_f64",
                "packed-gemm-skinny",
            )
        },
    ]
}

/// Cast sizes: in cache, around the last-level cache and beyond it.
fn cast_size_rows() -> Vec<WorkItem> {
    let mut items = Vec::new();
    for operation in ["cast_f32_to_f64", "cast_f64_to_f32"] {
        for (name, count) in [("1m", 1_000_000u32), ("16m", 16_000_000)] {
            for workers in [1u32, 0] {
                let grant = if workers == 1 { "serial" } else { "pooled" };
                items.push(WorkItem {
                    workers,
                    dims_a: [count, 1, 1],
                    ..WorkItem::base(
                        format!("{operation}-{name}-{grant}"),
                        operation,
                        "cast-size",
                    )
                });
            }
        }
    }
    items
}

/// The bias gradient of a row broadcast: `sum_to` over 1024 rows. The F32 twin gives the
/// F64/F32 ns-per-element ratio that decides whether F64 `sum_to` needs a vector panel.
fn row_bias_backward_rows() -> Vec<WorkItem> {
    let mut items = Vec::new();
    for operation in ["add_f64", "add"] {
        let prefix = if operation == "add" { "add" } else { "add_f64" };
        items.push(WorkItem {
            scope: TimingScope::ForwardBackward,
            workers: 1,
            rank_a: 2,
            dims_a: [1024, 1024, 1],
            rank_b: 1,
            dims_b: [1024, 1, 1],
            ..WorkItem::base(
                format!("{prefix}-rowbias1024-serial"),
                operation,
                "row-bias",
            )
        });
    }
    items
}
