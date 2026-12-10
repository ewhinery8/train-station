//! Projection and packed-GEMM timing grids.
use super::WorkItem;
use crate::worker::TimingPattern;

/// Targeted `bmm` and `linear` rows plus the shapes the packed GEMM already times.
pub(super) fn projection_bench() -> Vec<WorkItem> {
    let mut items = Vec::new();
    items.push(WorkItem {
        workers: 1,
        rank_a: 3,
        dims_a: [2, 8, 8],
        rank_b: 3,
        dims_b: [2, 8, 8],
        ..WorkItem::base("bmm-tiny-serial".into(), "bmm", "tiny")
    });
    items.push(WorkItem {
        workers: 0,
        rank_a: 3,
        dims_a: [4, 256, 64],
        rank_b: 3,
        dims_b: [4, 64, 128],
        ..WorkItem::base("bmm-large-pooled".into(), "bmm", "large")
    });
    for (name, rows, k, cols) in [
        ("below", 5u32, 7, 15),
        ("exact", 6, 8, 16),
        ("above", 7, 9, 17),
    ] {
        items.push(WorkItem {
            workers: 1,
            rank_a: 3,
            dims_a: [1, rows, k],
            rank_b: 3,
            dims_b: [1, k, cols],
            ..WorkItem::base(format!("bmm-tile-{name}-serial"), "bmm", "boundary")
        });
        items.push(WorkItem {
            workers: 1,
            rank_a: 2,
            dims_a: [rows, k, 1],
            rank_b: 2,
            dims_b: [cols, k, 1],
            ..WorkItem::base(format!("linear-tile-{name}-serial"), "linear", "boundary")
        });
    }
    items.push(WorkItem {
        workers: 1,
        rank_a: 2,
        dims_a: [8, 8, 1],
        rank_b: 2,
        dims_b: [8, 8, 1],
        ..WorkItem::base("linear-tiny-serial".into(), "linear", "tiny")
    });
    items.push(WorkItem {
        workers: 0,
        rank_a: 2,
        dims_a: [256, 64, 1],
        rank_b: 2,
        dims_b: [128, 64, 1],
        ..WorkItem::base("linear-large-pooled".into(), "linear", "large")
    });
    items.push(WorkItem {
        workers: 1,
        rank_a: 2,
        dims_a: [64, 64, 1],
        rank_b: 2,
        dims_b: [64, 64, 1],
        pattern: TimingPattern::Transposed,
        ..WorkItem::base("linear-strided64-serial".into(), "linear", "strided")
    });
    items
}

/// Square and skinny packed-GEMM shapes. n ∈ {64…4096}, K ∈ {1,64,4096}.
pub(super) fn packed_gemm_grid() -> Vec<WorkItem> {
    let mut items = Vec::new();
    for &n in &[64u32, 128, 256, 512, 1024, 2048, 4096] {
        for &k in &[1u32, 64, 4096] {
            for workers in [1u32, 0] {
                let grant = if workers == 1 { "serial" } else { "pooled" };
                items.push(WorkItem {
                    workers,
                    rank_a: 2,
                    dims_a: [n, k, 1],
                    rank_b: 2,
                    dims_b: [k, n, 1],
                    ..WorkItem::base(
                        format!("matmul-sq{n}-k{k}-{grant}"),
                        "matmul",
                        "packed-gemm",
                    )
                });
            }
        }
        // Skinny: tall-thin and short-wide at K=64.
        items.push(WorkItem {
            workers: 1,
            rank_a: 2,
            dims_a: [n, 64, 1],
            rank_b: 2,
            dims_b: [64, 16, 1],
            ..WorkItem::base(
                format!("matmul-skinny-m{n}-k64-serial"),
                "matmul",
                "packed-gemm-skinny",
            )
        });
    }
    items
}
