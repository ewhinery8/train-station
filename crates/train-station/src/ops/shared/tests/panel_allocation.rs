//! Multi-block row panels must not allocate, and must match the scalar lane tree.

use std::cell::Cell;

use crate::layout::Layout;
use crate::ops::shared::canonical;
use crate::ops::shared::canonical::sum_axes::ReduceAxes;
use crate::ops::shared::canonical::sum_map::{NegateBody, SumMap};
use crate::ops::shared::canonical::sum_to::SumWork;
use crate::ops::shared::canonical::{BLOCK, LeafKind};
use crate::tests::Arm;

thread_local! {
    static STATS: Cell<[usize; 3]> = const { Cell::new([0; 3]) };
}

pub(in super::super) fn stat(slot: usize) {
    STATS.with(|cell| {
        let mut value = cell.get();
        value[slot] += 1;
        cell.set(value);
    });
}

fn take_stats() -> [usize; 3] {
    STATS.with(|cell| cell.replace([0; 3]))
}

#[test]
fn multi_block_panels_allocate_nothing() {
    check(1024, 512, false);
    check(1025, 512, true);
    check(2048, 512, true);
    check(1025, 136, true);
}

fn check(rows: usize, destinations: usize, multi_block: bool) {
    assert_eq!(rows.div_ceil(BLOCK) > 1, multi_block);
    let mut source = vec![0.0f32; rows * destinations];
    for (index, value) in source.iter_mut().enumerate() {
        *value = if index % 64 == 0 {
            -0.0
        } else {
            ((index % 19) as f32 - 8.0) * 0.125
        };
    }

    let layout = Layout::from_shape(&[rows, destinations], 4).expect("layout");
    let axes = ReduceAxes::build(&[rows, destinations], &[destinations], 1);
    let mut destination = vec![0.0f32; destinations];
    let mut job = SumWork {
        source: source.as_ptr().cast(),
        destination: destination.as_mut_ptr(),
        layout: &layout,
        dest_stride: axes.destination_stride(&layout),
        axes,
        map: SumMap::negate(),
        per_destination: rows,
        destination_count: destinations,
        single: false,
        packed: false,
        seed_repeat: false,
        uniform: false,
        kind: LeafKind::Scalar,
        panic_after_admit: false,
    };

    let expect: Vec<u32> = (0..destinations)
        .map(|index| canonical::sum_leaf::row_all(NegateBody, &job, index).to_bits())
        .collect();

    let mut baseline = None;
    each_kind(|kind| {
        job.kind = kind;
        let _ = take_stats();

        let arm = Arm::new();
        canonical::sum_leaf::write_rows(NegateBody, &job, 0, destinations);
        let hits = arm.hits();
        drop(arm);

        assert_eq!(hits, 0, "rows {rows} destinations {destinations}");
        let stats = take_stats();
        let panels = destinations.div_ceil(canonical::sum_leaf::PANEL);
        if multi_block {
            assert_eq!(stats, [1, panels, 1]);
        } else {
            assert_eq!(stats, [0, 0, 0]);
        }

        let bits: Vec<u32> = destination.iter().copied().map(f32::to_bits).collect();
        assert_eq!(bits, expect);

        match baseline {
            None => baseline = Some(bits),
            Some(ref previous) => assert_eq!(previous, &bits),
        }
    });
}

fn each_kind(mut body: impl FnMut(LeafKind)) {
    body(LeafKind::Scalar);

    let host = LeafKind::host();
    if matches!(host, LeafKind::Sse | LeafKind::Avx2 | LeafKind::Avx512) {
        body(LeafKind::Sse);
    }
    if matches!(host, LeafKind::Avx2 | LeafKind::Avx512) {
        body(LeafKind::Avx2);
    }
    if host == LeafKind::Avx512 {
        body(LeafKind::Avx512);
    }
}
