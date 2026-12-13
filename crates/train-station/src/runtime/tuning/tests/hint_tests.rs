//! The team-byte hint and shape buckets.

use super::super::candidates::{Hint, shortlist};
use super::super::record::Candidate;
use super::super::subject::{Order, Proposed};
use crate::kernel::SelectionKind;
use crate::runtime::tuning::tests::kit_tests_support::{
    BASE, FAST, eager, probe, runtime_with, tune,
};

#[test]
fn the_hint_waits_for_three_sessions_and_stays_inside_its_bounds() {
    let runtime = runtime_with(vec![BASE, FAST], eager());
    assert_eq!(runtime.tuning_stats().team_bytes_kib(), 64);

    // Tiny tensors: the winner moved a few hundred bytes per worker.
    for (session, numel) in [64usize, 128, 256].into_iter().enumerate() {
        tune(&runtime, numel, 300);
        let hint = runtime.tuning_stats().team_bytes_kib();
        if session < 2 {
            assert_eq!(hint, 64, "after {} sessions", session + 1);
        } else {
            assert_eq!(hint, 16, "the median is clamped to the 16 KiB floor");
        }
    }

    // Huge tensors: megabytes per worker, clamped to the 4 MiB ceiling.
    for numel in [1usize << 20, (1 << 20) + 64, (1 << 20) + 128] {
        tune(&runtime, numel, 300);
    }
    let hint = runtime.tuning_stats().team_bytes_kib();
    assert_eq!(hint, 4096, "the median is clamped to the 4 MiB ceiling");
    let stats = runtime.tuning_stats();
    assert_eq!(stats.measured(), 6);
}

#[test]
fn similar_shapes_share_a_bucket_that_only_proposes() {
    let runtime = runtime_with(vec![BASE, FAST], eager());
    tune(&runtime, 40, 300);
    assert_eq!(runtime.tuning_stats().buckets(), 1);

    // 64 and 40 share ceil(log2) = 6; 4096 does not.
    let before = runtime.tuning_stats().sessions();
    let path = crate::runtime::tuning::tests::kit_tests_support::last(&probe::<0>(&runtime, 64));
    assert_eq!(
        path.selection(),
        SelectionKind::Analytical,
        "a bucket never installs: the new exact key has no record"
    );

    tune(&runtime, 64, 300);
    assert_eq!(
        runtime.tuning_stats().sessions(),
        before + 1,
        "it earned its own session"
    );
    assert_eq!(
        runtime.tuning_stats().buckets(),
        1,
        "the same winner in the same bucket"
    );

    tune(&runtime, 4096, 300);
    assert_eq!(runtime.tuning_stats().buckets(), 2);
}

#[test]
fn a_bucket_hint_survives_the_shortlist_bound_without_becoming_a_decision() {
    let candidate = |ordinal: u8, tile: u16| Candidate {
        kernel_index: 0,
        ordinal,
        configuration: crate::runtime::tuning::tests::kit_tests_support::configuration_with_tile(
            tile,
        ),
    };
    let proposed = |count: u8| Proposed {
        candidates: (0..count)
            .map(|ordinal| candidate(ordinal, u16::from(ordinal)))
            .collect(),
        incumbent: 0,
        omitted: 0,
        order: Order::Given,
    };

    let plain = shortlist(proposed(10), (4, &[])).expect("a list");
    assert_eq!(plain.candidates.len(), 4);
    assert!(
        plain.candidates.iter().all(|entry| entry.ordinal < 4),
        "without a hint the bound cuts the tail"
    );

    let hint = Hint {
        kernel_index: 0,
        parameters: candidate(9, 9).configuration.parameters(),
    };
    let hinted = shortlist(proposed(10), (4, &[hint])).expect("a list");
    assert_eq!(hinted.candidates.len(), 4);
    assert_eq!(hinted.candidates[0].ordinal, 0, "the incumbent stays first");
    assert!(
        hinted.candidates.iter().any(|entry| entry.ordinal == 9),
        "the hinted schedule is proposed"
    );
    assert_eq!(hinted.omitted, plain.omitted);
}
