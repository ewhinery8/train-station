pub(super) mod matmul_tests;
pub(super) mod matmul_whole_tests;
pub(super) mod proposal;
pub(crate) mod proposal_harness;

use super::*;
use crate::layout::Layout;

#[test]
fn issued_traffic_sizes_bandwidth_teams() {
    use super::super::team_budget::{ISSUED_BYTES_PER_WORKER, bandwidth_workers};
    assert_eq!(bandwidth_workers(32 * 12, 4), 1);
    assert_eq!(bandwidth_workers(48, 4), 1);
    assert_eq!(bandwidth_workers(ISSUED_BYTES_PER_WORKER * 2, 4), 2);
    assert_eq!(bandwidth_workers(ISSUED_BYTES_PER_WORKER * 4, 4), 4);
    assert_eq!(bandwidth_workers(ISSUED_BYTES_PER_WORKER * 8, 1), 1);
    assert_eq!(bandwidth_workers(u64::MAX, 24), 4);
}

#[test]
fn wide_teams_leave_a_quarter_of_the_limit() {
    use super::super::team_budget::wide_teams;
    let teams = |limit| wide_teams(limit).collect::<Vec<_>>();

    for limit in [0, 1, 2, 4, 6, 8, 9] {
        assert!(teams(limit).is_empty(), "{limit}");
    }
    assert_eq!(teams(10), [8]);
    assert_eq!(teams(16), [8]);
    assert_eq!(teams(20), [8]);
    assert_eq!(teams(21), [8, 16]);
    assert_eq!(teams(24), [8, 16]);
    assert_eq!(teams(32), [8, 16]);
    assert_eq!(teams(43), [8, 16, 32]);
    assert_eq!(teams(64), [8, 16, 32]);
}

#[test]
fn a_wide_bandwidth_team_needs_its_byte_share() {
    use super::super::team_budget::{BANDWIDTH_TEAM, WIDE_BYTES_PER_WORKER, bandwidth_wide};
    let floor = WIDE_BYTES_PER_WORKER * u64::from(BANDWIDTH_TEAM);

    assert_eq!(bandwidth_wide(floor - 1, 24), None);
    assert_eq!(bandwidth_wide(floor, 24), Some(BANDWIDTH_TEAM));
    assert_eq!(bandwidth_wide(floor, 10), Some(BANDWIDTH_TEAM));
    assert_eq!(bandwidth_wide(u64::MAX, 64), Some(BANDWIDTH_TEAM));
    for limit in [1, 2, 4, 6, 8, 9] {
        assert_eq!(bandwidth_wide(u64::MAX, limit), None, "{limit}");
    }
}

#[test]
fn a_wide_compute_team_needs_its_flop_share() {
    use super::super::team_budget::{WIDE_FLOPS_PER_WORKER, wide_flops_pay, widest_paying};
    let pays = |flops: u64| move |workers: u32| wide_flops_pay(flops, workers);

    assert!(wide_flops_pay(0, 4));
    assert!(!wide_flops_pay(WIDE_FLOPS_PER_WORKER * 8 - 1, 8));
    assert!(wide_flops_pay(WIDE_FLOPS_PER_WORKER * 8, 8));
    assert_eq!(widest_paying(24, pays(WIDE_FLOPS_PER_WORKER * 8 - 1)), None);
    assert_eq!(widest_paying(24, pays(WIDE_FLOPS_PER_WORKER * 8)), Some(8));
    assert_eq!(
        widest_paying(24, pays(WIDE_FLOPS_PER_WORKER * 16 - 1)),
        Some(8)
    );
    assert_eq!(
        widest_paying(24, pays(WIDE_FLOPS_PER_WORKER * 16)),
        Some(16)
    );
    assert_eq!(widest_paying(24, pays(u64::MAX)), Some(16));
    assert_eq!(widest_paying(64, pays(u64::MAX)), Some(32));
    assert_eq!(widest_paying(12, pays(u64::MAX)), Some(8));
    assert_eq!(widest_paying(8, pays(u64::MAX)), None);
    assert_eq!(widest_paying(4, pays(u64::MAX)), None);
}

/// The widest team of the packed elementwise schedules for `issued` bytes under `limit`.
fn widest_elementwise(issued: u64, limit: u32) -> u32 {
    let set = elementwise_candidates(ElementwiseSpec {
        isa: IsaLane::Avx2,
        span: LiveSpan::Packed,
        numel: (issued / 12) as usize,
        worker_limit: limit,
        flops_per_element: 1,
        logical_bytes: issued,
        issued_bytes: issued,
        cache_bytes: issued,
        dtype_bytes: 4,
        proposal: Proposal::SEED,
    });
    let teams = set.as_slice().iter().map(|item| item.workers());
    teams.max().unwrap_or(0)
}

#[test]
fn elementwise_teams_widen_at_the_wide_byte_share() {
    use super::super::team_budget::{BANDWIDTH_TEAM, WIDE_BYTES_PER_WORKER};
    let floor = WIDE_BYTES_PER_WORKER * u64::from(BANDWIDTH_TEAM);

    assert_eq!(widest_elementwise(floor - 12, 24), 4);
    assert_eq!(widest_elementwise(floor, 24), BANDWIDTH_TEAM);
    assert_eq!(widest_elementwise(floor * 64, 24), BANDWIDTH_TEAM);
    assert_eq!(widest_elementwise(floor * 64, 10), BANDWIDTH_TEAM);
    assert_eq!(widest_elementwise(floor * 64, 8), 4);
    assert_eq!(widest_elementwise(floor * 64, 4), 4);
    assert_eq!(widest_elementwise(floor * 64, 2), 2);
}

#[test]
fn tiny_work_enumerates_only_serial_teams() {
    let spec = ElementwiseSpec {
        isa: IsaLane::Avx2,
        span: LiveSpan::Packed,
        numel: 32,
        worker_limit: 8,
        flops_per_element: 1,
        logical_bytes: 32 * 12,
        issued_bytes: 32 * 12,
        cache_bytes: 32 * 12,
        dtype_bytes: 4,
        proposal: Proposal::SEED,
    };
    let set = elementwise_candidates(spec);
    assert!(set.as_slice().iter().all(|item| item.workers() == 1));
    assert!(
        set.as_slice()
            .iter()
            .any(|item| item.tail() == TailStrategy::ScalarCleanup)
    );
    assert!(
        set.as_slice()
            .iter()
            .any(|item| item.tail() == TailStrategy::MaskedEdge)
    );
}

#[test]
fn large_elementwise_enumerates_a_two_worker_schedule() {
    let spec = ElementwiseSpec {
        isa: IsaLane::Avx2,
        span: LiveSpan::Packed,
        numel: ELEMENTWISE_GRAIN * 4,
        worker_limit: 4,
        flops_per_element: 1,
        logical_bytes: (ELEMENTWISE_GRAIN * 4 * 12) as u64,
        issued_bytes: (ELEMENTWISE_GRAIN * 4 * 12) as u64,
        cache_bytes: (ELEMENTWISE_GRAIN * 4 * 12) as u64,
        dtype_bytes: 4,
        proposal: Proposal::SEED,
    };
    let set = elementwise_candidates(spec);
    assert!(set.as_slice().iter().any(|item| item.workers() == 2));
    assert!(set.as_slice().iter().any(|item| item.workers() == 1));
}

#[test]
fn cost_marks_unknown_rates_and_prefers_serial_for_tiny_launch() {
    let serial = estimate_cost(CostInput::new(1, (32, 384, true)));
    let team = estimate_cost(CostInput::new(4, (32, 384, true)));
    assert!(!serial.peak_known());
    assert!(!serial.bandwidth_known());
    assert!(serial.ranking() < team.ranking());
    assert!(serial.dispatch() > 0);
    assert_eq!(serial.pack(), 0);
    assert!(serial.launch() > 0);
    assert_eq!(serial.flops(), 32);
    assert_eq!(serial.bytes(), 384);
}

#[test]
fn bind_picks_a_whole_smaller_schedule() {
    let spec = ElementwiseSpec {
        isa: IsaLane::Avx2,
        span: LiveSpan::Packed,
        numel: ELEMENTWISE_GRAIN * 4,
        worker_limit: 4,
        flops_per_element: 1,
        logical_bytes: (ELEMENTWISE_GRAIN * 4 * 12) as u64,
        issued_bytes: (ELEMENTWISE_GRAIN * 4 * 12) as u64,
        cache_bytes: (ELEMENTWISE_GRAIN * 4 * 12) as u64,
        dtype_bytes: 4,
        proposal: Proposal::SEED,
    };
    let set = elementwise_candidates(spec);
    let preferred = *set
        .as_slice()
        .iter()
        .find(|item| item.workers() == 2)
        .expect("team2");
    let (bound, reason) =
        bind_configuration(preferred, set.as_slice(), (1, None)).expect("serial fit");
    assert_eq!(bound.workers(), 1);
    assert_eq!(reason, FallbackReason::SmallerGrant);
    let two = set
        .as_slice()
        .iter()
        .find(|item| item.workers() == 2)
        .expect("team2");
    let mutated = KernelConfiguration {
        resources: ResourceRequirements::new(1),
        ..*two
    };
    assert_ne!(mutated.identity.name, bound.identity.name);
}

#[test]
fn partitions_cover_without_overlap() {
    let workers = 3;
    let numel = 100;
    let mut seen = 0;
    let mut previous = 0;
    for rank in 0..workers {
        let (start, end) = partition_contiguous(numel, rank, workers);
        assert!(start >= previous);
        seen += end.saturating_sub(start);
        previous = end;
    }
    assert_eq!(seen, numel);
    assert_eq!(partition_contiguous(numel, workers, workers), (0, 0));
}

#[test]
fn strided_and_empty_stay_serial() {
    let strided = elementwise_candidates(ElementwiseSpec {
        isa: IsaLane::Avx2,
        span: LiveSpan::General,
        numel: ELEMENTWISE_GRAIN * 8,
        worker_limit: 8,
        flops_per_element: 1,
        logical_bytes: 64,
        issued_bytes: 64,
        cache_bytes: 64,
        dtype_bytes: 4,
        proposal: Proposal::SEED,
    });
    assert_eq!(strided.len(), 1);
    assert_eq!(strided.as_slice()[0].workers(), 1);
    assert_eq!(strided.as_slice()[0].isa(), IsaLane::Scalar);
    assert_eq!(strided.as_slice()[0].traversal(), Traversal::StridedDirect);
    let empty = elementwise_candidates(ElementwiseSpec {
        isa: IsaLane::Scalar,
        span: LiveSpan::Packed,
        numel: 0,
        worker_limit: 8,
        flops_per_element: 1,
        logical_bytes: 0,
        issued_bytes: 0,
        cache_bytes: 0,
        dtype_bytes: 4,
        proposal: Proposal::SEED,
    });
    assert_eq!(empty.as_slice()[0].workers(), 1);
}

#[test]
fn row_broadcast_smaller_grant_keeps_the_row_body() {
    let spec = ElementwiseSpec {
        isa: IsaLane::Avx2,
        span: LiveSpan::RowBroadcast,
        numel: ELEMENTWISE_GRAIN * 8,
        worker_limit: 4,
        flops_per_element: 1,
        logical_bytes: 128,
        issued_bytes: 48,
        cache_bytes: 48,
        dtype_bytes: 4,
        proposal: Proposal::SEED,
    };
    let set = elementwise_candidates(spec);
    assert!(
        set.as_slice()
            .iter()
            .all(|candidate| candidate.workers() == 1),
        "broadcast issued traffic stays serial"
    );
    assert_eq!(set.as_slice()[0].traversal(), Traversal::RowBroadcast);
    let wide = ElementwiseSpec {
        issued_bytes: 256 * 1024,
        logical_bytes: 256 * 1024,
        cache_bytes: 256 * 1024,
        proposal: Proposal::SEED,
        ..spec
    };
    let set = elementwise_candidates(wide);
    let preferred = set
        .as_slice()
        .iter()
        .find(|candidate| candidate.workers() == 2)
        .expect("team2");
    let (bound, reason) =
        bind_configuration(*preferred, set.as_slice(), (1, None)).expect("serial fit");
    assert_eq!(bound.workers(), 1);
    assert_eq!(reason, FallbackReason::SmallerGrant);
    assert_eq!(bound.isa(), IsaLane::Avx2);
    assert_eq!(bound.traversal(), Traversal::RowBroadcast);
    assert_eq!(bound.identity.name, "serial-row-scalar-cleanup");
}

#[test]
fn checked_construction_rejects_a_mismatched_tail() {
    let work = WorkFacts::analytical((4, 16, 16, 16), (4, 1, 1), false);
    let error = KernelConfiguration::try_new(ConfigurationParts {
        identity: ConfigurationIdentity::new("external-serial", "1.0.0"),
        resources: ResourceRequirements::new(1),
        isa: IsaLane::Scalar,
        tail: TailStrategy::MaskedEdge,
        packing: PackingChoice::Direct,
        traversal: Traversal::PackedElementwise,
        replay: true,
        tiles: (0, 1, 0),
        mr: 0,
        nr: 0,
        partition: PartitionMode::Static,
        work,
    });
    assert!(error.is_err());
    let built = KernelConfiguration::try_new(ConfigurationParts {
        identity: ConfigurationIdentity::new("external-serial", "1.0.0"),
        resources: ResourceRequirements::new(2).with_scratch(64, true),
        isa: IsaLane::Scalar,
        tail: TailStrategy::ScalarCleanup,
        packing: PackingChoice::Direct,
        traversal: Traversal::PackedElementwise,
        replay: true,
        tiles: (0, 1, 0),
        mr: 0,
        nr: 0,
        partition: PartitionMode::Static,
        work,
    })
    .expect("scalar schedule");
    assert_eq!(built.workers(), 2);
    assert_eq!(built.resources().scratch_bytes(), 64);
    assert!(built.resources().needs_barrier());
    assert_eq!(built.work().flops(), 4);
}

#[test]
fn push_reports_a_full_set_and_prune_keeps_the_ninth() {
    let mut set = ConfigurationSet::EMPTY;
    let names = ["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"];
    for name in names {
        assert_eq!(
            set.push(sample_schedule(name, 100)),
            CandidateAdmission::Admitted
        );
    }
    let ninth = sample_schedule("cheap", 1);
    assert_eq!(set.push(ninth), CandidateAdmission::Full);
    assert!(
        set.as_slice()
            .iter()
            .all(|item| item.identity().name() != "cheap")
    );
    let pruned = set.prune("c0").expect("stored candidate");
    assert_eq!(pruned.identity().name(), "c0");
    assert!(set.prune("missing").is_none());
    assert_eq!(set.push(ninth), CandidateAdmission::Admitted);
    assert!(
        bind_configuration(
            ninth,
            set.as_slice(),
            (
                1,
                Some(ForcedSchedule {
                    name: "cheap",
                    workers: 1,
                    version: None,
                }),
            ),
        )
        .is_ok()
    );
    assert!(
        bind_configuration(
            ninth,
            set.as_slice(),
            (
                1,
                Some(ForcedSchedule {
                    name: "c0",
                    workers: 1,
                    version: None,
                }),
            ),
        )
        .is_err()
    );
}

#[test]
fn access_units_separate_holes_repeats_and_narrow_dtypes() {
    let holes = Layout::with_offset_strides(&[8], 0, &[64], 4).expect("holes");
    let (logical, cache, issued) = layout_access(&holes, holes.numel() as u64);
    assert_eq!((logical, issued, cache), (32, 32, 32));
    assert!(span_bytes(&holes) > issued);
    let repeated = Layout::with_offset_strides(&[8], 0, &[0], 4).expect("repeat");
    let (logical, cache, issued) = layout_access(&repeated, repeated.numel() as u64);
    assert_eq!(logical, 32);
    assert_eq!(issued, 4);
    assert_eq!(cache, 4);
    assert!(logical > issued);
    let bits = Layout::from_shape(&[8], 1).expect("bool width");
    let (logical, cache, issued) = layout_access(&bits, 8);
    assert_eq!((logical, cache, issued), (8, 8, 8));
    let short = Layout::from_shape(&[3], 4).expect("tail");
    let (logical, _, issued) = layout_access(&short, 3);
    assert_eq!(issued, 12);
    assert_eq!(logical, issued);
    assert!(issued < 8 * 4);
}

fn sample_schedule(name: &'static str, flops: u64) -> KernelConfiguration {
    KernelConfiguration::try_new(ConfigurationParts {
        identity: ConfigurationIdentity::new(name, "1.0.0"),
        resources: ResourceRequirements::new(1),
        isa: IsaLane::Scalar,
        tail: TailStrategy::ScalarCleanup,
        packing: PackingChoice::Direct,
        traversal: Traversal::StridedDirect,
        replay: true,
        tiles: (0, 1, 0),
        mr: 0,
        nr: 0,
        partition: PartitionMode::Static,
        work: WorkFacts::analytical((flops, 4, 4, 4), (4, 1, 1), false),
    })
    .expect("sample schedule")
}
