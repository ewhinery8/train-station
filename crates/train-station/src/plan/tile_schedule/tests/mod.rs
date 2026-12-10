use super::*;
use crate::kernel::IsaLane;
use crate::runtime::ClassTopology;

fn spec(numel: usize, worker_limit: u32) -> ElementwiseSpec {
    let issued = numel as u64 * 4 * 3;
    ElementwiseSpec {
        isa: IsaLane::Scalar,
        span: LiveSpan::Packed,
        numel,
        worker_limit,
        flops_per_element: 2,
        logical_bytes: issued,
        issued_bytes: issued,
        cache_bytes: issued,
        dtype_bytes: 4,
        proposal: Proposal::SEED,
    }
}

fn sixteen_cores() -> WorkerClasses {
    WorkerClasses::derive(ClassTopology {
        logical: 32,
        physical: Some(16),
        domains: &[16],
        performance: None,
        quota: None,
    })
}

#[test]
fn teams_beyond_four_join_the_list_only_for_large_tensors_by_the_byte_rule() {
    let classes = sixteen_cores();
    assert!(classes.counts().any(|workers| workers > 4));
    let widest = |extras: &[KernelConfiguration]| {
        extras
            .iter()
            .map(|entry| entry.workers())
            .max()
            .unwrap_or(0)
    };

    let large = ladder_candidates(spec(1 << 22, 32), (classes, 64));
    assert!(widest(&large) >= 16, "a 48 MiB stream pays for 16 workers");
    assert!(
        large
            .iter()
            .all(|entry| entry.tail() == crate::kernel::TailStrategy::ScalarCleanup)
    );

    let medium = ladder_candidates(spec(1 << 15, 32), (classes, 64));
    assert!(
        widest(&medium) < widest(&large),
        "a smaller stream pays for fewer workers"
    );

    let small = ladder_candidates(spec(1 << 10, 32), (classes, 64));
    assert!(
        widest(&small) <= 1,
        "a 12 KiB stream pays for no extra worker"
    );

    // A tighter cap admits fewer teams than a looser one.
    let strict = ladder_candidates(spec(1 << 15, 32), (classes, 1024));
    assert!(widest(&strict) <= widest(&medium));

    // The client limit still bounds every team.
    let limited = ladder_candidates(spec(1 << 22, 3), (classes, 64));
    assert!(widest(&limited) <= 3);
}
