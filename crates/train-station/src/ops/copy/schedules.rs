//! Complete byte-copy schedules shared by materializers and joins.

use crate::kernel::{
    ConfigurationIdentity, ConfigurationParts, ConfigurationQuery, ConfigurationSet, IsaLane,
    KernelConfiguration, PackingChoice, PartitionMode, ResourceRequirements, TailStrategy,
    Traversal, WorkFacts, cap_workers, signature_access,
};

#[inline]
pub(in crate::ops) const fn tile_isa<const ISA: u8>() -> IsaLane {
    match ISA {
        0 => IsaLane::Scalar,
        1 => IsaLane::Sse,
        2 => IsaLane::Avx2,
        _ => panic!("copy tiles have scalar, SSE2 and AVX2 bodies"),
    }
}

pub(in crate::ops) fn tile_configurations(
    query: ConfigurationQuery<'_>,
    isa: IsaLane,
) -> ConfigurationSet {
    let output = query.signature().outputs[0].layout;
    let width = output.element_stride();
    let (logical, cache, issued) = signature_access(query.signature());
    let mut set = ConfigurationSet::EMPTY;
    if isa == IsaLane::Scalar {
        set.push(KernelConfiguration::OPAQUE.with_work(WorkFacts::analytical(
            (0, logical, issued, cache),
            (width as u16, 1, 1),
            false,
        )));
    }

    // Each worker owns at least 64 KiB of output, including for broadcast sources.
    let bytes = (output.numel() as u64).saturating_mul(width as u64);
    for workers in crate::kernel::team_budget::bandwidth_teams(bytes, cap_workers(query)) {
        let name = match workers {
            1 => "copy-tile-serial",
            2 => "copy-tile-team2",
            _ => "copy-tile-team4",
        };

        let lanes = isa.lanes(width) as u16;
        let work = WorkFacts::analytical(
            (0, logical, issued, cache / u64::from(workers) + 64),
            (width as u16, lanes, lanes),
            false,
        );

        set.push(
            KernelConfiguration::try_new(ConfigurationParts {
                identity: ConfigurationIdentity::new(name, "1.0.0"),
                resources: ResourceRequirements::new(workers),
                isa,
                tail: TailStrategy::ScalarCleanup,
                packing: PackingChoice::Direct,
                traversal: Traversal::StridedDirect,
                replay: true,
                tiles: (4, 4, 0),
                mr: 0,
                nr: 0,
                partition: PartitionMode::Static,
                work,
            })
            .expect("complete copy tile schedule"),
        );
    }

    set
}
