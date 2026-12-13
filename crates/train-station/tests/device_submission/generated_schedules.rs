//! Complete fake device schedules, including unsupported resource declarations.
use std::sync::OnceLock;

use train_station::kernel::{
    ConfigurationIdentity, ConfigurationParts, IsaLane, KernelConfiguration, PackingChoice,
    PartitionMode, ResourceRequirements, TailStrategy, Traversal, WorkFacts,
};

/// `count` distinct schedules, with resource overrides supplied before generation.
pub(super) fn schedules(
    count: usize,
    resources: &[OnceLock<ResourceRequirements>; 4],
) -> Vec<KernelConfiguration> {
    const NAMES: [&str; 4] = ["fake-s0", "fake-s1", "fake-s2", "fake-s3"];

    if count == 1 && resources[0].get().is_none() {
        return vec![KernelConfiguration::OPAQUE];
    }

    (0..count.min(4))
        .map(|index| {
            KernelConfiguration::try_new(ConfigurationParts {
                identity: ConfigurationIdentity::new(NAMES[index], "1.0.0"),
                resources: resources[index]
                    .get()
                    .copied()
                    .unwrap_or(ResourceRequirements::new(1)),
                isa: IsaLane::Scalar,
                tail: TailStrategy::ScalarCleanup,
                packing: PackingChoice::Direct,
                traversal: Traversal::PackedElementwise,
                replay: true,
                tiles: (index as u16 + 1, 64, 1),
                mr: 0,
                nr: 0,
                partition: PartitionMode::Static,
                work: WorkFacts::analytical((1, 16, 16, 0), (4, 1, 1), false),
            })
            .unwrap()
        })
        .collect()
}
