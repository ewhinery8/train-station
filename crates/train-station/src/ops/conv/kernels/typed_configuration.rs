//! Private-panel schedules describe wide accumulator scratch and fused storage conversion.

use super::pack::{Kind, dimensions};
use crate::kernel::{
    ConfigurationIdentity, ConfigurationParts, ConfigurationQuery, ConfigurationSet, IsaLane,
    KernelConfiguration, PackingChoice, PartitionMode, ResourceRequirements, TailStrategy,
    Traversal, WorkFacts, cap_workers,
};
use crate::ops::conv::shape::Geometry;

pub(in crate::ops::conv) fn configurations(
    (geometry, kind, bias): (Geometry, Kind, bool),
    query: ConfigurationQuery<'_>,
    isa: IsaLane,
) -> ConfigurationSet {
    let (rows, columns, depth) = dimensions(geometry, kind);
    let signature = query.signature();
    let storage_bytes = signature.inputs[0].layout.element_stride() as u64;
    let wide_bytes = if storage_bytes == 8 { 8 } else { 4 };
    let width = if wide_bytes == 8 { 8 } else { 16 };

    let output = (geometry.groups as u64) * rows as u64 * columns as u64;
    let flops = output.saturating_mul((depth as u64).saturating_mul(2) + u64::from(bias));
    let logical = output.saturating_mul(
        (depth as u64)
            .saturating_mul(2)
            .saturating_add(1 + u64::from(bias))
            .saturating_mul(storage_bytes),
    );
    let tiles =
        (geometry.groups as u64) * (rows as u64).div_ceil(6) * (columns as u64).div_ceil(width);
    let scratch = ((6 + 16) * 64 + 6 * 16) * wide_bytes;
    let packs = tiles
        .saturating_mul(depth as u64)
        .saturating_mul((6 + width) * wide_bytes * 2);

    let footprint = signature
        .inputs
        .iter()
        .chain(signature.outputs)
        .fold(0u64, |bytes, spec| {
            bytes.saturating_add(
                crate::kernel::layout_access(spec.layout, spec.layout.numel() as u64).1,
            )
        });

    let limit = if cfg!(feature = "parallel") {
        cap_workers(query)
    } else {
        1
    };
    let mut set = ConfigurationSet::EMPTY;
    for workers in [1, 2, 4] {
        if workers > limit {
            continue;
        }
        for depth_tile in [32, 64] {
            let name = match (workers, depth_tile) {
                (1, 32) => "conv-serial-wide-k32",
                (1, _) => "conv-serial-wide-k64",
                (2, 32) => "conv-team2-wide-k32",
                (2, _) => "conv-team2-wide-k64",
                (_, 32) => "conv-team4-wide-k32",
                _ => "conv-team4-wide-k64",
            };

            let lanes = (isa.width() as u16 / (wide_bytes as u16 / 4)).max(1);
            let configuration = KernelConfiguration::try_new(ConfigurationParts {
                identity: ConfigurationIdentity::new(name, "1.0.0"),
                resources: ResourceRequirements::new(workers)
                    .with_scratch(scratch * u64::from(workers), false),
                isa,
                tail: TailStrategy::SmallerEdgeTile,
                packing: PackingChoice::PrivatePanel,
                traversal: Traversal::MatmulMnk,
                replay: false,
                tiles: (6, width as u16, depth_tile),
                mr: 6,
                nr: width as u16,
                partition: PartitionMode::Static,
                work: WorkFacts::analytical(
                    (
                        flops,
                        logical,
                        logical.saturating_add(packs),
                        footprint.saturating_add(scratch * u64::from(workers)),
                    ),
                    (wide_bytes as u16, lanes, lanes),
                    false,
                ),
            })
            .expect("fixed convolution schedule is valid");

            let configuration = if depth_tile == 32 || (workers > 1 && flops < 16 * 1024 * 1024) {
                configuration.for_force()
            } else {
                configuration
            };
            let _ = set.push(configuration);
        }
    }

    set
}
