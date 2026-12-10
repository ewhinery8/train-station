//! Integer batch/column teams, selected only by an explicit configuration. The serial schedule is the default.

use crate::kernel::{
    ConfigurationIdentity, ConfigurationParts, ConfigurationQuery, ConfigurationSet, IsaLane,
    KernelConfiguration, PackingChoice, PartitionMode, ResourceRequirements, TailStrategy,
    Traversal, WorkFacts, cap_workers, serial_direct,
};

use super::gemm::{K_TILE, ROW_TILE};

pub(crate) fn configurations(query: ConfigurationQuery<'_>, columns: usize) -> ConfigurationSet {
    let mut set = serial_direct(query, IsaLane::Scalar);

    if !cfg!(feature = "parallel") {
        return set;
    }

    let signature = query.signature();
    let output = signature.outputs[0].layout;
    let elements = output.numel() as u64;
    let width = output.element_stride() as u64;
    let left_shape = signature.inputs[0].shape();
    let inner = left_shape[left_shape.len() - 1] as u64;
    let columns = columns as u64;
    let rows = elements.checked_div(columns).unwrap_or(0);
    let bias = u64::from(signature.inputs.len() == 3);
    // Arithmetic counts for the direct 8-column body, including repeated B and bias reads.
    let left_reads = rows
        .saturating_mul(inner)
        .saturating_mul(columns.div_ceil(ROW_TILE as u64));
    let right_reads = elements.saturating_mul(inner);
    let bytes = left_reads
        .saturating_add(right_reads)
        .saturating_add(elements.saturating_mul(1 + bias))
        .saturating_mul(width);
    let work = WorkFacts::analytical(
        (
            elements.saturating_mul(inner.saturating_mul(2).saturating_add(bias)),
            bytes,
            bytes,
            set.as_slice()[0].work().cache_bytes(),
        ),
        (width as u16, 1, 1),
        false,
    );

    for (workers, name) in [(2, "team2-int-columns"), (4, "team4-int-columns")] {
        if workers > cap_workers(query) {
            continue;
        }

        let configuration = KernelConfiguration::try_new(ConfigurationParts {
            identity: ConfigurationIdentity::new(name, "1.0.0"),
            resources: ResourceRequirements::new(workers),
            isa: IsaLane::Scalar,
            tail: TailStrategy::SmallerEdgeTile,
            packing: PackingChoice::Direct,
            traversal: Traversal::MatmulMnk,
            replay: true,
            tiles: (ROW_TILE as u16, ROW_TILE as u16, K_TILE as u16),
            mr: ROW_TILE as u16,
            nr: ROW_TILE as u16,
            partition: PartitionMode::Static,
            work,
        })
        .expect("fixed integer column schedule")
        .for_force();
        let _ = set.push(configuration);
    }
    set
}
