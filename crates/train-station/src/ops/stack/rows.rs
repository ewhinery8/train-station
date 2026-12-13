//! Destination-row scheduling of the packed-run copy, selected only by an explicit
//! configuration.
//!
//! Arithmetic: zero FLOPs and one read/write per output byte; no payload scratch.
//! The schedule adds a joined team launch and keeps the per-input descriptors of the packed-run
//! copy. The serial `stack-inner-runs-serial` schedule is the default: short or odd rows and
//! constrained grants may not repay the launch, and bandwidth saturation can favor serial.

use crate::error::TensorError;
use crate::kernel::{
    ConfigurationIdentity, ConfigurationParts, ConfigurationQuery, ConfigurationSet, IsaLane,
    KernelCall, KernelConfiguration, KernelOutcome, PackingChoice, PartitionMode,
    ResourceRequirements, TailStrategy, Traversal, WorkFacts, cap_workers, partition_contiguous,
};
use crate::ops::concatenate::place::{Piece, place_stack_piece};

const TEAM_TWO: &str = "stack-row-bands-team2";

#[inline]
pub(super) fn is_row_band(name: &str) -> bool {
    name == TEAM_TWO
}

pub(super) fn configurations(
    dim: usize,
    query: ConfigurationQuery<'_>,
    configurations: &mut ConfigurationSet,
) {
    let signature = query.signature();
    let source = signature.inputs[0].layout;

    // Empty shapes must short-circuit before multiplying hypothetical inner extents.
    if source.numel() == 0 || dim == 0 || dim >= source.rank() {
        return;
    }

    let output = signature.outputs[0];
    if signature
        .inputs
        .iter()
        .any(|input| input.dtype != output.dtype || !input.layout.is_contiguous())
    {
        return;
    }

    let inner = source.shape()[dim..].iter().product::<usize>();
    let width = output.layout.element_stride();

    // A run shorter than one cache line is not worth a team launch.
    if inner * width < 64 {
        return;
    }
    let rows = source.numel() / inner;
    let bytes = (output.layout.numel() as u64).saturating_mul(width as u64);

    if rows < 2 || crate::kernel::team_budget::bandwidth_workers(bytes, cap_workers(query)) < 2 {
        return;
    }

    let traffic = bytes.saturating_mul(2);
    let work = WorkFacts::analytical(
        (0, traffic, traffic, traffic / 2),
        (width as u16, 1, 1),
        false,
    );

    configurations.push(
        KernelConfiguration::try_new(ConfigurationParts {
            identity: ConfigurationIdentity::new(TEAM_TWO, "1.0.0"),
            resources: ResourceRequirements::new(2),
            isa: IsaLane::Scalar,
            tail: TailStrategy::ScalarCleanup,
            packing: PackingChoice::Direct,
            traversal: Traversal::StridedDirect,
            replay: true,
            tiles: (0, 0, 0),
            mr: 0,
            nr: 0,
            partition: PartitionMode::Static,
            work,
        })
        .expect("complete Stack row-band schedule")
        .for_force(),
    );
}

pub(super) fn run(dim: usize, call: &mut KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
    let configuration = call.configuration().expect("bound row-band configuration");
    let workers = configuration.workers() as usize;
    let output = call.outputs()[0].spec();
    let destination = call.outputs()[0].as_mut_ptr();
    let source = call.inputs()[0].spec().layout;
    let inner = source.shape()[dim..].iter().product::<usize>();
    let rows = source.numel() / inner;

    let sources: Vec<_> = call
        .inputs()
        .iter()
        .enumerate()
        .map(|(start, input)| Piece {
            source: input.as_ptr(),
            source_layout: input.spec().layout,
            destination,
            destination_layout: output.layout,
            dim,
            start,
            width: output.layout.element_stride(),
            conversion: None,
        })
        .collect();

    call.run_ranked(workers, |rank| {
        let (start, end) = partition_contiguous(rows, rank, workers);
        for piece in &sources {
            // SAFETY: configuration admission proves packed inputs of the output
            // dtype. Each rank owns complete destination rows, including every
            // input slot. Sources may alias each other but are read-only and do
            // not alias the fresh output. Only pointers/layouts cross workers;
            // run_ranked joins all readers/writers before these borrows expire.
            unsafe {
                place_stack_piece(*piece, (start * inner, end * inner), IsaLane::Scalar);
            }
        }
    })?;
    Ok(KernelOutcome::Ready)
}
