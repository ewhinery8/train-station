//! Kernel selection after proving the live operand mapping.
use crate::kernel::{
    ConfigurationQuery, CostInput, KernelConfiguration, KernelSignature, PackingChoice,
    SelectedSchedule, estimate_cost, select_kernel,
};
use crate::operation::{InvocationAttributes, OutputAlias, TensorSpec};
use crate::plan::{
    Extension, Plan, RegionNode, clamped_worker_limit, layout::represent::forced_square_team,
};
use crate::tensor::Layout;
use crate::{Runtime, TensorError};

/// Everything `build_plan` needs once a kernel and configuration are chosen.
struct PlanParts<'a> {
    attributes: InvocationAttributes,
    inputs: Vec<TensorSpec>,
    output: TensorSpec,
    selected: SelectedSchedule<'a>,
    configuration: KernelConfiguration,
    kernel_index: usize,
    hardware_epoch: u64,
    matmul: bool,
}

/// Specs the kernel is offered: tile bodies see gathered native packed lanes, while matmul
/// sees the chosen live mapping.
fn offered_specs(
    matmul: bool,
    inputs: &[TensorSpec],
    output: &TensorSpec,
) -> Result<(Vec<TensorSpec>, TensorSpec), TensorError> {
    let offered: Vec<_> = if matmul {
        inputs.to_vec()
    } else {
        inputs
            .iter()
            .map(|input| {
                TensorSpec::new(
                    input.dtype,
                    Layout::from_shape(output.shape(), 4).expect("checked output"),
                    input.device,
                )
            })
            .collect()
    };
    let offered_output = if matmul {
        output.clone()
    } else {
        TensorSpec::new(
            output.dtype,
            Layout::from_shape(output.shape(), 4)?,
            output.device,
        )
    };

    Ok((offered, offered_output))
}

fn build_plan(runtime: &Runtime, node: &RegionNode, parts: PlanParts<'_>) -> Plan {
    let PlanParts {
        attributes,
        inputs,
        output,
        selected,
        configuration,
        kernel_index,
        hardware_epoch,
        matmul,
    } = parts;

    Plan {
        source: None,
        tiled: None,
        physical: None,
        scratch: Box::new([]),
        operation: node.operation_id(),
        attributes,
        inputs: inputs.into_boxed_slice(),
        outputs: Box::from([output]),
        numerics: runtime.numerics(),
        failure: runtime
            .catalog()
            .operation(node.operation_id())
            .expect("source")
            .failure(),
        aliases: Box::from([OutputAlias::Fresh]),
        kernel: selected.kernel.identity(),
        kernel_index,
        configuration,
        hardware_epoch,
        worker_limit: clamped_worker_limit(runtime),
        cost: estimate_cost(CostInput::from_work(
            configuration.workers(),
            configuration.work(),
            matmul,
        )),
        fallback: selected.fallback,
        extension: Extension::None,
    }
}

/// Whether each output coordinate has a right-aligned source coordinate.
#[inline]
pub(in crate::plan) fn maps_elementwise(input: &Layout, output: &Layout) -> bool {
    input.rank() <= output.rank()
        && input
            .shape()
            .iter()
            .rev()
            .zip(output.shape().iter().rev())
            .all(|(&input, &output)| input == 1 || input == output)
}

/// Selects a tile-capable pointwise plan or a physical matrix product. Walks belong
/// to the consuming schedule, after its final representations have been selected.
pub(in crate::plan) fn select_node(
    runtime: &Runtime,
    node: &RegionNode,
    (inputs, output, prepared): (Vec<TensorSpec>, TensorSpec, bool),
) -> Result<Option<Plan>, TensorError> {
    let matmul = node.identity().name == "matmul";

    // Packed tile metadata must not hide a reduction or incompatible source axis.
    if !matmul
        && inputs
            .iter()
            .any(|input| !maps_elementwise(&input.layout, &output.layout))
    {
        return Ok(None);
    }

    let attributes = node.operation.snapshot();
    let (offered, offered_output) = offered_specs(matmul, &inputs, &output)?;
    let input_specs: Vec<_> = offered.iter().map(TensorSpec::as_borrowed).collect();
    let output_specs = [offered_output.as_borrowed()];
    let signature = KernelSignature {
        inputs: &input_specs,
        outputs: &output_specs,
        numerics: runtime.numerics(),
    };
    let hardware = runtime.cpu_hardware();

    // Row teams remain an explicitly forced Square experiment until completed
    // producer/consumer measurements justify an automatic selection class.
    let worker_limit = if matmul && !prepared || forced_square_team(runtime, node) {
        clamped_worker_limit(runtime)
    } else {
        1
    };

    let query = ConfigurationQuery::new(signature, Some(&hardware), worker_limit);
    let selected = select_kernel(
        runtime.catalog(),
        (node.operation_id(), attributes.as_any()),
        query,
    )?;

    if !matmul
        && !selected
            .kernel
            .supports_tile(attributes.as_any(), signature)
    {
        return Ok(None);
    }

    let configuration = if prepared {
        let configurations = selected.kernel.configurations(attributes.as_any(), query);
        let Some(configuration) = configurations
            .as_slice()
            .iter()
            .find(|configuration| {
                configuration.packing() == PackingChoice::Direct && configuration.workers() == 1
            })
            .copied()
        else {
            return Ok(None);
        };
        configuration
    } else {
        selected.configuration
    };

    let kernel_index = runtime
        .catalog()
        .kernels()
        .iter()
        .position(|kernel| std::ptr::eq(kernel, selected.kernel))
        .expect("selected kernel");
    let plan = build_plan(
        runtime,
        node,
        PlanParts {
            attributes,
            inputs,
            output,
            selected,
            configuration,
            kernel_index,
            hardware_epoch: hardware.epoch(),
            matmul,
        },
    );

    Ok(Some(plan))
}
