//! The CPU scatter kernel: a packed copy of the target, then the indexed stores by column.

use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelOutcome, KernelSignature,
};
use crate::ops::copy::host_width;
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::scatter::kernel::{run_assign, scatter_configurations, scatter_supports};
use crate::runtime::RuntimeBuilder;

use crate::ops::scatter::SCATTER;

/// Overwrites the indexed slots of a fresh packed copy of the target.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ScatterCpuKernel;

// SAFETY: `supports` admits host-width target and source of one dtype on cpu,
// an I32 or I64 index on cpu, a packed output of the target's shape from offset 0, a
// wrapped axis, and an index that fits the target off the axis and the source
// everywhere. `run` copies every target element once by disjoint element
// ranges, then checks every index against the axis extent before the output
// address is formed, so each store lands inside the output; a column and all
// of its writers belong to one rank, and the source and index are read inside
// the spans the dispatcher realized.
unsafe impl Kernel for ScatterCpuKernel {
    type Attributes = usize;

    fn supports(&self, dim: &usize, signature: KernelSignature<'_>) -> bool {
        scatter_supports(*dim, signature, |dtype| host_width(dtype).is_some())
    }

    fn configurations(&self, dim: &usize, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        scatter_configurations(*dim, query)
    }

    fn run(&self, dim: &usize, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        let width = call.outputs()[0].spec().layout.element_stride();
        run_assign(&mut call, *dim, width)
    }
}

pub(in crate::ops::scatter) fn install_kernel(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    register_cpu_kernel(
        builder,
        SCATTER,
        ("scatter_cpu", "1.0.0"),
        (None, PrioritySlot::F32),
        ScatterCpuKernel,
    )
}
