//! Default F64 `mean`, `product` and `sum_dims`. Sums and means of a packed input run the lane
//! kernels on the widest registers the call's features allow; everything else is the
//! explicit-dtype body with no `dtype=` option. Both form the same canonical tree.
//!
//! The published value and the seeded VJP stay in F64. Half and F32 kernels do not claim these
//! signatures.

use crate::dtype::F64_DTYPE;
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, DEFAULT_KERNEL_PRIORITY, IsaLane, Kernel, KernelCall,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec, reduction_tree,
};
use crate::operation::OperationIdentity;
use crate::ops::shared::canonical::LeafKind;
use crate::ops::shared::reduction::rows::{fed_schedules, reduce_packed};
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};

use super::dtyped::{MEAN, Request, SUM};

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
struct Native<const KIND: u8>;

// SAFETY: inference admits one F64 CPU input and a contiguous F64 output of the reduced shape.
// The dtype body writes every output row before the call returns.
unsafe impl<const KIND: u8> Kernel for Native<KIND> {
    type Attributes = ReduceOptions;

    fn supports(&self, options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
        let ([input], [output]) = (signature.inputs, signature.outputs) else {
            return false;
        };

        input.dtype == F64_DTYPE.identity()
            && output.dtype == F64_DTYPE.identity()
            && input.device == CPU_DEVICE
            && output.device == CPU_DEVICE
            && input.layout.element_stride() == F64_DTYPE.element_stride()
            && output.layout.element_stride() == F64_DTYPE.element_stride()
            && output.layout.is_contiguous()
            && Reduction::prepare(input.shape(), options)
                .is_ok_and(|plan| plan.output_shape() == output.shape())
    }

    fn configurations(
        &self,
        options: &ReduceOptions,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        let set = reduction_tree(query, IsaLane::Scalar);
        if matches!(KIND, SUM | MEAN) {
            fed_schedules::<f64>(options, query, set)
        } else {
            set
        }
    }

    fn run(
        &self,
        options: &ReduceOptions,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        if matches!(KIND, SUM | MEAN) {
            let plan = Reduction::prepare(call.inputs()[0].spec().layout.shape(), options)?;
            let kind = LeafKind::from_features(call.cpu_features());
            if reduce_packed::<f64>(&mut call, &plan, (kind, KIND == MEAN))? {
                return Ok(KernelOutcome::Ready);
            }
        }

        let request = Request::new(options, F64_DTYPE.identity(), 0.0);
        super::dtype_cpu::execute::<KIND>(&request, &mut call)
    }
}

pub(crate) fn register<const KIND: u8>(
    builder: &mut RuntimeBuilder,
    operation: OperationIdentity,
    name: &'static str,
) -> Result<(), TensorError> {
    builder.register_kernel(
        KernelSpec {
            operation,
            identity: KernelIdentity {
                name,
                version: "1.0.0",
            },
            priority: DEFAULT_KERNEL_PRIORITY - 1,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        Native::<KIND>,
    )
}

#[cfg(test)]
mod tests;
