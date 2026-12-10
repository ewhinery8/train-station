//! The CPU scatter_add kernel: a packed copy of the target, then ascending adds by column.

use crate::dtype::{Bf16, Bool, C64, C128, F16};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelOutcome, KernelSignature,
};
use crate::ops::copy::host_width;
use crate::ops::scatter_add::{element::Add, kernels::half};
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::scatter::kernel::{run_scatter, scatter_configurations, scatter_supports};
use crate::runtime::RuntimeBuilder;

use crate::ops::scatter_add::SCATTER_ADD;

/// Adds the indexed source elements into a fresh packed copy of the target.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ScatterAddCpuKernel;

// SAFETY: as the scatter kernel, for every host dtype of the target and source. A slot
// receives its additions only from its own column, in ascending order of the
// axis, so no two ranks touch one slot and the sum order is fixed.
unsafe impl Kernel for ScatterAddCpuKernel {
    type Attributes = usize;

    fn supports(&self, dim: &usize, signature: KernelSignature<'_>) -> bool {
        scatter_supports(*dim, signature, |dtype| host_width(dtype).is_some())
    }

    fn configurations(&self, dim: &usize, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        scatter_configurations(*dim, query)
    }

    fn run(&self, dim: &usize, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        match call.inputs()[0].spec().dtype.name {
            "f32" => run_scatter::<Add<f32>>(&mut call, *dim, "scatter_add"),
            "f64" => run_scatter::<Add<f64>>(&mut call, *dim, "scatter_add"),
            "c64" => run_scatter::<Add<C64>>(&mut call, *dim, "scatter_add"),
            "c128" => run_scatter::<Add<C128>>(&mut call, *dim, "scatter_add"),
            "f16" => half::run::<F16>(&mut call, *dim),
            "bf16" => half::run::<Bf16>(&mut call, *dim),
            "bool" => run_scatter::<Add<Bool>>(&mut call, *dim, "scatter_add"),
            "i8" => run_scatter::<Add<i8>>(&mut call, *dim, "scatter_add"),
            "u8" => run_scatter::<Add<u8>>(&mut call, *dim, "scatter_add"),
            "i16" => run_scatter::<Add<i16>>(&mut call, *dim, "scatter_add"),
            "u16" => run_scatter::<Add<u16>>(&mut call, *dim, "scatter_add"),
            "i32" => run_scatter::<Add<i32>>(&mut call, *dim, "scatter_add"),
            "u32" => run_scatter::<Add<u32>>(&mut call, *dim, "scatter_add"),
            "i64" => run_scatter::<Add<i64>>(&mut call, *dim, "scatter_add"),
            "u64" => run_scatter::<Add<u64>>(&mut call, *dim, "scatter_add"),
            "i128" => run_scatter::<Add<i128>>(&mut call, *dim, "scatter_add"),
            "u128" => run_scatter::<Add<u128>>(&mut call, *dim, "scatter_add"),
            _ => unreachable!("supports admits host dtypes"),
        }
    }
}

pub(in crate::ops::scatter_add) fn install_kernel(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    register_cpu_kernel(
        builder,
        SCATTER_ADD,
        ("scatter_add_cpu", "1.0.0"),
        (None, PrioritySlot::F32),
        ScatterAddCpuKernel,
    )
}
