//! Complex products over the canonical lane and block tree, with whole-row ownership.

use crate::dtype::{C64, C64_DTYPE, C128, Complex};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelIdentity, KernelOutcome,
    KernelSignature, KernelSpec,
};
use crate::ops::{
    mean::kernels::complex::{configurations, map_rows, supports},
    shared::canonical::{BLOCK, BLOCK_F64, LANES, LANES_F64},
    shared::reduction::{ReduceOptions, Reduction},
};
use crate::runtime::{BuiltinCpuProvider, ProviderIdentity, RuntimeBuilder};

/// Portable canonical multiply-tree kernel for complex products.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ProductComplexCpuKernel;

// SAFETY: supports proves the native complex width, normalized axes and packed fresh output.
unsafe impl Kernel for ProductComplexCpuKernel {
    type Attributes = ReduceOptions;
    const DOMAIN: crate::kernel::KernelDomain = crate::kernel::KernelDomain::Complex;

    fn supports(&self, options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
        supports(options, signature)
    }

    fn configurations(&self, _: &ReduceOptions, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        configurations(query, true)
    }

    fn run(
        &self,
        options: &ReduceOptions,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let plan = Reduction::prepare(call.inputs()[0].spec().shape(), options)?;

        if call.inputs()[0].spec().dtype == C64_DTYPE.identity() {
            map_rows(&mut call, &plan, |row| {
                product_loaded::<C64>(row.extent(), |step| row.load(step))
            })?;
        } else {
            map_rows(&mut call, &plan, |row| {
                product_loaded::<C128>(row.extent(), |step| row.load(step))
            })?;
        }

        Ok(KernelOutcome::Ready)
    }
}

pub(in crate::ops::product) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_kernel(
        KernelSpec {
            operation: crate::ops::product::PRODUCT,
            identity: KernelIdentity {
                name: "product_complex_cpu",
                version: "1.0.0",
            },
            priority: 901,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        ProductComplexCpuKernel,
    )
}

pub(in crate::ops::product) fn product_loaded<C: Complex>(
    extent: usize,
    mut load: impl FnMut(usize) -> C,
) -> C {
    let one = C::from_parts(1.0, 0.0);
    if extent == 0 {
        return one;
    }
    if extent == 1 {
        let value = load(0);
        let (real, imaginary) = value.parts();
        if real.is_finite() && imaginary.is_finite() {
            return value;
        }

        // LibTorch multiplies a nonfinite singleton by the complex identity.
        return one * value;
    }

    let (block_size, lane_count) = if size_of::<C>() == size_of::<C64>() {
        (BLOCK, LANES)
    } else {
        (BLOCK_F64, LANES_F64)
    };
    let mut stack = [one; 64];
    let mut occupied = 0u64;
    for block in 0..extent.div_ceil(block_size) {
        let start = block * block_size;
        let mut lanes = [one; LANES];
        for index in start..extent.min(start + block_size) {
            let lane = (index - start) % lane_count;
            lanes[lane] = lanes[lane] * load(index);
        }

        let mut width = lane_count / 2;
        while width != 0 {
            for index in 0..width {
                lanes[index] = lanes[index] * lanes[index + width];
            }
            width /= 2;
        }

        let mut value = lanes[0];
        let mut slot = 0;
        while occupied & (1u64 << slot) != 0 {
            value = value * stack[slot];
            occupied &= !(1u64 << slot);
            slot += 1;
        }
        stack[slot] = value;
        occupied |= 1u64 << slot;
    }

    let lowest = occupied.trailing_zeros();
    let mut total = stack[lowest as usize];
    let mut higher = occupied & !(1u64 << lowest);
    while higher != 0 {
        let slot = higher.trailing_zeros();
        total = total * stack[slot as usize];
        higher &= higher - 1;
    }

    total
}
