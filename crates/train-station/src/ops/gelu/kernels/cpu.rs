//! GELU tile bodies. Forward and VJP are the packed f64 lane bodies of `math_gelu`, registered
//! on scalar, SSE2, AVX2 and AVX-512 kernels of the same arithmetic (bits are identical).

use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome, TileCall, TileFailure};
use crate::ops::shared::attr_unary::run_unary_float;
use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::drivers::run::run_unary_body_of;
use crate::ops::shared::fusion_tiles::{self, unary_attr_fused_kernels};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};
use crate::ops::shared::math::gelu::{
    gelu_erf_grad, gelu_erf_half_lanes, gelu_erf_lanes, gelu_tanh_f64, gelu_tanh_grad,
    gelu_tanh_lanes, gelu_tanh_vjp_f64,
};
use crate::ops::shared::math::gelu_f64::{gelu_erf_f64, gelu_erf_vjp_f64};
use crate::ops::shared::simd::Isa;

use crate::ops::gelu::GeluApproximation;

unary_attr_fused_kernels!(
    GeluApproximation,
    run_gelu,
    crate::ops::shared::predicate::supports_unary_half,
    run_gelu_tile,
    pair_gelu_tile,
    GeluCpuScalarKernel,
    GeluCpuSseKernel,
    GeluCpuAvx2Kernel,
    GeluCpuAvx512Kernel
);

/// The F64 kernels, a separate priority band.
pub(in crate::ops::gelu) mod f64_kernels {
    use super::{GeluApproximation, run_gelu_f64};

    crate::unary_attr_kernels_with!(
        GeluApproximation,
        run_gelu_f64,
        crate::ops::shared::predicate::supports_unary_f64,
        GeluF64CpuScalarKernel,
        GeluF64CpuSseKernel,
        GeluF64CpuAvx2Kernel,
        GeluF64CpuAvx512Kernel
    );
}

/// F32 tile. Half keeps `GeluErfHalfBody` on the ordinary kernel, which preserves an underflowed `-0`.
fn run_gelu_tile(kind: &GeluApproximation, call: TileCall<'_>) -> Result<(), TileFailure> {
    match kind {
        GeluApproximation::Erf => fusion_tiles::unary(GeluErfBody, call),
        GeluApproximation::Tanh => fusion_tiles::unary(GeluTanhBody, call),
    }
}

fn pair_gelu_tile(left: &GeluApproximation, right: &GeluApproximation, call: TileCall<'_>) {
    use GeluApproximation::{Erf, Tanh};
    match (*left, *right) {
        (Erf, Erf) => fusion_tiles::unary_pair(GeluErfBody, GeluErfBody, call),
        (Erf, Tanh) => fusion_tiles::unary_pair(GeluErfBody, GeluTanhBody, call),
        (Tanh, Erf) => fusion_tiles::unary_pair(GeluTanhBody, GeluErfBody, call),
        (Tanh, Tanh) => fusion_tiles::unary_pair(GeluTanhBody, GeluTanhBody, call),
    }
}

fn run_gelu(
    approximate: &GeluApproximation,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    match approximate {
        GeluApproximation::Erf => run_unary_float((GeluErfBody, GeluErfHalfBody), isa, call),
        GeluApproximation::Tanh => run_unary_float((GeluTanhBody, GeluTanhBody), isa, call),
    }
}

fn run_gelu_f64(
    approximate: &GeluApproximation,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    match approximate {
        GeluApproximation::Erf => run_unary_body_of::<_, f64>(GeluErfBody, isa, call),
        GeluApproximation::Tanh => run_unary_body_of::<_, f64>(GeluTanhBody, isa, call),
    }
}

#[derive(Clone, Copy)]
struct GeluErfBody;

impl UnaryBody for GeluErfBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        gelu_erf_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        gelu_erf_f64(input)
    }
}

/// Erf GELU for F16 and BF16: ATen keeps the sign of an underflowed negative result (`-0`), where
/// its F32 kernel stores `+0`.
#[derive(Clone, Copy)]
struct GeluErfHalfBody;

impl UnaryBody for GeluErfHalfBody {
    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        gelu_erf_half_lanes(input)
    }
}

#[derive(Clone, Copy)]
struct GeluTanhBody;

impl UnaryBody for GeluTanhBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        gelu_tanh_lanes(input)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        gelu_tanh_f64(input)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::gelu) struct GeluGrad {
    pub approximate: GeluApproximation,
}

impl BinaryBody for GeluGrad {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, seed: L, input: L) -> L {
        match self.approximate {
            GeluApproximation::Erf => gelu_erf_grad(seed, input),
            GeluApproximation::Tanh => gelu_tanh_grad(seed, input),
        }
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, seed: L, input: L) -> L {
        match self.approximate {
            GeluApproximation::Erf => gelu_erf_vjp_f64(seed, input),
            GeluApproximation::Tanh => gelu_tanh_vjp_f64(seed, input),
        }
    }
}

const _: () = {
    use crate::kernel::Kernel;
    assert!(GeluCpuScalarKernel::TILE.is_some());
    assert!(GeluCpuSseKernel::TILE.is_some());
    assert!(GeluCpuAvx2Kernel::TILE.is_some());
    assert!(GeluCpuAvx512Kernel::TILE.is_some());
    assert!(f64_kernels::GeluF64CpuScalarKernel::TILE.is_none());
    assert!(f64_kernels::GeluF64CpuSseKernel::TILE.is_none());
    assert!(f64_kernels::GeluF64CpuAvx2Kernel::TILE.is_none());
    assert!(f64_kernels::GeluF64CpuAvx512Kernel::TILE.is_none());
};
