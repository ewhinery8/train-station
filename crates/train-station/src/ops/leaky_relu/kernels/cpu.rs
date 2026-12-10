use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome, TileCall, TileFailure};
use crate::ops::shared::attr_unary::run_unary_float;
use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::drivers::run::run_unary_body_of;
use crate::ops::shared::fusion_tiles::{self, unary_attr_fused_kernels};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};
use crate::ops::shared::math::act::{leaky_relu_grad, leaky_relu_lanes};
use crate::ops::shared::math::act_f64::{leaky_relu_f64, leaky_relu_vjp_f64};
use crate::ops::shared::simd::Isa;

unary_attr_fused_kernels!(
    f64,
    run_leaky,
    crate::ops::shared::predicate::supports_unary_half,
    run_leaky_tile,
    pair_leaky_tile,
    LeakyReluCpuScalarKernel,
    LeakyReluCpuSseKernel,
    LeakyReluCpuAvx2Kernel,
    LeakyReluCpuAvx512Kernel
);

/// The F64 kernels, a separate priority band.
pub(in crate::ops::leaky_relu) mod f64_kernels {
    use super::run_leaky_f64;

    crate::unary_attr_kernels_with!(
        f64,
        run_leaky_f64,
        crate::ops::shared::predicate::supports_unary_f64,
        LeakyReluF64CpuScalarKernel,
        LeakyReluF64CpuSseKernel,
        LeakyReluF64CpuAvx2Kernel,
        LeakyReluF64CpuAvx512Kernel
    );
}

fn leaky_tile(slope: f64) -> LeakyReluBody {
    LeakyReluBody { slope }
}

fn run_leaky_tile(slope: &f64, call: TileCall<'_>) -> Result<(), TileFailure> {
    fusion_tiles::unary(leaky_tile(*slope), call)
}

fn pair_leaky_tile(left: &f64, right: &f64, call: TileCall<'_>) {
    fusion_tiles::unary_pair(leaky_tile(*left), leaky_tile(*right), call)
}

fn run_leaky(
    slope: &f64,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let body = LeakyReluBody { slope: *slope };
    run_unary_float((body, body), isa, call)
}

fn run_leaky_f64(
    slope: &f64,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    run_unary_body_of::<_, f64>(LeakyReluBody { slope: *slope }, isa, call)
}

#[derive(Clone, Copy)]
struct LeakyReluBody {
    slope: f64,
}

impl UnaryBody for LeakyReluBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        leaky_relu_lanes(input, self.slope as f32)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        leaky_relu_f64(input, self.slope)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::leaky_relu) struct LeakyReluGrad {
    pub slope: f64,
}

impl BinaryBody for LeakyReluGrad {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, seed: L, input: L) -> L {
        leaky_relu_grad(seed, input, self.slope as f32)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, seed: L, input: L) -> L {
        leaky_relu_vjp_f64(seed, input, self.slope)
    }
}

const _: () = {
    use crate::kernel::Kernel;
    assert!(LeakyReluCpuScalarKernel::TILE.is_some());
    assert!(LeakyReluCpuSseKernel::TILE.is_some());
    assert!(LeakyReluCpuAvx2Kernel::TILE.is_some());
    assert!(LeakyReluCpuAvx512Kernel::TILE.is_some());
    assert!(f64_kernels::LeakyReluF64CpuScalarKernel::TILE.is_none());
    assert!(f64_kernels::LeakyReluF64CpuSseKernel::TILE.is_none());
    assert!(f64_kernels::LeakyReluF64CpuAvx2Kernel::TILE.is_none());
    assert!(f64_kernels::LeakyReluF64CpuAvx512Kernel::TILE.is_none());
};
