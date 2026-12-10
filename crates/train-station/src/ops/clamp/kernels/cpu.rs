use crate::dtype::{BF16_DTYPE, Bf16, F16, F16_DTYPE, F32_DTYPE};
use crate::error::TensorError;
use crate::kernel::{KernelCall, KernelOutcome, TileCall, TileFailure};
use crate::ops::shared::bodies::{BinaryBody, UnaryBody};
use crate::ops::shared::drivers::run::{run_unary_body, run_unary_body_of};
use crate::ops::shared::fusion_tiles::{self, unary_attr_fused_kernels};
use crate::ops::shared::lane_ops::LaneOps;
use crate::ops::shared::lanes::{Lanes, WideLanes};
use crate::ops::shared::math::act::{clamp_grad, clamp_lanes, clamp_side_grad};
use crate::ops::shared::math::act_f64::{clamp_f64, clamp_grad_f64, clamp_side_grad_f64};
use crate::ops::shared::simd::Isa;

use crate::ops::clamp::{ClampBounds, bounds_in};

unary_attr_fused_kernels!(
    ClampBounds,
    run_clamp,
    crate::ops::shared::predicate::supports_unary_half,
    run_clamp_tile,
    pair_clamp_tile,
    ClampCpuScalarKernel,
    ClampCpuSseKernel,
    ClampCpuAvx2Kernel,
    ClampCpuAvx512Kernel
);

/// The F64 kernels, a separate priority band.
pub(in crate::ops::clamp) mod f64_kernels {
    use super::run_clamp_f64;

    crate::unary_attr_kernels_with!(
        super::ClampBounds,
        run_clamp_f64,
        crate::ops::shared::predicate::supports_unary_f64,
        ClampF64CpuScalarKernel,
        ClampF64CpuSseKernel,
        ClampF64CpuAvx2Kernel,
        ClampF64CpuAvx512Kernel
    );
}

/// F32 fusion body. NaN bounds fill NaN; ordered bounds use the same body as `run_clamp`.
fn clamp_tile_body(bounds: ClampBounds) -> Option<ClampBody> {
    let (min, max) = bounds_in(F32_DTYPE.identity(), bounds);
    if min.is_nan() || max.is_nan() {
        None
    } else {
        Some(ClampBody { min, max })
    }
}

fn run_clamp_tile(bounds: &ClampBounds, call: TileCall<'_>) -> Result<(), TileFailure> {
    match clamp_tile_body(*bounds) {
        None => fusion_tiles::unary(NanFillBody, call),
        Some(body) => fusion_tiles::unary(body, call),
    }
}

fn pair_clamp_tile(left: &ClampBounds, right: &ClampBounds, call: TileCall<'_>) {
    match (clamp_tile_body(*left), clamp_tile_body(*right)) {
        (None, None) => fusion_tiles::unary_pair(NanFillBody, NanFillBody, call),
        (None, Some(body)) => fusion_tiles::unary_pair(NanFillBody, body, call),
        (Some(body), None) => fusion_tiles::unary_pair(body, NanFillBody, call),
        (Some(left), Some(right)) => fusion_tiles::unary_pair(left, right, call),
    }
}

/// F32, F16 and BF16 on F32 lanes. A half element is widened exactly and its bounds were rounded
/// to the format first (ATen converts the Scalar bound to the tensor dtype), so the compares and
/// the one rounding on store are those of the half type.
fn run_clamp(
    bounds: &ClampBounds,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let identity = call.inputs()[0].spec().dtype;
    let (min, max) = bounds_in(identity, *bounds);

    // ATen fills NaN when either bound is NaN, even for a NaN-free input. Choosing the body
    // here keeps the ordinary body free of a per-call test.
    if min.is_nan() || max.is_nan() {
        return run_float((NanFillBody, identity), isa, call);
    }

    run_float((ClampBody { min, max }, identity), isa, call)
}

fn run_float<B: UnaryBody>(
    (body, identity): (B, crate::dtype::DtypeIdentity),
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    if identity == F16_DTYPE.identity() {
        run_unary_body_of::<B, F16>(body, isa, call)
    } else if identity == BF16_DTYPE.identity() {
        run_unary_body_of::<B, Bf16>(body, isa, call)
    } else {
        run_unary_body(body, isa, call)
    }
}

fn run_clamp_f64(
    bounds: &ClampBounds,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let (min, max) = (bounds.min(), bounds.max());

    if min.is_nan() || max.is_nan() {
        return run_unary_body_of::<_, f64>(NanFillBody, isa, call);
    }

    run_unary_body_of::<_, f64>(ClampBody { min, max }, isa, call)
}

#[derive(Clone, Copy)]
struct NanFillBody;

impl UnaryBody for NanFillBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, _input: L) -> L {
        L::splat(f32::NAN)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, _input: L) -> L {
        <L as WideLanes>::splat(f64::NAN)
    }
}

/// The bounds are f64: F64 lanes compare them as given; the f32 lanes narrow a bound that
/// `bounds_in` already rounded to the format, which is exact.
#[derive(Clone, Copy)]
struct ClampBody {
    min: f64,
    max: f64,
}

impl UnaryBody for ClampBody {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, input: L) -> L {
        clamp_lanes(input, self.min as f32, self.max as f32)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, input: L) -> L {
        clamp_f64(input, self.min, self.max)
    }
}

#[derive(Clone, Copy)]
pub(in crate::ops::clamp) struct ClampGrad {
    pub min: f64,
    pub max: f64,
}

impl BinaryBody for ClampGrad {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, seed: L, input: L) -> L {
        clamp_grad(seed, input, self.min as f32, self.max as f32)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, seed: L, input: L) -> L {
        clamp_grad_f64(seed, input, (self.min, self.max))
    }
}

/// The one-sided gradient: `ABOVE` is `clamp_min` (seed where `x > bound`), else `clamp_max`
/// (`x < bound`); the side is a compile-time choice, so a lane carries no per-element test.
#[derive(Clone, Copy)]
pub(in crate::ops::clamp) struct ClampSideGrad<const ABOVE: bool> {
    pub bound: f64,
}

impl<const ABOVE: bool> BinaryBody for ClampSideGrad<ABOVE> {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, seed: L, input: L) -> L {
        clamp_side_grad::<ABOVE, L>(seed, input, self.bound as f32)
    }

    #[inline(always)]
    fn apply_f64<L: LaneOps<Elem = f64> + WideLanes>(self, seed: L, input: L) -> L {
        clamp_side_grad_f64::<ABOVE, L>(seed, input, self.bound)
    }
}

const _: () = {
    use crate::kernel::Kernel;
    assert!(ClampCpuScalarKernel::TILE.is_some());
    assert!(ClampCpuSseKernel::TILE.is_some());
    assert!(ClampCpuAvx2Kernel::TILE.is_some());
    assert!(ClampCpuAvx512Kernel::TILE.is_some());
    assert!(f64_kernels::ClampF64CpuScalarKernel::TILE.is_none());
    assert!(f64_kernels::ClampF64CpuSseKernel::TILE.is_none());
    assert!(f64_kernels::ClampF64CpuAvx2Kernel::TILE.is_none());
    assert!(f64_kernels::ClampF64CpuAvx512Kernel::TILE.is_none());
};
