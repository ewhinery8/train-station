//! Integer and Bool `reciprocal`: the element converts to `f32` in the load (round to nearest,
//! ties to even) and the F32 body runs on it, so `1 / 0` is `+inf` and `1 / i64::MIN` is the
//! reciprocal of its F32 rounding, as `torch.reciprocal` of an integer gives.

use super::cpu::ReciprocalBody;
use crate::ops::reciprocal::RECIPROCAL;
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<ReciprocalBody>,
    RECIPROCAL,
    "reciprocal",
    ReciprocalIntCpuPortableKernel,
    ReciprocalIntCpuAvx2Kernel
);
