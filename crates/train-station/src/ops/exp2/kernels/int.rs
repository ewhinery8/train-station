//! Integer and Bool `exp2`: convert to F32 in the load, then apply the F32 body.

use super::cpu::Exp2Body;
use crate::ops::exp2::EXP2;
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<Exp2Body>,
    EXP2,
    "exp2",
    Exp2IntCpuPortableKernel,
    Exp2IntCpuAvx2Kernel
);
