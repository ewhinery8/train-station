//! Integer and Bool `exp`: convert to F32 in the load, then apply the F32 body.

use super::cpu::ExpBody;
use crate::ops::exp::EXP;
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<ExpBody>,
    EXP,
    "exp",
    ExpIntCpuPortableKernel,
    ExpIntCpuAvx2Kernel
);
