//! Integer and Bool `sqrt`: convert to F32 in the load, then apply the F32 body.

use super::cpu::SqrtBody;
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;
use crate::ops::sqrt::SQRT;

integer_kernels!(
    PromotedBody<SqrtBody>,
    SQRT,
    "sqrt",
    SqrtIntCpuPortableKernel,
    SqrtIntCpuAvx2Kernel
);
