//! Integer and Bool `rsqrt`: convert to F32 in the load, then apply the F32 body.

use super::cpu::RsqrtBody;
use crate::ops::rsqrt::RSQRT;
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<RsqrtBody>,
    RSQRT,
    "rsqrt",
    RsqrtIntCpuPortableKernel,
    RsqrtIntCpuAvx2Kernel
);
