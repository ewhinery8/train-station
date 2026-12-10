//! Integer and Bool `log1p`: convert to F32 in the load, then apply the F32 body.

use super::cpu::Log1pBody;
use crate::ops::log1p::LOG1P;
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<Log1pBody>,
    LOG1P,
    "log1p",
    Log1pIntCpuPortableKernel,
    Log1pIntCpuAvx2Kernel
);
