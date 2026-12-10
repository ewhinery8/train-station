//! Integer and Bool `log2`: convert to F32 in the load, then apply the F32 body.

use super::cpu::Log2Body;
use crate::ops::log2::LOG2;
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<Log2Body>,
    LOG2,
    "log2",
    Log2IntCpuPortableKernel,
    Log2IntCpuAvx2Kernel
);
