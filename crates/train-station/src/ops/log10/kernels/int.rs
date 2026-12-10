//! Integer and Bool `log10`: convert to F32 in the load, then apply the F32 body.

use super::cpu::Log10Body;
use crate::ops::log10::LOG10;
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<Log10Body>,
    LOG10,
    "log10",
    Log10IntCpuPortableKernel,
    Log10IntCpuAvx2Kernel
);
