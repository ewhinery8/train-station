//! Integer and Bool `log`: convert to F32 in the load, then apply the F32 body.

use super::cpu::LogBody;
use crate::ops::log::LOG;
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<LogBody>,
    LOG,
    "log",
    LogIntCpuPortableKernel,
    LogIntCpuAvx2Kernel
);
