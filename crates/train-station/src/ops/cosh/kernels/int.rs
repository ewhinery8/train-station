//! Integer and Bool `cosh`: convert to F32 in the load, then apply the F32 body.

use crate::ops::cosh::{COSH, kernels::cpu::CoshBody};
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<CoshBody>,
    COSH,
    "cosh",
    CoshIntCpuPortableKernel,
    CoshIntCpuAvx2Kernel
);
