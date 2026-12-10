//! Integer and Bool `expm1`: convert to F32 in the load, then apply the F32 body.

use super::cpu::Expm1Body;
use crate::ops::expm1::EXPM1;
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<Expm1Body>,
    EXPM1,
    "expm1",
    Expm1IntCpuPortableKernel,
    Expm1IntCpuAvx2Kernel
);
