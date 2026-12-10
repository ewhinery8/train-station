//! Integer and Bool `sin`: convert to F32 in the load, then apply the F32 body.

use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;
use crate::ops::sin::{SIN, kernels::cpu::SinBody};

integer_kernels!(
    PromotedBody<SinBody>,
    SIN,
    "sin",
    SinIntCpuPortableKernel,
    SinIntCpuAvx2Kernel
);
