//! Integer and Bool `atan`: convert to F32 in the load, then apply the F32 body.

use crate::ops::atan::{ATAN, kernels::cpu::AtanBody};
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<AtanBody>,
    ATAN,
    "atan",
    AtanIntCpuPortableKernel,
    AtanIntCpuAvx2Kernel
);
