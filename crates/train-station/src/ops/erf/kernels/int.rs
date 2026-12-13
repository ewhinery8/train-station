//! Integer and Bool `erf`: convert to F32 in the load, then apply the F32 body.

use crate::ops::erf::{ERF, kernels::cpu::ErfBody};
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<ErfBody>,
    ERF,
    "erf",
    ErfIntCpuPortableKernel,
    ErfIntCpuAvx2Kernel
);
