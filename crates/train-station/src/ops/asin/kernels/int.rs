//! Integer and Bool `asin`: convert to F32 in the load, then apply the F32 body.

use crate::ops::asin::{ASIN, kernels::cpu::AsinBody};
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<AsinBody>,
    ASIN,
    "asin",
    AsinIntCpuPortableKernel,
    AsinIntCpuAvx2Kernel
);
