//! Integer and Bool `cos`: convert to F32 in the load, then apply the F32 body.

use crate::ops::cos::{COS, kernels::cpu::CosBody};
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<CosBody>,
    COS,
    "cos",
    CosIntCpuPortableKernel,
    CosIntCpuAvx2Kernel
);
