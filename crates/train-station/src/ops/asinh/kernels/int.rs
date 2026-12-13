//! Integer and Bool `asinh`: convert to F32 in the load, then apply the F32 body.

use crate::ops::asinh::{ASINH, kernels::cpu::AsinhBody};
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<AsinhBody>,
    ASINH,
    "asinh",
    AsinhIntCpuPortableKernel,
    AsinhIntCpuAvx2Kernel
);
