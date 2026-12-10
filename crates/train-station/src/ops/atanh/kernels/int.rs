//! Integer and Bool `atanh`: convert to F32 in the load, then apply the F32 body.

use crate::ops::atanh::{ATANH, kernels::cpu::AtanhBody};
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<AtanhBody>,
    ATANH,
    "atanh",
    AtanhIntCpuPortableKernel,
    AtanhIntCpuAvx2Kernel
);
