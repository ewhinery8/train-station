//! Integer and Bool `acos`: convert to F32 in the load, then apply the F32 body.

use crate::ops::acos::{ACOS, kernels::cpu::AcosBody};
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<AcosBody>,
    ACOS,
    "acos",
    AcosIntCpuPortableKernel,
    AcosIntCpuAvx2Kernel
);
