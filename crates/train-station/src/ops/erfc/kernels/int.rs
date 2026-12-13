//! Integer and Bool `erfc`: convert to F32 in the load, then apply the F32 body.

use crate::ops::erfc::{ERFC, kernels::cpu::ErfcBody};
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<ErfcBody>,
    ERFC,
    "erfc",
    ErfcIntCpuPortableKernel,
    ErfcIntCpuAvx2Kernel
);
