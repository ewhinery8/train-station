//! Integer and Bool `acosh`: convert to F32 in the load, then apply the F32 body.

use crate::ops::acosh::{ACOSH, kernels::cpu::AcoshBody};
use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;

integer_kernels!(
    PromotedBody<AcoshBody>,
    ACOSH,
    "acosh",
    AcoshIntCpuPortableKernel,
    AcoshIntCpuAvx2Kernel
);
