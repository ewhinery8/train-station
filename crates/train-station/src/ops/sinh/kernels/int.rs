//! Integer and Bool `sinh`: convert to F32 in the load, then apply the F32 body.

use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;
use crate::ops::sinh::{SINH, kernels::cpu::SinhBody};

integer_kernels!(
    PromotedBody<SinhBody>,
    SINH,
    "sinh",
    SinhIntCpuPortableKernel,
    SinhIntCpuAvx2Kernel
);
