//! Integer and Bool `tan`: convert to F32 in the load, then apply the F32 body.

use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;
use crate::ops::tan::{TAN, kernels::cpu::TanBody};

integer_kernels!(
    PromotedBody<TanBody>,
    TAN,
    "tan",
    TanIntCpuPortableKernel,
    TanIntCpuAvx2Kernel
);
