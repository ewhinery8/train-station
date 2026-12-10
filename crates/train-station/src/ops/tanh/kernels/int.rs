//! Integer and Bool `tanh`: convert to F32 in the load, then apply the F32 body.

use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;
use crate::ops::tanh::{TANH, kernels::cpu::TanhBody};

integer_kernels!(
    PromotedBody<TanhBody>,
    TANH,
    "tanh",
    TanhIntCpuPortableKernel,
    TanhIntCpuAvx2Kernel
);
