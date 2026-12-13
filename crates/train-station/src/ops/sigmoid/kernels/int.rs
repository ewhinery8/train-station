//! Integer and Bool `sigmoid`: convert to F32 in the load, then apply the F32 body.

use crate::ops::shared::int::ops::integer_kernels;
use crate::ops::shared::unary::promoted::PromotedBody;
use crate::ops::sigmoid::{SIGMOID, kernels::cpu::SigmoidBody};

integer_kernels!(
    PromotedBody<SigmoidBody>,
    SIGMOID,
    "sigmoid",
    SigmoidIntCpuPortableKernel,
    SigmoidIntCpuAvx2Kernel
);
