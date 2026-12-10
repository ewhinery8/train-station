//! Integer `eq`: exact on every integer dtype (Bool runs as `u8`), Bool out.

use crate::ops::eq::EQ;
use crate::ops::shared::int::ops::{integer_compare_body, integer_kernels};

integer_compare_body!(EqIntBody, Eq, ==);

integer_kernels!(
    EqIntBody,
    EQ,
    "eq",
    EqIntCpuPortableKernel,
    EqIntCpuAvx2Kernel
);
