//! Integer `lt`: exact on every integer dtype (Bool runs as `u8`), Bool out.

use crate::ops::lt::LT;
use crate::ops::shared::int::ops::{integer_compare_body, integer_kernels};

integer_compare_body!(LtIntBody, Lt, <);

integer_kernels!(
    LtIntBody,
    LT,
    "lt",
    LtIntCpuPortableKernel,
    LtIntCpuAvx2Kernel
);
