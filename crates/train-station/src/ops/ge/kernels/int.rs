//! Integer `ge`: exact on every integer dtype (Bool runs as `u8`), Bool out.

use crate::ops::ge::GE;
use crate::ops::shared::int::ops::{integer_compare_body, integer_kernels};

integer_compare_body!(GeIntBody, Ge, >=);

integer_kernels!(
    GeIntBody,
    GE,
    "ge",
    GeIntCpuPortableKernel,
    GeIntCpuAvx2Kernel
);
