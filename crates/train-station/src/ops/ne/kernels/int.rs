//! Integer `ne`: exact on every integer dtype (Bool runs as `u8`), Bool out.

use crate::ops::ne::NE;
use crate::ops::shared::int::ops::{integer_compare_body, integer_kernels};

integer_compare_body!(NeIntBody, Ne, !=);

integer_kernels!(
    NeIntBody,
    NE,
    "ne",
    NeIntCpuPortableKernel,
    NeIntCpuAvx2Kernel
);
