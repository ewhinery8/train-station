//! Integer `le`: exact on every integer dtype (Bool runs as `u8`), Bool out.

use crate::ops::le::LE;
use crate::ops::shared::int::ops::{integer_compare_body, integer_kernels};

integer_compare_body!(LeIntBody, Le, <=);

integer_kernels!(
    LeIntBody,
    LE,
    "le",
    LeIntCpuPortableKernel,
    LeIntCpuAvx2Kernel
);
