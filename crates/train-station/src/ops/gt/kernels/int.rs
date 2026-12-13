//! Integer `gt`: exact on every integer dtype (Bool runs as `u8`), Bool out.

use crate::ops::gt::GT;
use crate::ops::shared::int::ops::{integer_compare_body, integer_kernels};

integer_compare_body!(GtIntBody, Gt, >);

integer_kernels!(
    GtIntBody,
    GT,
    "gt",
    GtIntCpuPortableKernel,
    GtIntCpuAvx2Kernel
);
