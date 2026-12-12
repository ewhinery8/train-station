//! Out-of-place unary `neg`. Matches `torch.neg` on F32, F64, F16, BF16, C64, C128 and the integers `i8`, `i16`, `i32`, `i64`, `u8` on CPU (wrapping integer arithmetic, no integer gradient).

mod kernels;

crate::unary_math! {
    op: Neg,
    install: install_neg,
    identity: NEG,
    name: "neg",
    kernel_version: "1.0.0",
    forward: neg,
    inplace: neg_,
    kernels: [NegCpuScalarKernel, NegCpuSseKernel, NegCpuAvx2Kernel, NegCpuAvx512Kernel],
    f64_kernels: [NegF64CpuScalarKernel, NegF64CpuSseKernel, NegF64CpuAvx2Kernel, NegF64CpuAvx512Kernel],
    integers: [int, crate::ops::shared::predicate::REAL_FLOAT_SIGNED_INT_COMPLEX_DTYPES],
    body: kernels::cpu::NegBody,
    vjp: negate,
}

#[inline]
#[track_caller]
fn neg_or_panic(tensor: &crate::tensor::Tensor) -> crate::tensor::Tensor {
    match tensor.neg() {
        Ok(result) => result,
        Err(error) => panic!("{:?}: {}", error.kind(), error.message()),
    }
}

impl std::ops::Neg for &crate::tensor::Tensor {
    type Output = crate::tensor::Tensor;
    /// Calls [`Tensor::neg`](crate::Tensor::neg).
    ///
    /// # Panics
    ///
    /// Panics at the caller with the error's [`ErrorKind`](crate::ErrorKind) and message if the
    /// call fails.
    #[inline]
    #[track_caller]
    fn neg(self) -> crate::tensor::Tensor {
        neg_or_panic(self)
    }
}

impl std::ops::Neg for crate::tensor::Tensor {
    type Output = crate::tensor::Tensor;
    /// Calls [`Tensor::neg`](crate::Tensor::neg).
    ///
    /// # Panics
    ///
    /// Panics at the caller with the error's [`ErrorKind`](crate::ErrorKind) and message if the
    /// call fails.
    #[inline]
    #[track_caller]
    fn neg(self) -> crate::tensor::Tensor {
        neg_or_panic(&self)
    }
}

pub use kernels::int::{NegIntCpuAvx2Kernel, NegIntCpuPortableKernel, NegIntCpuSseKernel};
