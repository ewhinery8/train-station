//! Wrapped-number method signatures shared by scalar arithmetic families.

macro_rules! scalar_methods {
    ($op:literal, $out:ident, $inplace:ident, $cout:ident, $cinplace:ident, $wout:ident, $winplace:ident, $what:literal, $note:literal, $errors:literal) => {
        impl $crate::tensor::Tensor {
            #[doc = concat!("Out-of-place ", $what, " with a scalar operand (`torch.", $what, "` with a Python number).\n\n`rhs` is a [`ScalarRhs`](crate::ScalarRhs): an integer or Bool scalar keeps an integer tensor's dtype, and a float scalar promotes an integer or Bool tensor to F32. ", $note, "\n\n# Errors\n\n[`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the tensor's dtype does not support the operation or `rhs` does not convert to the computation dtype. [`ErrorKind::Device`](crate::ErrorKind::Device) for a non-CPU tensor.", $errors)]
            pub fn $out(&self, rhs: impl Into<$crate::tensor::ScalarRhs>) -> Result<Self, $crate::TensorError> {
                $crate::ops::add::scalar_rhs::forward::<$op>(
                    self,
                    rhs.into(),
                )
            }

            #[doc = concat!("In-place [`Tensor::", stringify!($out), "`](crate::Tensor::", stringify!($out), "): writes the result into `self`.\n\n# Errors\n\nAs [`Tensor::", stringify!($out), "`](crate::Tensor::", stringify!($out), "), plus [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the result does not have `self`'s dtype (a float scalar on an integer tensor, for example) and [`ErrorKind::Gradient`](crate::ErrorKind::Gradient) if `self` is a requires-grad leaf while gradient recording is on. A failed call leaves `self` unchanged.")]
            pub fn $inplace(&mut self, rhs: impl Into<$crate::tensor::ScalarRhs>) -> Result<(), $crate::TensorError> {
                $crate::ops::add::scalar_rhs::inplace::<$op>(
                    self,
                    rhs.into(),
                )
            }

            #[doc = concat!("Out-of-place ", $what, " with a complex scalar operand ([`C64`](crate::C64)).\n\nSame as [`Tensor::", stringify!($out), "`](crate::Tensor::", stringify!($out), ").\n\n# Errors\n\nAs [`Tensor::", stringify!($out), "`](crate::Tensor::", stringify!($out), ").")]
            pub fn $cout(&self, rhs: impl Into<$crate::tensor::ScalarRhs>) -> Result<Self, $crate::TensorError> {
                $crate::ops::add::scalar_rhs::forward::<$op>(
                    self,
                    rhs.into(),
                )
            }

            #[doc = concat!("In-place ", $what, " with a complex scalar operand ([`C64`](crate::C64)).\n\nSame as [`Tensor::", stringify!($inplace), "`](crate::Tensor::", stringify!($inplace), ").\n\n# Errors\n\nAs [`Tensor::", stringify!($inplace), "`](crate::Tensor::", stringify!($inplace), ").")]
            pub fn $cinplace(&mut self, rhs: impl Into<$crate::tensor::ScalarRhs>) -> Result<(), $crate::TensorError> {
                $crate::ops::add::scalar_rhs::inplace::<$op>(
                    self,
                    rhs.into(),
                )
            }

            #[doc = concat!("Out-of-place ", $what, " with a complex scalar operand ([`C128`](crate::C128)).\n\nSame as [`Tensor::", stringify!($out), "`](crate::Tensor::", stringify!($out), ").\n\n# Errors\n\nAs [`Tensor::", stringify!($out), "`](crate::Tensor::", stringify!($out), ").")]
            pub fn $wout(&self, rhs: impl Into<$crate::tensor::ScalarRhs>) -> Result<Self, $crate::TensorError> {
                $crate::ops::add::scalar_rhs::forward::<$op>(
                    self,
                    rhs.into(),
                )
            }

            #[doc = concat!("In-place ", $what, " with a complex scalar operand ([`C128`](crate::C128)).\n\nSame as [`Tensor::", stringify!($inplace), "`](crate::Tensor::", stringify!($inplace), ").\n\n# Errors\n\nAs [`Tensor::", stringify!($inplace), "`](crate::Tensor::", stringify!($inplace), ").")]
            pub fn $winplace(&mut self, rhs: impl Into<$crate::tensor::ScalarRhs>) -> Result<(), $crate::TensorError> {
                $crate::ops::add::scalar_rhs::inplace::<$op>(
                    self,
                    rhs.into(),
                )
            }
        }
    };
}

pub(crate) use scalar_methods;
