//! Wrapped-number method signatures shared by scalar arithmetic families.

macro_rules! scalar_methods {
    ($op:literal, $out:ident, $inplace:ident, $cout:ident, $cinplace:ident, $wout:ident, $winplace:ident, $what:literal) => {
        impl $crate::tensor::Tensor {
            #[doc = concat!("Out-of-place ", $what, " of a wrapped scalar.\n\nAn integer or Bool scalar keeps an integer tensor dtype; a float scalar promotes an integer or Bool tensor to F32. True division yields a floating or complex dtype.\n\n# Errors\n\n[`crate::ErrorKind::Dtype`], [`crate::ErrorKind::Device`], or [`crate::ErrorKind::Shape`].")]
            pub fn $out(&self, rhs: impl Into<$crate::tensor::ScalarRhs>) -> Result<Self, $crate::TensorError> {
                $crate::ops::add::scalar_rhs::forward::<$op>(
                    self,
                    rhs.into(),
                )
            }

            #[doc = concat!("Snapshot in-place ", $what, " of a wrapped scalar.\n\nThe scalar is converted with the wrapped-number class. A result dtype other than this handle's dtype is refused before the update.\n\n# Errors\n\n[`crate::ErrorKind::Dtype`], [`crate::ErrorKind::Device`], or [`crate::ErrorKind::Shape`]. A failed update leaves the previous handle unchanged.")]
            pub fn $inplace(&mut self, rhs: impl Into<$crate::tensor::ScalarRhs>) -> Result<(), $crate::TensorError> {
                $crate::ops::add::scalar_rhs::inplace::<$op>(
                    self,
                    rhs.into(),
                )
            }

            #[doc = concat!("Out-of-place ", $what, " of a wrapped scalar.\n\nUses the same scalar promotion as the real-scalar entry.\n\n# Errors\n\n[`crate::ErrorKind::Dtype`], [`crate::ErrorKind::Device`], or [`crate::ErrorKind::Shape`].")]
            pub fn $cout(&self, rhs: impl Into<$crate::tensor::ScalarRhs>) -> Result<Self, $crate::TensorError> {
                $crate::ops::add::scalar_rhs::forward::<$op>(
                    self,
                    rhs.into(),
                )
            }

            #[doc = concat!("Snapshot in-place ", $what, " of a wrapped scalar.\n\n# Errors\n\n[`crate::ErrorKind::Dtype`] when the scalar result cannot be written in this handle's dtype.")]
            pub fn $cinplace(&mut self, rhs: impl Into<$crate::tensor::ScalarRhs>) -> Result<(), $crate::TensorError> {
                $crate::ops::add::scalar_rhs::inplace::<$op>(
                    self,
                    rhs.into(),
                )
            }

            #[doc = concat!("Out-of-place ", $what, " of a wrapped scalar.\n\n# Errors\n\n[`crate::ErrorKind::Dtype`], [`crate::ErrorKind::Device`], or [`crate::ErrorKind::Shape`].")]
            pub fn $wout(&self, rhs: impl Into<$crate::tensor::ScalarRhs>) -> Result<Self, $crate::TensorError> {
                $crate::ops::add::scalar_rhs::forward::<$op>(
                    self,
                    rhs.into(),
                )
            }

            #[doc = concat!("Snapshot in-place ", $what, " of a wrapped scalar.\n\n# Errors\n\n[`crate::ErrorKind::Dtype`] when the scalar result cannot be written in this handle's dtype.")]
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
