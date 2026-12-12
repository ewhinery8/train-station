//! `std::ops` operators of the binary tensor operations: each delegates to the `Result` method
//! and panics at the caller with its kind and message on error.

/// `Trait<&Tensor|Tensor> for &Tensor|Tensor` and `TraitAssign<&Tensor|Tensor> for Tensor`
/// delegating to `$call` and `$inplace`.
///
/// The calls are written `Tensor::$call(..)` so a by-value receiver cannot resolve to the
/// operator trait method of the same name.
macro_rules! binary_operators {
    ($trait:ident::$method:ident, $assign:ident::$assign_method:ident, $call:ident, $inplace:ident) => {
        impl std::ops::$trait<&Tensor> for &Tensor {
            type Output = Tensor;
            #[doc = concat!(
                "Calls [`Tensor::", stringify!($call), "`](crate::Tensor::", stringify!($call), ")."
            )]
            ///
            /// # Panics
            ///
            /// Panics at the caller with the error's [`ErrorKind`](crate::ErrorKind) and message if
            /// the call fails.
            #[inline]
            #[track_caller]
            fn $method(self, other: &Tensor) -> Tensor {
                match Tensor::$call(self, other) {
                    Ok(result) => result,
                    Err(error) => panic!("{:?}: {}", error.kind(), error.message()),
                }
            }
        }

        impl std::ops::$trait<&Tensor> for Tensor {
            type Output = Tensor;
            #[doc = concat!(
                "Calls [`Tensor::", stringify!($call), "`](crate::Tensor::", stringify!($call), ")."
            )]
            ///
            /// # Panics
            ///
            /// Panics at the caller with the error's [`ErrorKind`](crate::ErrorKind) and message if
            /// the call fails.
            #[inline]
            #[track_caller]
            fn $method(self, other: &Tensor) -> Tensor {
                match Tensor::$call(&self, other) {
                    Ok(result) => result,
                    Err(error) => panic!("{:?}: {}", error.kind(), error.message()),
                }
            }
        }

        impl std::ops::$trait<Tensor> for &Tensor {
            type Output = Tensor;
            #[doc = concat!(
                "Calls [`Tensor::", stringify!($call), "`](crate::Tensor::", stringify!($call), ")."
            )]
            ///
            /// # Panics
            ///
            /// Panics at the caller with the error's [`ErrorKind`](crate::ErrorKind) and message if
            /// the call fails.
            #[inline]
            #[track_caller]
            fn $method(self, other: Tensor) -> Tensor {
                match Tensor::$call(self, &other) {
                    Ok(result) => result,
                    Err(error) => panic!("{:?}: {}", error.kind(), error.message()),
                }
            }
        }

        impl std::ops::$trait<Tensor> for Tensor {
            type Output = Tensor;
            #[doc = concat!(
                "Calls [`Tensor::", stringify!($call), "`](crate::Tensor::", stringify!($call), ")."
            )]
            ///
            /// # Panics
            ///
            /// Panics at the caller with the error's [`ErrorKind`](crate::ErrorKind) and message if
            /// the call fails.
            #[inline]
            #[track_caller]
            fn $method(self, other: Tensor) -> Tensor {
                match Tensor::$call(&self, &other) {
                    Ok(result) => result,
                    Err(error) => panic!("{:?}: {}", error.kind(), error.message()),
                }
            }
        }

        impl std::ops::$assign<&Tensor> for Tensor {
            #[doc = concat!(
                "Calls [`Tensor::", stringify!($inplace), "`](crate::Tensor::",
                stringify!($inplace), ")."
            )]
            ///
            /// # Panics
            ///
            /// Panics at the caller with the error's [`ErrorKind`](crate::ErrorKind) and message if
            /// the call fails.
            #[inline]
            #[track_caller]
            fn $assign_method(&mut self, other: &Tensor) {
                match Tensor::$inplace(self, other) {
                    Ok(()) => (),
                    Err(error) => panic!("{:?}: {}", error.kind(), error.message()),
                }
            }
        }

        impl std::ops::$assign<Tensor> for Tensor {
            #[doc = concat!(
                "Calls [`Tensor::", stringify!($inplace), "`](crate::Tensor::",
                stringify!($inplace), ")."
            )]
            ///
            /// # Panics
            ///
            /// Panics at the caller with the error's [`ErrorKind`](crate::ErrorKind) and message if
            /// the call fails.
            #[inline]
            #[track_caller]
            fn $assign_method(&mut self, other: Tensor) {
                match Tensor::$inplace(self, &other) {
                    Ok(()) => (),
                    Err(error) => panic!("{:?}: {}", error.kind(), error.message()),
                }
            }
        }
    };
}

pub(crate) use binary_operators;
