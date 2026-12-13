//! Unary operation declarations, inference and derivative wiring.

/// One unary op: infer, key, install, differentiation, `foo`, and `foo_`.
///
/// Every unary body is total on contents: a value outside the mathematical domain is the IEEE
/// result (`log(0)` is `-inf`, `log(-1)` and `sqrt(-1)` are NaN, `1/0` is `inf`), as in PyTorch.
/// `vjp` is `output(Body)`, `input(Body)`, `zeros`, or `negate`. The optional `higher_order: true,`
/// before `vjp` adds the higher-order VJP `cotangent * output` (conjugated for complex), which is `exp`'s
/// derivative, and is accepted only with `vjp: output(..)`.
///
/// `promote_integers` declares a Bool or integer input of a floating-point function.
/// `[in_load int]` converts in the load: the operation's
/// `int` module declares the integer kernels over [`PromotedBody`](super::promoted) and the
/// result is F32 with no cast pass and no temporary.
/// `[in_load_real int]` does the same while refusing complex inputs.
/// `[complex_forward]` admits complex inputs only for calls that do not record gradients.
macro_rules! unary_math {
    (
        op: $op:ident,
        install: $install:ident,
        identity: $identity:ident,
        name: $name:literal,
        kernel_version: $version:literal,
        forward: $forward:ident,
        inplace: $inplace:ident,
        kernels: [$scalar:ident, $sse:ident, $avx2:ident, $avx512:ident $(,)?],
        $(f64_kernels: [$f64_scalar:ident, $f64_sse:ident, $f64_avx2:ident, $f64_avx512:ident $(,)?],)?
        $(integers: [$int:ident, $int_dtypes:path $(,)?],)?
        $(promote_integers: [$promote:ident $($convert:ident)? $(,)?],)?
        body: $body:path,
        $(higher_order: $higher:ident,)?
        vjp: $($vjp:tt)+
    ) => {
        $crate::unary_math!(
            @emit
            $op, $install, $identity, $name, $version,
            $forward, $inplace, $scalar, $sse, $avx2, $avx512, $body,
            [$($f64_scalar, $f64_sse, $f64_avx2, $f64_avx512)?],
            [$($int, $int_dtypes)? $($promote $($convert)?)?],
            [$($higher)?],
            $($vjp)+
        );
    };
    (
        @emit
        $op:ident, $install:ident, $identity:ident, $name:literal, $version:literal,
        $forward:ident, $inplace:ident,
        $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident,
        $body:path,
        $floats:tt,
        $ints:tt,
        $higher:tt,
        $($vjp:tt)+
    ) => {
        $crate::unary_math!(
            @shell $op, $install, $identity, $name, $version,
            $forward, $inplace, $scalar, $sse, $avx2, $avx512, $body, $floats, $ints
        );
        $crate::unary_math!(@vjp $floats, $higher, $op, $name, $($vjp)+);
    };
    (
        @shell
        $op:ident, $install:ident, $identity:ident, $name:literal, $version:literal,
        $forward:ident, $inplace:ident,
        $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident,
        $body:path,
        $floats:tt,
        $ints:tt
    ) => {
        #[doc = concat!("The `", $name, "` unary elementwise operation (`torch.", $name, "`).")]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $op;

        pub(super) const $identity: $crate::operation::OperationIdentity =
            $crate::operation::OperationIdentity {
                name: $name,
                version: "1.0.0",
            };

        $crate::unary_math!(
            @kernels $floats, $ints, $body, $identity, $name, $version,
            $scalar, $sse, $avx2, $avx512
        );

        impl $crate::operation::Operation for $op {
            const FAILURE: $crate::operation::FailureBehavior =
                $crate::operation::FailureBehavior::ContentTotal;
            type Attributes = ();
            type Output = $crate::tensor::Tensor;

            #[inline]
            fn attributes(&self) -> &Self::Attributes {
                static UNIT: () = ();
                &UNIT
            }

            $crate::unary_math!(@discover $ints);

            fn infer(
                _attributes: &Self::Attributes,
                inputs: &[$crate::operation::TensorSpec<&$crate::layout::Layout>],
            ) -> Result<$crate::operation::InferredOutputs, $crate::error::TensorError> {
                $crate::unary_math!(
                    @infer $floats, $ints, $name, inputs, $body
                )
            }

            fn key(
                _attributes: &Self::Attributes,
            ) -> Option<$crate::operation::OperationKey> {
                Some($crate::operation::OperationKey::new([]))
            }
        }

        pub(crate) fn $install(
            builder: &mut $crate::runtime::RuntimeBuilder,
        ) -> Result<(), $crate::error::TensorError> {
            $crate::unary_math!(@register $floats, $ints, $op, builder, $identity)
        }

        impl $crate::tensor::Tensor {
            #[doc = concat!("Out-of-place elementwise `", $name, "` (`torch.", $name, "`).")]
            ///
            /// # Errors
            ///
            /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) for a dtype the operation does not
            /// support. [`ErrorKind::Device`](crate::ErrorKind::Device) for a non-CPU tensor.
            pub fn $forward(&self) -> Result<Self, $crate::error::TensorError> {
                self.apply($op)
            }

            #[doc = concat!(
                "In-place [`Tensor::", stringify!($forward), "`](crate::Tensor::",
                stringify!($forward), "): writes the result into `self`."
            )]
            ///
            /// # Errors
            ///
            #[doc = concat!(
                "As [`Tensor::", stringify!($forward), "`](crate::Tensor::",
                stringify!($forward), "), plus"
            )]
            /// [`ErrorKind::Dtype`](crate::ErrorKind::Dtype) if the result does not have `self`'s
            /// dtype (an integer input with an F32 result, for example) and
            /// [`ErrorKind::Gradient`](crate::ErrorKind::Gradient) if `self` is a requires-grad
            /// leaf while gradient recording is on. A failed call leaves `self` unchanged.
            pub fn $inplace(&mut self) -> Result<(), $crate::error::TensorError> {
                $crate::gradtrack::pilot(self)?;
                let result = self.$forward()?;
                self.commit_snapshot(concat!($name, "_"), result)
            }
        }
    };
    (@kernels [], [], $body:path, $identity:ident, $name:literal, $version:literal,
        $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident
    ) => {
        $crate::elementwise_kernels!(
            unary, $body, $identity, $name, $scalar, $sse, $avx2, $avx512, $version
        );
        use install_kernels as install_op_kernels;
    };
    (@kernels [$($f64_names:ident),+], $ints:tt, $body:path, $identity:ident, $name:literal, $version:literal,
        $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident
    ) => {
        $crate::elementwise_kernels!(
            unary_half, $body, $identity, $name, $scalar, $sse, $avx2, $avx512, $version
        );
        $crate::unary_math!(
            @f64_kernels [$($f64_names),+], $body, $identity, $name, $version
        );
        fn install_op_kernels(
            builder: &mut $crate::runtime::RuntimeBuilder,
        ) -> Result<(), $crate::error::TensorError> {
            install_kernels(builder)?;
            f64_kernels::install_kernels(builder)?;
            $crate::ops::shared::unary::owner::install_complex(
                builder,
                $identity,
                <$body as $crate::ops::shared::bodies::UnaryBody>::COMPLEX,
            )?;
            $crate::unary_math!(@install_integers $ints, builder)
        }
    };
    (@f64_kernels [$scalar:ident, $sse:ident, $avx2:ident, $avx512:ident],
        $body:path, $identity:ident, $name:literal, $version:literal
    ) => {
        mod f64_kernels {
            use super::*;

            $crate::elementwise_kernels!(
                unary_f64,
                $body,
                $identity,
                concat!($name, "_f64"),
                $scalar,
                $sse,
                $avx2,
                $avx512,
                $version
            );
        }

        pub use f64_kernels::{$scalar, $sse, $avx2, $avx512};
    };
    (@install_integers [], $builder:ident) => {
        Ok(())
    };
    (@install_integers [in_load $convert:ident], $builder:ident) => {
        kernels::$convert::install_int_kernels($builder)
    };
    (@install_integers [in_load_real $convert:ident], $builder:ident) => {
        kernels::$convert::install_int_kernels($builder)
    };
    (@install_integers [complex_forward], $builder:ident) => {
        Ok(())
    };
    (@install_integers [$int:ident, $int_dtypes:path], $builder:ident) => {
        kernels::$int::install_int_kernels($builder)
    };
    (@infer [], [], $name:literal, $inputs:ident, $body:path) => {
        $crate::ops::shared::unary::owner::infer_unary_float_integer(
            $crate::unary_math!(@messages $name, "f32"),
            ($crate::ops::shared::predicate::F32_DTYPES, 0),
            $inputs,
        )
    };
    (@infer [$($f64_names:ident),+], [$int:ident, $int_dtypes:path], $name:literal, $inputs:ident, $body:path) => {
        $crate::ops::shared::unary::owner::infer_unary_float_integer(
            $crate::unary_math!(@messages $name, "a real floating, complex or supported integer dtype"),
            (
                $int_dtypes,
                <$body as $crate::ops::shared::bodies::UnaryBody>::COMPLEX,
            ),
            $inputs,
        )
    };
    (@infer [$($f64_names:ident),+], [in_load $convert:ident], $name:literal, $inputs:ident, $body:path) => {
        $crate::ops::shared::unary::owner::infer_unary_integer_to_f32(
            $crate::unary_math!(@messages $name, "a real floating or complex dtype"),
            (
                $crate::ops::shared::predicate::ARITHMETIC_BOOL_INT_DTYPES,
                <$body as $crate::ops::shared::bodies::UnaryBody>::COMPLEX,
            ),
            $inputs,
        )
    };
    (@infer [$($f64_names:ident),+], [in_load_real $convert:ident], $name:literal, $inputs:ident, $body:path) => {
        $crate::ops::shared::unary::owner::infer_unary_integer_to_f32(
            $crate::unary_math!(@messages $name, "a real floating dtype"),
            (
                $crate::ops::shared::predicate::REAL_FLOAT_ALL_INT_DTYPES,
                <$body as $crate::ops::shared::bodies::UnaryBody>::COMPLEX,
            ),
            $inputs,
        )
    };
    (@infer [$($f64_names:ident),+], [complex_forward], $name:literal, $inputs:ident, $body:path) => {
        $crate::ops::shared::unary::owner::infer_unary_float_integer(
            $crate::unary_math!(@messages $name, "a real floating or complex dtype"),
            (
                $crate::ops::shared::predicate::REAL_FLOAT_COMPLEX_DTYPES,
                <$body as $crate::ops::shared::bodies::UnaryBody>::COMPLEX,
            ),
            $inputs,
        )
    };
    (@infer [$($f64_names:ident),+], [], $name:literal, $inputs:ident, $body:path) => {
        $crate::ops::shared::unary::owner::infer_unary_float_integer(
            $crate::unary_math!(@messages $name, "a real floating dtype"),
            (
                $crate::ops::shared::predicate::REAL_FLOAT_DTYPES,
                <$body as $crate::ops::shared::bodies::UnaryBody>::COMPLEX,
            ),
            $inputs,
        )
    };
    (@messages $name:literal, $dtypes:literal) => {
        $crate::ops::shared::unary::owner::UnaryMessages {
            shape: concat!($name, " requires one input"),
            dtype: concat!($name, " requires ", $dtypes),
            device: concat!($name, " requires cpu"),
        }
    };
    (@saved_input [$($f64_names:ident),+], $vjp:path, $sides:expr) => {
        $crate::ops::shared::unary::owner::vjp_saved_input_dtyped($vjp, $sides)
    };
    (@register [], [], $op:ident, $builder:ident, $identity:ident) => {
        $crate::ops::shared::unary::owner::install_registered_over::<$op>(
            $builder,
            ($identity, $crate::ops::shared::predicate::F32_DTYPES),
            install_op_kernels,
        )
    };
    (@register [$($f64_names:ident),+], [$int:ident, $int_dtypes:path], $op:ident, $builder:ident, $identity:ident) => {
        $crate::ops::shared::unary::owner::install_registered_over::<$op>(
            $builder,
            ($identity, $int_dtypes),
            install_op_kernels,
        )
    };
    (@discover [complex_forward]) => {
        #[inline]
        fn discover(
            self,
            inputs: &[&$crate::tensor::Tensor],
        ) -> Result<Self, $crate::error::TensorError> {
            if let [tensor] = inputs
                && tensor.dtype().caps().complex
                && tensor.track().is_some()
                && $crate::gradtrack::is_highball()
            {
                return Err($crate::error::TensorError::new(
                    $crate::error::ErrorKind::Gradient,
                    "automatic differentiation is not supported for this complex operation",
                ));
            }

            Ok(self)
        }
    };
    (@discover $ints:tt) => {};
    (@register [$($f64_names:ident),+], [in_load $convert:ident], $op:ident, $builder:ident, $identity:ident) => {
        $crate::ops::shared::unary::owner::install_registered_over::<$op>(
            $builder,
            ($identity, $crate::ops::shared::predicate::ARITHMETIC_BOOL_INT_DTYPES),
            install_op_kernels,
        )
    };
    (@register [$($f64_names:ident),+], [in_load_real $convert:ident], $op:ident, $builder:ident, $identity:ident) => {
        $crate::ops::shared::unary::owner::install_registered_over::<$op>(
            $builder,
            ($identity, $crate::ops::shared::predicate::REAL_FLOAT_ALL_INT_DTYPES),
            install_op_kernels,
        )
    };
    (@register [$($f64_names:ident),+], [complex_forward], $op:ident, $builder:ident, $identity:ident) => {
        $crate::ops::shared::unary::owner::install_registered_over::<$op>(
            $builder,
            ($identity, $crate::ops::shared::predicate::REAL_FLOAT_COMPLEX_DTYPES),
            install_op_kernels,
        )
    };
    (@register [$($f64_names:ident),+], [], $op:ident, $builder:ident, $identity:ident) => {
        $crate::ops::shared::unary::owner::install_registered_over::<$op>(
            $builder,
            ($identity, $crate::ops::shared::predicate::REAL_FLOAT_DTYPES),
            install_op_kernels,
        )
    };
    (@saved_output [$($f64_names:ident),+], $vjp:path, $sides:expr) => {
        $crate::ops::shared::unary::owner::vjp_saved_output_dtyped($vjp, $sides)
    };
    (@higher [true]) => {
        const HIGHER_ORDER: bool = true;
        fn vjp_graph(_: &Self::Attributes, request: $crate::gradtrack::HigherOrderVjp<'_>) -> Result<Vec<$crate::gradtrack::InputGradient>, $crate::TensorError> {
            request.map(|_| {
                let output = request.tensor($crate::gradtrack::SavedOrigin::output(0))?;
                if output.dtype().caps().complex {
                    return request.cotangents()[0].mul(&$crate::gradtrack::higher::conjugate(&output)?);
                }
                request.cotangents()[0].mul(&output)
            })
        }
    };
    (@higher []) => {};
    (@vjp $floats:tt, $higher:tt, $op:ident, $name:literal, output($vjp:path) $(,)?) => {
        impl $crate::gradtrack::Differentiation for $op {
            const SAVE: $crate::gradtrack::SaveRequirements =
                $crate::gradtrack::SaveRequirements::new(
                    $crate::gradtrack::SaveSet::none(1),
                    $crate::gradtrack::SaveSet::all(1),
                );
            const EDGES: $crate::gradtrack::SaveSet = $crate::gradtrack::SaveSet::all(1);

            $crate::unary_math!(@higher $higher);
            fn vjp(
                _attributes: &Self::Attributes,
                saved: &[$crate::gradtrack::SavedValue],
                cotangents: &[$crate::tensor::Tensor],
            ) -> Result<Vec<$crate::tensor::Tensor>, $crate::error::TensorError> {
                $crate::unary_math!(
                    @saved_output $floats,
                    $vjp,
                    $crate::ops::shared::unary::owner::vjp_sides(
                        concat!($name, " cotangent is missing"),
                        saved,
                        cotangents,
                    )
                )
            }
        }
    };
    (@vjp $floats:tt, [], $op:ident, $name:literal, input($vjp:path) $(,)?) => {
        impl $crate::gradtrack::Differentiation for $op {
            const SAVE: $crate::gradtrack::SaveRequirements =
                $crate::gradtrack::SaveRequirements::new(
                    $crate::gradtrack::SaveSet::all(1),
                    $crate::gradtrack::SaveSet::none(1),
                );
            const EDGES: $crate::gradtrack::SaveSet = $crate::gradtrack::SaveSet::all(1);

            fn vjp(
                _attributes: &Self::Attributes,
                saved: &[$crate::gradtrack::SavedValue],
                cotangents: &[$crate::tensor::Tensor],
            ) -> Result<Vec<$crate::tensor::Tensor>, $crate::error::TensorError> {
                $crate::unary_math!(
                    @saved_input $floats,
                    $vjp,
                    $crate::ops::shared::unary::owner::vjp_sides(
                        concat!($name, " cotangent is missing"),
                        saved,
                        cotangents,
                    )
                )
            }
        }
    };
    (@vjp $floats:tt, [], $op:ident, $name:literal, zeros $(,)?) => {
        impl $crate::gradtrack::Differentiation for $op {
            const SAVE: $crate::gradtrack::SaveRequirements =
                $crate::gradtrack::SaveRequirements::new(
                    $crate::gradtrack::SaveSet::none(1),
                    $crate::gradtrack::SaveSet::none(1),
                );
            const EDGES: $crate::gradtrack::SaveSet = $crate::gradtrack::SaveSet::all(1);

            /// `zeros_like(grad)` (`derivatives.yaml`).
            fn vjp(
                _attributes: &Self::Attributes,
                _saved: &[$crate::gradtrack::SavedValue],
                cotangents: &[$crate::tensor::Tensor],
            ) -> Result<Vec<$crate::tensor::Tensor>, $crate::error::TensorError> {
                $crate::ops::shared::unary::owner::vjp_zeros(
                    concat!($name, " cotangent is missing"),
                    cotangents,
                )
            }
        }
    };
    (@vjp $floats:tt, [], $op:ident, $name:literal, negate $(,)?) => {
        impl $crate::gradtrack::Differentiation for $op {
            const SAVE: $crate::gradtrack::SaveRequirements =
                $crate::gradtrack::SaveRequirements::new(
                    $crate::gradtrack::SaveSet::none(1),
                    $crate::gradtrack::SaveSet::none(1),
                );
            const EDGES: $crate::gradtrack::SaveSet = $crate::gradtrack::SaveSet::all(1);

            const HIGHER_ORDER: bool = true;
            fn vjp_graph(_: &Self::Attributes, request: $crate::gradtrack::HigherOrderVjp<'_>) -> Result<Vec<$crate::gradtrack::InputGradient>, $crate::TensorError> {
                request.map(|_| $crate::gradtrack::higher::negate(&request.cotangents()[0]))
            }

            fn vjp(
                _attributes: &Self::Attributes,
                _saved: &[$crate::gradtrack::SavedValue],
                cotangents: &[$crate::tensor::Tensor],
            ) -> Result<Vec<$crate::tensor::Tensor>, $crate::error::TensorError> {
                $crate::ops::shared::unary::owner::vjp_negate(
                    concat!($name, " cotangent is missing"),
                    cotangents,
                )
            }
        }
    };
}

pub(crate) use unary_math;
