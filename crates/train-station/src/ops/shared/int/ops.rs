//! Declaration of the integer kernels of an operation: a portable kernel and an AVX2 kernel
//! over one body, and their registration in the integral priority band.

/// A comparison body: `$operator` on the elements, one Bool byte out.
macro_rules! integer_compare_body {
    ($name:ident, $op:ident, $operator:tt) => {
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub(super) struct $name;

        impl $crate::ops::shared::int::engine::IntBody for $name {
            const OP: $crate::ops::shared::int::engine::IntOp =
                $crate::ops::shared::int::engine::IntOp::$op;
            const OUTPUT: $crate::ops::shared::int::engine::OutputKind =
                $crate::ops::shared::int::engine::OutputKind::Bool;
            type Output<T: $crate::ops::shared::int::engine::IntElement> = u8;

            #[inline(always)]
            fn apply<T: $crate::ops::shared::int::engine::IntElement>(
                self,
                left: T,
                right: T,
            ) -> u8 {
                u8::from(left $operator right)
            }
        }
    };
}

/// The portable ZST kernel over `$body`.
macro_rules! integer_portable_kernel {
    ($body:ty, $portable:ident) => {
        /// The portable integer kernel: plain Rust at the crate's baseline target.
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $portable;

        // SAFETY: `supports` admits the dtype, layouts and packed fresh output; a total body
        // writes every slot, a fallible one reports the lowest rejected position and the call
        // then publishes nothing; every worker writes a disjoint range.
        unsafe impl $crate::kernel::Kernel for $portable {
            type Attributes = ();
            const DOMAIN: $crate::kernel::KernelDomain = $crate::kernel::KernelDomain::Integral;

            fn supports(
                &self,
                _attributes: &(),
                signature: $crate::kernel::KernelSignature<'_>,
            ) -> bool {
                $crate::ops::shared::int::dispatch::admitted_lane::<$body>(signature).is_some()
            }

            fn configurations(
                &self,
                _attributes: &(),
                query: $crate::kernel::ConfigurationQuery<'_>,
            ) -> $crate::kernel::ConfigurationSet {
                $crate::ops::shared::int::dispatch::configurations::<$body>(
                    query,
                    $crate::kernel::IsaLane::Scalar,
                )
            }

            fn run(
                &self,
                _attributes: &(),
                mut call: $crate::kernel::KernelCall<'_>,
            ) -> Result<$crate::kernel::KernelOutcome, $crate::error::TensorError> {
                $crate::ops::shared::int::dispatch::run_call::<$body>(false, &mut call)
            }
        }
    };
}

/// The AVX2 ZST kernel over `$body`, for the widths its lane table lists.
macro_rules! integer_avx2_kernel {
    ($body:ty, $avx2:ident) => {
        /// The integer kernel compiled with AVX2 for the widths its lane table lists.
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $avx2;

        // SAFETY: as for the portable kernel; the host reports AVX2 before `supports` admits.
        unsafe impl $crate::kernel::Kernel for $avx2 {
            type Attributes = ();
            const DOMAIN: $crate::kernel::KernelDomain = $crate::kernel::KernelDomain::Integral;

            fn supports(
                &self,
                _attributes: &(),
                signature: $crate::kernel::KernelSignature<'_>,
            ) -> bool {
                $crate::ops::shared::simd::Isa::Avx2.host_available()
                    && $crate::ops::shared::int::dispatch::admitted_vector_lane::<$body>(signature)
            }

            fn configurations(
                &self,
                _attributes: &(),
                query: $crate::kernel::ConfigurationQuery<'_>,
            ) -> $crate::kernel::ConfigurationSet {
                $crate::ops::shared::int::dispatch::configurations::<$body>(
                    query,
                    $crate::kernel::IsaLane::Avx2,
                )
            }

            fn run(
                &self,
                _attributes: &(),
                mut call: $crate::kernel::KernelCall<'_>,
            ) -> Result<$crate::kernel::KernelOutcome, $crate::error::TensorError> {
                $crate::ops::shared::int::dispatch::run_call::<$body>(true, &mut call)
            }
        }
    };
}

/// Two ZST kernels over `$body` and the install function that registers them.
///
/// `$prefix` names the kernels `<prefix>_int_cpu_portable` and `<prefix>_int_cpu_avx2`. The install
/// function is named `install_int_kernels`; the macro fixes that name and callers refer to it.
macro_rules! integer_kernels {
    ($body:ty, $op:expr, $prefix:literal, $portable:ident, $avx2:ident) => {
        $crate::ops::shared::int::ops::integer_portable_kernel!($body, $portable);
        $crate::ops::shared::int::ops::integer_avx2_kernel!($body, $avx2);

        pub(crate) fn install_int_kernels(
            builder: &mut $crate::runtime::RuntimeBuilder,
        ) -> Result<(), $crate::error::TensorError> {
            $crate::ops::shared::int::ops::register_integer_pair(
                builder,
                $op,
                (
                    (concat!($prefix, "_int_cpu_portable"), $portable),
                    (concat!($prefix, "_int_cpu_avx2"), $avx2),
                ),
            )
        }
    };
}

/// The portable kernel alone, for a body whose AVX2 lane would not vectorize (hardware
/// division, which has no packed form, or a per-element variable shift without a packed form
/// at its width): `lane_vectorizes` is false for every width of the body. The install function is
/// named `install_int_kernels`; the macro fixes that name and callers refer to it.
macro_rules! integer_portable_only {
    ($body:ty, $op:expr, $prefix:literal, $portable:ident) => {
        $crate::ops::shared::int::ops::integer_portable_kernel!($body, $portable);

        pub(crate) fn install_int_kernels(
            builder: &mut $crate::runtime::RuntimeBuilder,
        ) -> Result<(), $crate::error::TensorError> {
            $crate::ops::shared::int::ops::register_integer_portable(
                builder,
                $op,
                (concat!($prefix, "_int_cpu_portable"), $portable),
            )
        }
    };
}

pub(crate) use integer_avx2_kernel;
pub(crate) use integer_compare_body;
pub(crate) use integer_kernels;
pub(crate) use integer_portable_kernel;
pub(crate) use integer_portable_only;

use crate::error::TensorError;
use crate::kernel::Kernel;
use crate::operation::OperationIdentity;
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::simd::Isa;
use crate::runtime::RuntimeBuilder;

/// Registers the portable integer kernel of `operation` in the integral band.
pub(crate) fn register_integer_portable<P>(
    builder: &mut RuntimeBuilder,
    operation: OperationIdentity,
    kernel: (&'static str, P),
) -> Result<(), TensorError>
where
    P: Kernel,
{
    register_cpu_kernel(
        builder,
        operation,
        (kernel.0, "1.0.0"),
        (None, PrioritySlot::Integral),
        kernel.1,
    )
}

/// Registers the portable and AVX2 integer kernels of `operation` in the integral band.
pub(crate) fn register_integer_pair<P, V>(
    builder: &mut RuntimeBuilder,
    operation: OperationIdentity,
    kernels: ((&'static str, P), (&'static str, V)),
) -> Result<(), TensorError>
where
    P: Kernel<Attributes = ()>,
    V: Kernel<Attributes = ()>,
{
    let (portable, vector) = kernels;

    register_cpu_kernel(
        builder,
        operation,
        (portable.0, "1.0.0"),
        (None, PrioritySlot::Integral),
        portable.1,
    )?;
    register_cpu_kernel(
        builder,
        operation,
        (vector.0, "1.0.0"),
        (Some(Isa::Avx2), PrioritySlot::Integral),
        vector.1,
    )
}
