//! Registration of the four ISA kernels of an elementwise operation.

#![allow(clippy::too_many_arguments)]

use crate::error::TensorError;
use crate::kernel::{IsaLane, Kernel, KernelIdentity, KernelSpec};
use crate::operation::OperationIdentity;
use crate::ops::shared::simd::{Isa, SpecialistReg, binary_isa_tiers, register_specialist};
use crate::runtime::{BuiltinCpuProvider, ProviderIdentity, RuntimeBuilder};

pub(crate) struct ElementwiseNames {
    pub scalar: &'static str,
    pub sse: &'static str,
    pub avx2: &'static str,
    pub avx512: &'static str,
    pub version: &'static str,
    /// Priority band of the kernels. The catalog allows one kernel per priority and one
    /// default per operation, so kernels of different element kinds of one operation rank in
    /// different bands; their `supports` never admits another band's dtype, so they never
    /// compete.
    pub slot: PrioritySlot,
}

/// Priority band of an operation's kernels by the element kinds they serve.
///
/// Within an ISA the bands are one step apart (`F32` at the ISA priority, `F64` one above,
/// `Integral` two above), and the portable lane ranks below the default priority by the same
/// steps, so no two bands of one operation share a priority.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum PrioritySlot {
    /// The 4-byte floating kernels: the ISA priority itself.
    F32,
    /// The 8-byte floating kernels.
    F64,
    /// The integer-family kernels; registered by the integer install.
    Integral,
}

impl PrioritySlot {
    /// Steps above the F32 band.
    #[inline]
    const fn offset(self) -> i32 {
        match self {
            Self::F32 => 0,
            Self::F64 => 1,
            Self::Integral => 2,
        }
    }

    /// Priority of the lane `isa`; `None` is the portable lane.
    #[inline]
    pub(crate) const fn priority(self, isa: Option<Isa>) -> i32 {
        match isa {
            Some(isa) => isa.priority() + self.offset(),
            None => crate::kernel::DEFAULT_KERNEL_PRIORITY - self.offset(),
        }
    }
}

/// Registers `kernel` of `operation` on the CPU provider: the portable lane when `isa` is `None`,
/// otherwise the specialist lane gated on that ISA's feature. The priority is the lane's priority
/// in the band `slot`; `identity` is the kernel's `(name, version)`.
pub(crate) fn register_cpu_kernel<K: Kernel>(
    builder: &mut RuntimeBuilder,
    operation: OperationIdentity,
    (name, version): (&'static str, &'static str),
    (isa, slot): (Option<Isa>, PrioritySlot),
    kernel: K,
) -> Result<(), TensorError> {
    let spec = KernelSpec {
        operation,
        identity: KernelIdentity { name, version },
        priority: slot.priority(isa),
        provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
    };

    match isa {
        None => builder.register_kernel(spec, kernel),
        Some(isa) => register_specialist(
            builder,
            SpecialistReg {
                spec,
                kernel,
                feature: isa.feature(),
            },
        ),
    }
}

/// Register scalar + ISA drivers.
pub(crate) fn register_elementwise<Ks, Ksse, Kavx2, Kavx512>(
    builder: &mut RuntimeBuilder,
    operation: OperationIdentity,
    names: ElementwiseNames,
    kernels: (Ks, Ksse, Kavx2, Kavx512),
) -> Result<(), TensorError>
where
    Ks: Kernel<Attributes = ()>,
    Ksse: Kernel<Attributes = ()>,
    Kavx2: Kernel<Attributes = ()>,
    Kavx512: Kernel<Attributes = ()>,
{
    let (scalar, sse, avx2, avx512) = kernels;
    let slot = names.slot;

    register_cpu_kernel(
        builder,
        operation,
        (names.scalar, names.version),
        (None, slot),
        scalar,
    )?;

    macro_rules! specialists {
        (($kernels:tt) $(
            $isa:ident, $_feature:literal, $_label:literal, $registration:ident, $_tail:tt
            => $_drivers:tt;
        )+) => {
            {
                let ($($registration,)+) = $kernels;
                $(register_cpu_kernel(
                    builder,
                    operation,
                    (names.$registration, names.version),
                    (Some(Isa::$isa), slot),
                    $registration,
                )?;)+
                Ok(())
            }
        };
    }

    binary_isa_tiers!(specialists, (avx512, avx2, sse))
}

pub(crate) fn isa_lane(isa: Option<Isa>) -> IsaLane {
    match isa {
        Some(Isa::Sse) => IsaLane::Sse,
        Some(Isa::Avx2) => IsaLane::Avx2,
        Some(Isa::Avx512) => IsaLane::Avx512,
        None => IsaLane::Scalar,
    }
}

#[cfg(test)]
mod tests;
