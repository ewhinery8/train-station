//! Shared x86 ISA primitives and target gating. Operation math stays in each op.

use crate::error::TensorError;
use crate::kernel::{
    IsaLane, Kernel, KernelFeature, KernelIdentity, KernelInput, KernelOutput, KernelSpec,
};
use crate::operation::OperationIdentity;
use crate::runtime::{BuiltinCpuProvider, ProviderIdentity, RuntimeBuilder};

/// Core binary tiers, ordered for registration. AVX2 lane math also requires FMA.
macro_rules! binary_isa_tiers {
    ($consumer:ident $(, $context:tt)*) => {
        $consumer! {
            ($($context),*)
            Avx512, "avx512f", "avx512f", avx512, mask => (binary_avx512, live_bin_avx512);
            Avx2, "avx2,fma", "avx2", avx2, mask => (binary_avx2, live_bin_avx2);
            Sse, "sse2", "sse2", sse, false => (binary_sse, live_bin_sse);
        }
    };
}

pub(super) use binary_isa_tiers;

/// Host and requested x86 SIMD capabilities. Requests never exceed detected hardware.
///
/// AVX-512 kernels are disabled in this release: no host or request enables them, and
/// [`avx512f`](Self::avx512f) is always `false`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct CpuFeatures {
    sse2: bool,
    avx2: bool,
    fma: bool,
}

impl CpuFeatures {
    /// No SIMD. Scalar kernels remain eligible.
    pub const NONE: Self = Self {
        sse2: false,
        avx2: false,
        fma: false,
    };

    /// All named bits. [`RuntimeBuilder::cpu_features`](crate::RuntimeBuilder::cpu_features)
    /// intersects this with [`Self::detect`].
    pub const ALL: Self = Self {
        sse2: true,
        avx2: true,
        fma: true,
    };

    #[inline]
    /// Requests scalar kernels only.
    pub const fn none() -> Self {
        Self::NONE
    }

    #[inline]
    /// Requests all named features, subject to the runtime's detected host capabilities.
    pub const fn all() -> Self {
        Self::ALL
    }

    /// Runtime `std::is_x86_feature_detected!` for `sse2` / `avx2` / `fma`.
    ///
    /// `fma` is FMA3. It is not implied by `avx2` or by the processor model.
    pub fn detect() -> Self {
        detect_host()
    }

    #[inline]
    /// Whether the SSE2 capability bit is set.
    pub const fn sse2(self) -> bool {
        self.sse2
    }

    #[inline]
    /// Whether the AVX2 capability bit is set; FMA is represented separately.
    pub const fn avx2(self) -> bool {
        self.avx2
    }

    #[inline]
    /// Whether AVX-512F kernels are enabled. Always `false`: AVX-512 kernels are disabled in
    /// this release.
    pub const fn avx512f(self) -> bool {
        false
    }

    /// FMA3 (`fma`), independent of AVX2.
    #[inline]
    pub const fn fma(self) -> bool {
        self.fma
    }

    #[inline]
    /// Sets the SSE2 request; runtime installation still intersects host support.
    pub const fn with_sse2(self, enabled: bool) -> Self {
        Self {
            sse2: enabled,
            ..self
        }
    }

    #[inline]
    /// Sets the AVX2 request independently of FMA.
    pub const fn with_avx2(self, enabled: bool) -> Self {
        Self {
            avx2: enabled,
            ..self
        }
    }

    #[inline]
    /// Sets the FMA3 request independently of AVX2.
    pub const fn with_fma(self, enabled: bool) -> Self {
        Self {
            fma: enabled,
            ..self
        }
    }

    /// Intersection. Never enables a bit missing from either operand.
    #[inline]
    pub const fn restrict(self, requested: Self) -> Self {
        Self {
            sse2: self.sse2 && requested.sse2,
            avx2: self.avx2 && requested.avx2,
            fma: self.fma && requested.fma,
        }
    }

    /// [`Isa::Avx2`] requires FMA3: its lane bodies emit `vfmadd`.
    #[inline]
    pub(crate) const fn contains_isa(self, isa: Isa) -> bool {
        match isa {
            Isa::Sse => self.sse2,
            Isa::Avx2 => self.avx2 && self.fma,
            Isa::Avx512 => self.avx512f(),
        }
    }

    /// The ISA a body outside the registered kernels runs with: AVX2, then AVX-512, then SSE2.
    #[inline]
    pub(crate) fn preferred_isa(self) -> Option<Isa> {
        [Isa::Avx2, Isa::Avx512, Isa::Sse]
            .into_iter()
            .find(|isa| self.contains_isa(*isa))
    }
}

fn detect_host() -> CpuFeatures {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        CpuFeatures {
            sse2: std::is_x86_feature_detected!("sse2"),
            avx2: std::is_x86_feature_detected!("avx2"),
            fma: std::is_x86_feature_detected!("fma"),
        }
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        CpuFeatures::NONE
    }
}

/// Finite specialist schedule. Selection is outside numeric loops.
///
/// The priority tie-break prefers AVX2, then AVX-512, then SSE. AVX-512 kernels are disabled
/// in this release. These priorities are not measured rankings for every CPU or shape.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Isa {
    Sse,
    /// AVX2 with FMA3.
    Avx2,
    Avx512,
}

impl Isa {
    #[inline]
    pub const fn width(self) -> usize {
        match self {
            Self::Sse => 4,
            Self::Avx2 => 8,
            Self::Avx512 => 16,
        }
    }

    #[inline]
    pub const fn priority(self) -> i32 {
        match self {
            Self::Avx2 => 30,
            Self::Avx512 => 20,
            Self::Sse => 10,
        }
    }

    #[inline]
    pub const fn feature(self) -> KernelFeature {
        macro_rules! features {
            (() $(
                $isa:ident, $_feature:literal, $label:literal, $_registration:ident, $_tail:tt
                => $_drivers:tt;
            )+) => {
                match self {
                    $(Self::$isa => KernelFeature::new($label),)+
                }
            };
        }
        binary_isa_tiers!(features)
    }

    #[inline]
    pub fn host_available(self) -> bool {
        CpuFeatures::detect().contains_isa(self)
    }

    /// Whether the kernel path named by `isa` can run on this host: `None` is the scalar path,
    /// which is always available.
    #[inline]
    pub fn optional_available(isa: Option<Self>) -> bool {
        isa.is_none_or(Self::host_available)
    }

    #[inline]
    pub const fn lane(self) -> IsaLane {
        match self {
            Self::Sse => IsaLane::Sse,
            Self::Avx2 => IsaLane::Avx2,
            Self::Avx512 => IsaLane::Avx512,
        }
    }

    /// Configuration lane of the packed contraction kernels. SSE is a scalar arithmetic tier
    /// (no real SSE body), so it plans as [`IsaLane::Scalar`].
    #[inline]
    pub const fn contraction_lane(self) -> IsaLane {
        match self {
            Self::Sse => IsaLane::Scalar,
            other => other.lane(),
        }
    }
}

pub(crate) struct SpecialistReg<K> {
    pub spec: KernelSpec,
    pub kernel: K,
    pub feature: KernelFeature,
}

pub(crate) fn register_specialist<K: Kernel>(
    builder: &mut RuntimeBuilder,
    body: SpecialistReg<K>,
) -> Result<(), TensorError> {
    builder.register_kernel_with_features(body.spec, body.kernel, &[body.feature])
}

/// What the three ISA specialists of one operation share.
pub(crate) struct IsaFamily {
    pub operation: OperationIdentity,
    pub version: &'static str,
    /// Feature label of the AVX2 specialist; the other two use [`Isa::feature`].
    pub avx2_feature: KernelFeature,
}

/// One specialist kernel and its registered name.
pub(crate) struct IsaKernel<K> {
    pub name: &'static str,
    pub kernel: K,
}

/// The three specialists of one operation.
pub(crate) struct IsaKernels<Wide, Mid, Narrow> {
    pub family: IsaFamily,
    pub avx512: IsaKernel<Wide>,
    pub avx2: IsaKernel<Mid>,
    pub sse: IsaKernel<Narrow>,
}

impl IsaFamily {
    fn registration<K>(&self, isa: Isa, specialist: IsaKernel<K>) -> SpecialistReg<K> {
        let feature = match isa {
            Isa::Avx2 => self.avx2_feature,
            other => other.feature(),
        };

        SpecialistReg {
            spec: KernelSpec {
                operation: self.operation,
                identity: KernelIdentity {
                    name: specialist.name,
                    version: self.version,
                },
                priority: isa.priority(),
                provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
            },
            kernel: specialist.kernel,
            feature,
        }
    }
}

/// Register the AVX-512, AVX2 and SSE specialists of one operation, in that order.
pub(crate) fn register_isa_specialists<Wide: Kernel, Mid: Kernel, Narrow: Kernel>(
    builder: &mut RuntimeBuilder,
    kernels: IsaKernels<Wide, Mid, Narrow>,
) -> Result<(), TensorError> {
    let IsaKernels {
        family,
        avx512,
        avx2,
        sse,
    } = kernels;

    register_specialist(builder, family.registration(Isa::Avx512, avx512))?;
    register_specialist(builder, family.registration(Isa::Avx2, avx2))?;
    register_specialist(builder, family.registration(Isa::Sse, sse))
}

/// Implement [`Kernel`] for the per-ISA specialist structs of one
/// operation. `supports` is the host ISA check plus the scalar kernel's `supports`;
/// `configurations` is `$configurations(query, $lane(isa))`; `run` is `$run(isa, &mut call)`.
macro_rules! impl_isa_kernels {
    (
        attributes: $attributes:ty,
        scalar: $scalar:expr,
        lane: $lane:path,
        configurations: $configurations:path,
        run: $run:path,
        kernels: [$($kernel:ident => $isa:expr),+ $(,)?]
    ) => {
        $(
            // SAFETY: same layout and alias contract as the scalar kernel; `supports` gates the
            // specialist on the ISA it was compiled for being available on the host.
            unsafe impl $crate::kernel::Kernel for $kernel {
                type Attributes = $attributes;

                fn supports(
                    &self,
                    attributes: &$attributes,
                    signature: $crate::kernel::KernelSignature<'_>,
                ) -> bool {
                    $isa.host_available()
                        && $crate::kernel::Kernel::supports(&$scalar, attributes, signature)
                }

                fn configurations(
                    &self,
                    _attributes: &$attributes,
                    query: $crate::kernel::ConfigurationQuery<'_>,
                ) -> $crate::kernel::ConfigurationSet {
                    $configurations(query, $lane($isa))
                }

                fn run(
                    &self,
                    _attributes: &$attributes,
                    mut call: $crate::kernel::KernelCall<'_>,
                ) -> Result<$crate::kernel::KernelOutcome, $crate::error::TensorError> {
                    $run($isa, &mut call)?;
                    Ok($crate::kernel::KernelOutcome::Ready)
                }
            }
        )+
    };
}

pub(crate) use impl_isa_kernels;

pub(crate) fn disable_absent_isa(disabled: &mut Vec<KernelFeature>, enabled: CpuFeatures) {
    for isa in [Isa::Sse, Isa::Avx2, Isa::Avx512] {
        let feature = isa.feature();
        if !enabled.contains_isa(isa) && !disabled.contains(&feature) {
            disabled.push(feature);
        }
    }

    // Matmul's AVX2 kernel is labeled `fma`; FMA3 is a separate bit from AVX2.
    let fma = KernelFeature::new("fma");
    if (!enabled.fma() || !enabled.avx2()) && !disabled.contains(&fma) {
        disabled.push(fma);
    }
}

/// Packed pointer range of element type `E` for one worker partition. `Send` so ranked bodies
/// can close over it.
pub(crate) struct PackedRange<E> {
    pub left: *const E,
    pub right: *const E,
    pub out: *mut E,
    pub start: usize,
    pub end: usize,
}

impl<E> Clone for PackedRange<E> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<E> Copy for PackedRange<E> {}

/// F32 form of [`PackedRange`].
pub(crate) type PackedF32Range = PackedRange<f32>;

// SAFETY: partitions are disjoint exclusive writes over initialized inputs.
unsafe impl<E> Send for PackedRange<E> {}
// SAFETY: partitions are disjoint exclusive writes over initialized inputs.
unsafe impl<E> Sync for PackedRange<E> {}

impl<E> PackedRange<E> {
    pub fn from_inputs(
        inputs: [KernelInput<'_>; 2],
        output: &mut KernelOutput<'_>,
        span: (usize, usize),
    ) -> Self {
        let (start, end) = span;
        Self {
            left: inputs[0]
                .as_ptr()
                .wrapping_add(inputs[0].spec().layout.byte_offset())
                .cast(),
            right: inputs[1]
                .as_ptr()
                .wrapping_add(inputs[1].spec().layout.byte_offset())
                .cast(),
            out: output
                .as_mut_ptr()
                .wrapping_add(output.spec().layout.byte_offset())
                .cast(),
            start,
            end,
        }
    }
}

/// Packed unary input/output bases of element type `E`; ranks partition the index range.
pub(crate) struct PackedUnary<E> {
    pub input: *const E,
    pub out: *mut E,
}

impl<E> Clone for PackedUnary<E> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<E> Copy for PackedUnary<E> {}

/// F32 form of [`PackedUnary`].
pub(crate) type PackedF32Unary = PackedUnary<f32>;

// SAFETY: partitions are disjoint exclusive writes over initialized inputs.
unsafe impl<E> Send for PackedUnary<E> {}
// SAFETY: partitions are disjoint exclusive writes over initialized inputs.
unsafe impl<E> Sync for PackedUnary<E> {}

impl<E> PackedUnary<E> {
    pub fn from_input(input: KernelInput<'_>, output: &mut KernelOutput<'_>) -> Self {
        Self {
            input: input
                .as_ptr()
                .wrapping_add(input.spec().layout.byte_offset())
                .cast(),
            out: output
                .as_mut_ptr()
                .wrapping_add(output.spec().layout.byte_offset())
                .cast(),
        }
    }
}
