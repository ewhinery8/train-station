//! Distinct PyTorch overloads have distinct catalog and differentiation identities.

use crate::dtype::I64_DTYPE;
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    Differentiation, RequestedDifferentiation, SaveRequirements, SaveSet, SavedValue,
};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, IsaLane, Kernel, KernelCall, KernelOutcome,
    KernelSignature,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::min::backward::overload_gradient;
use crate::ops::min::output::OutputMode;
use crate::ops::min::real::{execute_ordered, infer_real_extreme, matches_real_output};
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::predicate::{CPU_DEVICES, REAL_FLOAT_ALL_INT_DTYPES};
use crate::ops::shared::reduction::{ReduceOptions, reduction_extent_configurations};
use crate::ops::shared::simd::Isa;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

#[derive(Clone, Debug, Eq, PartialEq)]
struct DimExtreme<const MINIMUM: bool> {
    options: ReduceOptions,
}

impl<const MINIMUM: bool> Operation for DimExtreme<MINIMUM> {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = ReduceOptions;
    type Output = (Tensor, Tensor);

    #[inline]
    fn attributes(&self) -> &ReduceOptions {
        &self.options
    }

    fn infer(
        options: &ReduceOptions,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        if options.dims().len() != 1 {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "min/max.dim requires one dimension",
            ));
        }

        let InferredOutputs::One(values) = infer_real_extreme("min/max.dim", options, inputs)?
        else {
            unreachable!("a value reduction infers one output")
        };

        let indices = TensorSpec::new(
            I64_DTYPE.identity(),
            Layout::from_shape(values.shape(), I64_DTYPE.element_stride())?,
            CPU_DEVICE,
        );

        Ok(InferredOutputs::two(values, indices))
    }

    fn key(options: &ReduceOptions) -> Option<OperationKey> {
        Some(OperationKey::new(options.encode()))
    }
}

impl<const MINIMUM: bool> Differentiation for DimExtreme<MINIMUM> {
    // Legacy fallback saves the source; requested differentiation retains only its layout.
    const SAVE: SaveRequirements =
        SaveRequirements::new(SaveSet::all(1), SaveSet::from_bits(2, 0b10));
    const EDGES: SaveSet = SaveSet::all(1);
    const REQUESTED: Option<RequestedDifferentiation<ReduceOptions>> =
        Some(RequestedDifferentiation {
            save: overload_gradient::dim_save,
            vjp: overload_gradient::dim_requested,
        });

    fn vjp(
        options: &ReduceOptions,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        overload_gradient::dim_gradient(options, saved, cotangents).map(|gradient| vec![gradient])
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct FullExtreme<const MINIMUM: bool> {
    options: ReduceOptions,
}

impl<const MINIMUM: bool> Operation for FullExtreme<MINIMUM> {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = ReduceOptions;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &ReduceOptions {
        &self.options
    }

    fn infer(
        options: &ReduceOptions,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        infer_real_extreme("min/max", options, inputs)
    }

    fn key(options: &ReduceOptions) -> Option<OperationKey> {
        Some(OperationKey::new(options.encode()))
    }
}

impl<const MINIMUM: bool> Differentiation for FullExtreme<MINIMUM> {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(1), SaveSet::all(1));
    const EDGES: SaveSet = SaveSet::all(1);
    const REQUESTED: Option<RequestedDifferentiation<ReduceOptions>> =
        Some(RequestedDifferentiation {
            save: overload_gradient::full_save,
            vjp: overload_gradient::full_requested,
        });

    fn vjp(
        _options: &ReduceOptions,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        overload_gradient::full_gradient(saved, cotangents).map(|gradient| vec![gradient])
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
struct ExtremeKernel<const MINIMUM: bool, const PAIRED: bool, const LANE: u8 = 0>;

impl<const MINIMUM: bool, const PAIRED: bool, const LANE: u8> ExtremeKernel<MINIMUM, PAIRED, LANE> {
    #[inline]
    const fn isa() -> Option<Isa> {
        match LANE {
            1 => Some(Isa::Sse),
            2 => Some(Isa::Avx2),
            _ => None,
        }
    }
}

// SAFETY: supports checks ordered CPU inputs and every fresh contiguous output; execution
// writes each row's value and optional I64 index before publishing either output.
unsafe impl<const MINIMUM: bool, const PAIRED: bool, const LANE: u8> Kernel
    for ExtremeKernel<MINIMUM, PAIRED, LANE>
{
    type Attributes = ReduceOptions;

    fn supports(&self, options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
        if let Some(isa) = Self::isa() {
            let Some(input) = signature.inputs.first() else {
                return false;
            };

            if !cfg!(target_arch = "x86_64")
                || !isa.host_available()
                || !crate::dtype::BOOL_INTEGER_DTYPES.contains(&input.dtype)
                || input.layout.element_stride() > 8
            {
                return false;
            }
        }

        if !PAIRED {
            return options.dims().is_empty() && matches_real_output(options, signature);
        }

        let [values, indices] = signature.outputs else {
            return false;
        };
        let value_signature = KernelSignature {
            outputs: &signature.outputs[..1],
            ..signature
        };

        options.dims().len() == 1
            && matches_real_output(options, value_signature)
            && indices.dtype == I64_DTYPE.identity()
            && indices.device == CPU_DEVICE
            && indices.layout.shape() == values.layout.shape()
            && indices.layout.is_contiguous()
            && indices.layout.element_stride() == I64_DTYPE.element_stride()
    }

    fn configurations(
        &self,
        options: &ReduceOptions,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        match Self::isa() {
            None => reduction_extent_configurations(options, query, IsaLane::Scalar),
            Some(isa) => crate::ops::min::extreme_configurations(
                options,
                query,
                crate::ops::shared::drivers::run::isa_lane(Some(isa)),
            ),
        }
    }

    fn run(
        &self,
        options: &ReduceOptions,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let output = if PAIRED {
            OutputMode::Pair
        } else {
            OutputMode::Value
        };
        execute_ordered(&mut call, options, (MINIMUM, Self::isa(), output))?;
        Ok(KernelOutcome::Ready)
    }
}

macro_rules! overload_kernel {
    ($name:ident, $minimum:literal, $paired:literal, $lane:literal, $summary:literal) => {
        #[doc = $summary]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $name;

        // SAFETY: delegates every obligation to the generic kernel with the same constants.
        unsafe impl Kernel for $name {
            type Attributes = ReduceOptions;

            fn supports(&self, options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
                ExtremeKernel::<$minimum, $paired, $lane>.supports(options, signature)
            }

            fn configurations(
                &self,
                options: &ReduceOptions,
                query: ConfigurationQuery<'_>,
            ) -> ConfigurationSet {
                ExtremeKernel::<$minimum, $paired, $lane>.configurations(options, query)
            }

            fn run(
                &self,
                options: &ReduceOptions,
                call: KernelCall<'_>,
            ) -> Result<KernelOutcome, TensorError> {
                ExtremeKernel::<$minimum, $paired, $lane>.run(options, call)
            }
        }
    };
}

overload_kernel!(
    MinDimCpuScalarKernel,
    true,
    true,
    0,
    "Scalar `min(dim)` values and first I64 indices."
);
overload_kernel!(
    MaxDimCpuScalarKernel,
    false,
    true,
    0,
    "Scalar `max(dim)` values and first I64 indices."
);
overload_kernel!(
    MinAllCpuScalarKernel,
    true,
    false,
    0,
    "Scalar full `min()` reduction."
);
overload_kernel!(
    MaxAllCpuScalarKernel,
    false,
    false,
    0,
    "Scalar full `max()` reduction."
);

overload_kernel!(
    MinDimIntCpuSseKernel,
    true,
    true,
    1,
    "Force-only integer min dim comparison tiles."
);
overload_kernel!(
    MinDimIntCpuAvx2Kernel,
    true,
    true,
    2,
    "Force-only integer min dim comparison tiles."
);
overload_kernel!(
    MinAllIntCpuSseKernel,
    true,
    false,
    1,
    "Force-only integer min all comparison tiles."
);
overload_kernel!(
    MinAllIntCpuAvx2Kernel,
    true,
    false,
    2,
    "Force-only integer min all comparison tiles."
);
overload_kernel!(
    MaxDimIntCpuSseKernel,
    false,
    true,
    1,
    "Force-only integer max dim comparison tiles."
);
overload_kernel!(
    MaxDimIntCpuAvx2Kernel,
    false,
    true,
    2,
    "Force-only integer max dim comparison tiles."
);
overload_kernel!(
    MaxAllIntCpuSseKernel,
    false,
    false,
    1,
    "Force-only integer max all comparison tiles."
);
overload_kernel!(
    MaxAllIntCpuAvx2Kernel,
    false,
    false,
    2,
    "Force-only integer max all comparison tiles."
);

pub(super) fn install<const MINIMUM: bool>(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    let dim_identity = OperationIdentity {
        name: if MINIMUM { "min_dim" } else { "max_dim" },
        version: "1.0.0",
    };
    let full_identity = OperationIdentity {
        name: if MINIMUM { "min_all" } else { "max_all" },
        version: "1.0.0",
    };

    register::<DimExtreme<MINIMUM>>(
        builder,
        dim_identity,
        &[OutputAlias::Fresh, OutputAlias::Fresh],
    )?;
    register::<FullExtreme<MINIMUM>>(builder, full_identity, &[OutputAlias::Fresh])?;

    if MINIMUM {
        register_cpu_kernel(
            builder,
            dim_identity,
            ("min_dim_cpu_scalar", "1.0.0"),
            (None, PrioritySlot::F32),
            MinDimCpuScalarKernel,
        )?;
        register_cpu_kernel(
            builder,
            full_identity,
            ("min_all_cpu_scalar", "1.0.0"),
            (None, PrioritySlot::F32),
            MinAllCpuScalarKernel,
        )
    } else {
        register_cpu_kernel(
            builder,
            dim_identity,
            ("max_dim_cpu_scalar", "1.0.0"),
            (None, PrioritySlot::F32),
            MaxDimCpuScalarKernel,
        )?;
        register_cpu_kernel(
            builder,
            full_identity,
            ("max_all_cpu_scalar", "1.0.0"),
            (None, PrioritySlot::F32),
            MaxAllCpuScalarKernel,
        )
    }?;

    install_candidates::<MINIMUM>(builder, dim_identity, full_identity)
}

fn install_candidates<const MINIMUM: bool>(
    builder: &mut RuntimeBuilder,
    dim: OperationIdentity,
    full: OperationIdentity,
) -> Result<(), TensorError> {
    macro_rules! candidates {
        ($($operation:ident, $name:literal, $isa:ident, $kernel:ident);* $(;)?) => {$(
            register_cpu_kernel(builder, $operation, ($name, "1.0.0"),
                (Some(Isa::$isa), PrioritySlot::Integral), crate::ops::min::$kernel)?;
        )*};
    }

    if MINIMUM {
        candidates!(
            dim, "min_dim_int_cpu_sse", Sse, MinDimIntCpuSseKernel;
            dim, "min_dim_int_cpu_avx2", Avx2, MinDimIntCpuAvx2Kernel;
            full, "min_all_int_cpu_sse", Sse, MinAllIntCpuSseKernel;
            full, "min_all_int_cpu_avx2", Avx2, MinAllIntCpuAvx2Kernel;
        );
    } else {
        candidates!(
            dim, "max_dim_int_cpu_sse", Sse, MaxDimIntCpuSseKernel;
            dim, "max_dim_int_cpu_avx2", Avx2, MaxDimIntCpuAvx2Kernel;
            full, "max_all_int_cpu_sse", Sse, MaxAllIntCpuSseKernel;
            full, "max_all_int_cpu_avx2", Avx2, MaxAllIntCpuAvx2Kernel;
        );
    }

    Ok(())
}

fn register<O: Operation + Differentiation>(
    builder: &mut RuntimeBuilder,
    identity: OperationIdentity,
    aliases: &'static [OutputAlias],
) -> Result<(), TensorError> {
    builder.register_operation::<O>(OperationSpec {
        identity,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(REAL_FLOAT_ALL_INT_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(1),
        aliases,
    })?;
    builder.register_differentiation::<O>()
}

pub(crate) fn install_max_overloads(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install::<false>(builder)
}

impl Tensor {
    /// Minimum values and first I64 indices along `dim` (`torch.min(dim=...)`).
    ///
    /// Real floats, ten integer encodings and Bool are supported. The value VJP scatters
    /// to the first winner, including NaNs; indices are detached. Only indices and input
    /// layout are saved for requested differentiation. Half VJPs round once at publication.
    ///
    /// # Errors
    /// Same dtype, device, axis and empty-domain errors as [`Self::min_dims`].
    pub fn min_dim(&self, dim: isize, keepdim: bool) -> Result<(Self, Self), TensorError> {
        let (values, indices) = self.apply(DimExtreme::<true> {
            options: ReduceOptions::new([dim], keepdim),
        })?;
        Ok((values, indices.detach()))
    }

    /// Maximum values and first I64 indices along `dim` (`torch.max(dim=...)`).
    ///
    /// Values and gradients follow [`Self::min_dim`] with the comparison reversed.
    ///
    /// # Errors
    /// Same dtype, device, axis and empty-domain errors as [`Self::max_dims`].
    pub fn max_dim(&self, dim: isize, keepdim: bool) -> Result<(Self, Self), TensorError> {
        let (values, indices) = self.apply(DimExtreme::<false> {
            options: ReduceOptions::new([dim], keepdim),
        })?;
        Ok((values, indices.detach()))
    }

    /// Full minimum (`torch.min()`); ties, including NaNs, share the gradient equally.
    ///
    /// Saves the input and result at their original precision. Untied CPU gradients are positive
    /// zero, including with a nonfinite incoming gradient.
    ///
    /// # Errors
    /// Same dtype, device and empty-domain errors as [`Self::min_dims`].
    pub fn min(&self) -> Result<Self, TensorError> {
        self.apply(FullExtreme::<true> {
            options: ReduceOptions::all(),
        })
    }

    /// Full maximum (`torch.max()`); tie and gradient rules follow [`Self::min`].
    ///
    /// # Errors
    /// Same dtype, device and empty-domain errors as [`Self::max_dims`].
    pub fn max(&self) -> Result<Self, TensorError> {
        self.apply(FullExtreme::<false> {
            options: ReduceOptions::all(),
        })
    }
}
