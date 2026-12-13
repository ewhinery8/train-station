//! Packed materialize (`contiguous`) and snapshot [`Tensor::copy_`] for every built-in dtype.

mod representation;
mod schedules;

pub(super) use kernels::cpu::run_copy;
pub use kernels::cpu::{CopyKernel, HostCopyKernel};
pub(super) use kernels::transpose::transpose_tile;
pub(super) use schedules::{tile_configurations, tile_isa};

pub(super) use representation::{require as require_host, width as host_width};
mod kernels;
#[cfg(test)]
mod tests;

use crate::dtype::{DtypeIdentity, F32_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedVjp, SaveKind,
    SaveRequirements, SaveSet, SavedValue,
};
use crate::layout::Layout;
use crate::operation::{
    DtypeDomain, FailureBehavior, InferredOutputs, Operation, OperationIdentity, OperationKey,
    TensorSpec,
};
use crate::ops::{
    cast::{CastMode, CastOptions},
    shared::drivers::register::{PrioritySlot, register_cpu_kernel},
    shared::predicate::{UNARY_SAVE, detached_vjp, unit_attrs},
    shared::simd::Isa,
    shared::unary::owner::register_unary_operation,
};
use crate::runtime::RuntimeBuilder;
use crate::tensor::Tensor;

/// Declares one packed-copy operation for a floating dtype: type, identity, infer,
/// VJP and install. The kernel is shared (`cpu::CopyKernel<WIDTH>`).
macro_rules! copy_operation {
    ($op:ident, $identity:ident, $install:ident, $kernel_name:literal, $dtype:ident, ($width:literal, $dtype_name:literal), $label:literal) => {
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub(crate) struct $op;

        const $identity: OperationIdentity = OperationIdentity {
            name: $label,
            version: "1.0.0",
        };

        impl Operation for $op {
            const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
            type Attributes = ();
            type Output = crate::tensor::Tensor;

            #[inline]
            fn attributes(&self) -> &Self::Attributes {
                unit_attrs()
            }

            fn infer(
                _attributes: &Self::Attributes,
                inputs: &[TensorSpec<&Layout>],
            ) -> Result<InferredOutputs, TensorError> {
                let input = inputs.first().ok_or_else(|| {
                    TensorError::new(ErrorKind::Shape, concat!($label, " requires one input"))
                })?;
                if input.dtype != $dtype.identity() {
                    return Err(TensorError::new(
                        ErrorKind::Dtype,
                        concat!($label, " requires its own dtype"),
                    ));
                }
                Ok(InferredOutputs::one(TensorSpec::new(
                    input.dtype,
                    Layout::from_shape(input.shape(), input.layout_ref().element_stride())?,
                    input.device,
                )))
            }

            fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
                Some(OperationKey::new([]))
            }
        }

        impl Differentiation for $op {
            const SAVE: SaveRequirements =
                SaveRequirements::new(SaveSet::none(1), SaveSet::none(1));
            const EDGES: SaveSet = SaveSet::all(1);
            const REQUESTED: Option<RequestedDifferentiation<()>> = Some(COPY_REQUESTED);

            const HIGHER_ORDER: bool = true;
            fn vjp_graph(
                _: &Self::Attributes,
                request: crate::gradtrack::HigherOrderVjp<'_>,
            ) -> Result<Vec<crate::gradtrack::InputGradient>, TensorError> {
                request.map(|_| Ok(request.cotangents()[0].clone()))
            }

            fn vjp(
                _attributes: &Self::Attributes,
                _saved: &[SavedValue],
                cotangents: &[Tensor],
            ) -> Result<Vec<Tensor>, TensorError> {
                let cotangent = cotangents.first().ok_or_else(|| {
                    TensorError::new(ErrorKind::Gradient, "copy cotangent is missing")
                })?;
                Ok(vec![cotangent.detach()])
            }
        }

        pub(crate) fn $install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
            register_unary_operation::<$op>(
                builder,
                $identity,
                DtypeDomain::OneOf(&[DtypeIdentity {
                    name: $dtype_name,
                    version: "1.0.0",
                }]),
            )?;
            register_cpu_kernel(
                builder,
                $identity,
                ($kernel_name, "1.0.0"),
                (None, PrioritySlot::F32),
                kernels::cpu::CopyKernel::<$width>,
            )?;
            register_cpu_kernel(
                builder,
                $identity,
                (concat!($kernel_name, "_sse"), "1.0.0"),
                (Some(Isa::Sse), PrioritySlot::F32),
                kernels::cpu::CopyKernel::<$width, 1>,
            )?;
            register_cpu_kernel(
                builder,
                $identity,
                (concat!($kernel_name, "_avx2"), "1.0.0"),
                (Some(Isa::Avx2), PrioritySlot::F32),
                kernels::cpu::CopyKernel::<$width, 2>,
            )?;
            builder.register_differentiation::<$op>()
        }
    };
}

copy_operation!(
    CopyF32,
    COPY_F32,
    install_copy_f32,
    "copy_f32_cpu",
    F32_DTYPE,
    (4, "f32"),
    "copy_f32"
);
copy_operation!(
    CopyF64,
    COPY_F64,
    install_copy_f64,
    "copy_f64_cpu",
    F64_DTYPE,
    (8, "f64"),
    "copy_f64"
);

/// Bool, integer, software-half and complex storage; F32 and F64 keep their own copy ops.
const HOST_COPY_DTYPES: &[DtypeIdentity] = &[
    crate::dtype::BOOL_DTYPE.identity(),
    crate::dtype::I8_DTYPE.identity(),
    crate::dtype::U8_DTYPE.identity(),
    crate::dtype::I16_DTYPE.identity(),
    crate::dtype::U16_DTYPE.identity(),
    crate::dtype::I32_DTYPE.identity(),
    crate::dtype::U32_DTYPE.identity(),
    crate::dtype::I64_DTYPE.identity(),
    crate::dtype::U64_DTYPE.identity(),
    crate::dtype::I128_DTYPE.identity(),
    crate::dtype::U128_DTYPE.identity(),
    crate::dtype::F16_DTYPE.identity(),
    crate::dtype::BF16_DTYPE.identity(),
    crate::dtype::C64_DTYPE.identity(),
    crate::dtype::C128_DTYPE.identity(),
];

/// Packed copy of Bool, integer, software-half or complex tensors, by element width.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct CopyHost;

const COPY_HOST: OperationIdentity = OperationIdentity {
    name: "copy_host",
    version: "1.0.0",
};

impl Operation for CopyHost {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = ();
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        unit_attrs()
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let input = inputs
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Shape, "copy_host requires one input"))?;

        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            Layout::from_shape(input.shape(), input.layout_ref().element_stride())?,
            input.device,
        )))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        Some(OperationKey::new([]))
    }
}

impl Differentiation for CopyHost {
    const SAVE: SaveRequirements = UNARY_SAVE;
    const EDGES: SaveSet = SaveSet::all(1);
    const REQUESTED: Option<RequestedDifferentiation<()>> = Some(COPY_REQUESTED);

    const HIGHER_ORDER: bool = true;
    fn vjp_graph(
        _: &Self::Attributes,
        request: crate::gradtrack::HigherOrderVjp<'_>,
    ) -> Result<Vec<crate::gradtrack::InputGradient>, TensorError> {
        request.map(|_| Ok(request.cotangents()[0].clone()))
    }

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        if cotangents[0].dtype().caps().is_differentiable() {
            Ok(vec![cotangents[0].detach()])
        } else {
            detached_vjp(saved, cotangents)
        }
    }
}

fn install_copy_host(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    register_unary_operation::<CopyHost>(builder, COPY_HOST, DtypeDomain::OneOf(HOST_COPY_DTYPES))?;

    register_cpu_kernel(
        builder,
        COPY_HOST,
        ("copy_host_cpu", "1.0.0"),
        (None, PrioritySlot::F32),
        kernels::cpu::HostCopyKernel::<0>,
    )?;
    register_cpu_kernel(
        builder,
        COPY_HOST,
        ("copy_host_cpu_sse", "1.0.0"),
        (Some(Isa::Sse), PrioritySlot::F32),
        kernels::cpu::HostCopyKernel::<1>,
    )?;
    register_cpu_kernel(
        builder,
        COPY_HOST,
        ("copy_host_cpu_avx2", "1.0.0"),
        (Some(Isa::Avx2), PrioritySlot::F32),
        kernels::cpu::HostCopyKernel::<2>,
    )?;

    builder.register_differentiation::<CopyHost>()
}

pub(super) const COPY_REQUESTED: RequestedDifferentiation<()> = RequestedDifferentiation {
    save: |_, _, _| SaveKind::None,
    vjp: copy_requested,
};

fn copy_requested(_: &(), request: RequestedVjp<'_>) -> Result<Vec<InputGradient>, TensorError> {
    Ok(request
        .demand()
        .ordinals()
        .map(|input_ordinal| InputGradient {
            input_ordinal,
            gradient: request.cotangents()[0].detach(),
        })
        .collect())
}

/// Registers the F32, F64 and host-dtype copies.
pub(crate) fn install_copy(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    install_copy_f32(builder)?;
    install_copy_f64(builder)?;
    install_copy_host(builder)
}

impl Tensor {
    /// Copies `source` into `self` (`torch.Tensor.copy_`).
    ///
    /// `source` broadcasts to `self`'s shape and converts to `self`'s dtype with
    /// [`CastMode::Truncate`]; a same-dtype copy preserves the encoded bits. `self`'s layout may
    /// become contiguous.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] if `source` does not broadcast to `self`'s shape. [`ErrorKind::Device`]
    /// if the devices differ. [`ErrorKind::Dtype`] if no conversion exists between the dtypes.
    /// [`ErrorKind::Execution`] if the runtimes differ or a float-to-integer conversion is out of
    /// range. [`ErrorKind::Gradient`] if `self` is a requires-grad leaf while gradient recording is
    /// on. A failed call leaves `self` unchanged.
    pub fn copy_(&mut self, source: &Tensor) -> Result<(), TensorError> {
        crate::gradtrack::pilot(self)?;
        if !self.value().runtime().same_owner(source.value().runtime()) {
            return Err(TensorError::new(
                ErrorKind::Execution,
                "operands use different runtimes",
            ));
        }
        if source.device().identity() != self.device().identity() {
            return Err(TensorError::new(
                ErrorKind::Device,
                "copy_ requires matching devices",
            ));
        }

        let expanded;
        let source = if source.shape() == self.shape() {
            source
        } else {
            expanded = source.expand(self.shape())?;
            &expanded
        };

        let result = if source.dtype().identity() != self.dtype().identity() {
            // The cast writes the final packed snapshot directly, including broadcast loads.
            source.cast_with(
                self.dtype(),
                CastOptions {
                    mode: CastMode::Truncate,
                },
            )?
        } else if source.dtype().identity() == F32_DTYPE.identity() {
            source.apply(CopyF32)?
        } else if source.dtype().identity() == F64_DTYPE.identity() {
            source.apply(CopyF64)?
        } else {
            source.apply(CopyHost)?
        };

        self.commit_snapshot("copy_", result)
    }
}
