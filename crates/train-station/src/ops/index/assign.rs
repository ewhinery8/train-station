//! Snapshot assignment through a basic index. The old allocation stays put.

use crate::error::{ErrorKind, TensorError};
use crate::kernel::{Kernel, KernelCall, KernelOutcome, KernelSignature};
use crate::layout::{Layout, LogicalCopy, copy_logical};
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::ops::copy::host_width;
use crate::ops::index::IndexSpec;
use crate::ops::index::forward::walk::{Walk, copy_region};
use crate::ops::index::plan::{self, Axis, IndexAxes};
use crate::ops::index::region_tiles::{RegionCopy, RegionLane};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::predicate::{CPU_DEVICES, NUMERIC_DTYPES};
use crate::ops::shared::small::Small;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};
use crate::tensor::Tensor;

/// `x[specs] = value` as a functional snapshot: a fresh packed copy of the
/// target with the indexed region replaced. [`Tensor::set_index_`] rebinds the
/// handle to it.
///
/// `value` broadcasts onto the region (right-aligned, leading size-1 axes
/// stripped); the target shape never expands. Both operands keep their
/// storage, so other views of the target are unchanged.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) struct AssignIndex {
    pub(super) axes: IndexAxes,
    // KernelCall carries no feature mask; bind the owning runtime's immutable lane here.
    lane: RegionLane,
}

impl AssignIndex {
    pub(crate) fn new(axes: IndexAxes, features: crate::CpuFeatures) -> Self {
        Self {
            axes,
            lane: RegionLane::from_features(features),
        }
    }
}

const SET_INDEX: OperationIdentity = OperationIdentity {
    name: "set_index",
    version: "1.0.0",
};

impl Operation for AssignIndex {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = Self;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &Self::Attributes {
        self
    }

    fn infer(
        attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        // Registration fixes the arity at two and the domain at host dtypes on cpu.
        let (base, value) = (&inputs[0], &inputs[1]);
        let axes = &attributes.axes;

        if !value_fits(value.shape(), axes.axes()) {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "set_index_ value does not broadcast onto the indexed region",
            ));
        }
        if base.dtype != value.dtype {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "set_index_ requires matching dtypes",
            ));
        }

        Ok(InferredOutputs::one(TensorSpec::new(
            base.dtype,
            Layout::from_shape(base.shape(), base.layout_ref().element_stride())?,
            CPU_DEVICE,
        )))
    }

    fn key(_axes: &Self::Attributes) -> Option<OperationKey> {
        None
    }
}

/// Fresh snapshot of the target with the region replaced.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct AssignIndexCpuKernel;

// SAFETY: `supports` admits only host dtypes on cpu, equal dtypes, a packed
// output of the base shape, a value that broadcasts onto the region, and axes
// that address inside the base shape. Output writes are exclusive and in bounds;
// every output element is written either by the base copy or by the region.
unsafe impl Kernel for AssignIndexCpuKernel {
    type Attributes = AssignIndex;

    fn supports(&self, attributes: &AssignIndex, signature: KernelSignature<'_>) -> bool {
        let axes = &attributes.axes;
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        let [base, value] = inputs else {
            return false;
        };
        let [output] = outputs else {
            return false;
        };

        host_width(output.dtype).is_some()
            && base.dtype == output.dtype
            && value.dtype == output.dtype
            && [base.device, value.device, output.device]
                .iter()
                .all(|device| *device == CPU_DEVICE)
            && output.layout.is_contiguous()
            && output.layout.byte_offset() == 0
            && output.layout.shape() == base.layout.shape()
            && axes_fit(axes.axes(), base.shape())
            && value_fits(value.shape(), axes.axes())
    }

    fn run(
        &self,
        attributes: &AssignIndex,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        let [base, value] = [call.inputs()[0], call.inputs()[1]];
        let width = host_width(base.spec().dtype).expect("supports checked the dtype");
        let output = &mut call.outputs()[0];
        let destination = output.as_mut_ptr();
        let packed = output.spec().layout;
        let axes = attributes.axes.axes();
        let count = plan::region_numel(axes);

        if count != packed.numel() {
            // SAFETY: realize checked the base span; the output is a fresh
            // exclusive packed buffer of the same logical element count.
            unsafe {
                copy_logical(
                    LogicalCopy {
                        source: base.as_ptr(),
                        destination,
                        width,
                    },
                    base.spec().layout,
                    width,
                );
            }
        }

        if count > 0 {
            let rank = plan::region_rank(axes);
            let mut aligned = Small::<isize, INLINE_RANK>::filled(rank, 0);
            let value_layout = value.spec().layout;
            align_strides(value_layout, aligned.as_mut_slice());
            let walk = Walk::new(
                axes,
                packed.byte_strides(),
                (aligned.as_slice(), value_layout.byte_offset() as isize),
            );

            let copy = RegionCopy {
                width,
                lane: attributes.lane,
            };

            // SAFETY: `axes_fit` and `value_fits` bound every walked offset by
            // the packed output and the realized value span; they do not overlap.
            unsafe { copy_region(&walk, (destination, value.as_ptr()), copy) };
        }

        Ok(KernelOutcome::Ready)
    }
}

pub(super) fn install_assign(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<AssignIndex>(OperationSpec {
        identity: SET_INDEX,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(NUMERIC_DTYPES),
            devices: DeviceDomain::OneOf(CPU_DEVICES),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    })?;

    register_cpu_kernel(
        builder,
        SET_INDEX,
        ("set_index_cpu", "1.0.0"),
        (None, PrioritySlot::F32),
        AssignIndexCpuKernel,
    )?;

    builder.register_differentiation::<AssignIndex>()
}

pub(super) fn set_index(
    target: &mut Tensor,
    specs: &[IndexSpec],
    value: &Tensor,
) -> Result<(), TensorError> {
    let axes = plan::bind(target.shape(), specs)?;
    let operation = AssignIndex::new(
        IndexAxes::from(axes.as_slice()),
        target.value().runtime().cpu_features(),
    );
    let snapshot = target.apply_inputs(operation, &[value])?;

    crate::gradtrack::pilot(target)?;
    target.commit_snapshot("set_index", snapshot)
}

/// Byte stride of the value for each region dimension, right-aligned. A value
/// dimension of extent 1, or a missing leading one, broadcasts with stride 0.
fn align_strides(value: &Layout, aligned: &mut [isize]) {
    let (shape, strides) = (value.shape(), value.byte_strides());
    let rank = aligned.len();

    for (dim, slot) in aligned.iter_mut().enumerate() {
        *slot = match (dim + shape.len()).checked_sub(rank) {
            Some(axis) if shape[axis] != 1 => strides[axis],
            _ => 0,
        };
    }
}

/// Whether `value` broadcasts onto the region: after stripping leading size-1
/// axes each dimension equals the region's or is 1, and the target never expands.
fn value_fits(value: &[usize], axes: &[Axis]) -> bool {
    let stripped = strip_leading_ones(value);

    if stripped.len() > plan::region_rank(axes) {
        return false;
    }

    let mut region = plan::region_dims(axes).rev();
    stripped
        .iter()
        .rev()
        .all(|&extent| region.next() == Some(extent) || extent == 1)
}

pub(super) fn strip_leading_ones(shape: &[usize]) -> &[usize] {
    let start = shape
        .iter()
        .position(|extent| *extent != 1)
        .unwrap_or(shape.len());
    &shape[start..]
}

/// Whether every picked index and every sliced coordinate lies inside `shape`.
fn axes_fit(axes: &[Axis], shape: &[usize]) -> bool {
    axes.iter().all(|axis| match *axis {
        Axis::Pick { parent, index } => parent < shape.len() && index < shape[parent],
        Axis::Slice {
            parent,
            start,
            step,
            length,
        } => {
            parent < shape.len()
                && (length == 0 || {
                    let last = start as i128 + (length as i128 - 1) * step as i128;
                    start < shape[parent] && (0..shape[parent] as i128).contains(&last)
                })
        }
        Axis::Inserted => true,
    })
}
