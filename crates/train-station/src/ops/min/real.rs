//! Ordered extrema: typed loads, unchanged F32 forward, native I64 indices.

use crate::dtype::{Bf16, Dtype, Element, F16, F32_DTYPE, F64_DTYPE, I64_DTYPE, NumericKind};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, IsaLane, KernelCall, KernelSignature,
    reduction_tree_chunks,
};
use crate::layout::Layout;
use crate::operation::{InferredOutputs, TensorSpec};
use crate::ops::min::kernels::integer;
use crate::ops::min::output::{OutputMode, Sink};
use crate::ops::min::tiles::{Real, scan_packed};
use crate::ops::shared::predicate::REAL_FLOAT_ALL_INT_DTYPES;
use crate::ops::shared::reduction::arg::{execute_arg, infer_arg};
use crate::ops::shared::reduction::extreme::{execute_extreme, infer_extreme};
use crate::ops::shared::reduction::family::{reduced_output, require_cpu, single_input};
use crate::ops::shared::reduction::{ReduceOptions, Reduction, reduction_extent_configurations};
use crate::ops::shared::row_walk::for_output_rows;
use crate::ops::shared::simd::Isa;
use crate::runtime::CPU_DEVICE;

pub(crate) fn infer_real_extreme(
    name: &str,
    options: &ReduceOptions,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let input = single_input(inputs, name)?;
    if input.dtype == F32_DTYPE.identity() {
        return infer_extreme(name, options, inputs);
    }
    let dtype = ordered_dtype(input, name)?;
    let plan = Reduction::prepare(input.shape(), options)?;
    require_nonempty(&plan, name)?;
    reduced_output(&plan, dtype)
}

pub(crate) fn infer_real_arg(
    name: &str,
    options: &ReduceOptions,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let input = single_input(inputs, name)?;
    if input.dtype == F32_DTYPE.identity() && options.dims().len() == 1 {
        return infer_arg(name, options, inputs);
    }
    if options.dims().len() > 1 {
        return Err(TensorError::new(
            ErrorKind::Shape,
            format!("{name} requires one dimension"),
        ));
    }
    ordered_dtype(input, name)?;
    let plan = Reduction::prepare(input.shape(), options)?;
    require_nonempty(&plan, name)?;
    reduced_output(&plan, &I64_DTYPE)
}

fn ordered_dtype(input: &TensorSpec<&Layout>, name: &str) -> Result<&'static Dtype, TensorError> {
    let dtype = NumericKind::from_identity(input.dtype)
        .filter(|_| REAL_FLOAT_ALL_INT_DTYPES.contains(&input.dtype))
        .map(NumericKind::dtype)
        .ok_or_else(|| {
            TensorError::new(
                ErrorKind::Dtype,
                format!("{name} requires a real float, integer or Bool"),
            )
        })?;
    require_cpu(input, name)?;
    Ok(dtype)
}

fn require_nonempty(plan: &Reduction, name: &str) -> Result<(), TensorError> {
    if plan.reduced_extent() == 0 {
        return Err(TensorError::new(
            ErrorKind::Execution,
            format!("{name} of an empty reduction has no identity"),
        ));
    }
    Ok(())
}

pub(crate) fn matches_real_output(options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
    matches(options, signature, false)
}

pub(crate) fn matches_real_index(options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
    options.dims().len() <= 1 && matches(options, signature, true)
}

fn matches(options: &ReduceOptions, signature: KernelSignature<'_>, indexed: bool) -> bool {
    let ([input], [output]) = (signature.inputs, signature.outputs) else {
        return false;
    };
    if !REAL_FLOAT_ALL_INT_DTYPES.contains(&input.dtype)
        || input.device != CPU_DEVICE
        || output.device != CPU_DEVICE
        || output.dtype
            != if indexed {
                I64_DTYPE.identity()
            } else {
                input.dtype
            }
    {
        return false;
    }
    let Ok(plan) = Reduction::prepare(input.layout.shape(), options) else {
        return false;
    };
    let width = if indexed {
        8
    } else {
        input.layout.element_stride()
    };
    plan.reduced_extent() != 0
        && output.layout.shape() == plan.output_shape()
        && output.layout.is_contiguous()
        && output.layout.element_stride() == width
}

pub(crate) fn extreme_configurations(
    options: &ReduceOptions,
    query: ConfigurationQuery<'_>,
    isa: IsaLane,
) -> ConfigurationSet {
    let integer = query
        .signature()
        .inputs
        .first()
        .is_some_and(|input| crate::dtype::BOOL_INTEGER_DTYPES.contains(&input.dtype));
    let configurations = if integer {
        let input = query.signature().inputs[0].layout;
        let plan = Reduction::prepare(input.shape(), options).expect("admitted reduction axes");
        let selected = integer_comparison_isa(&plan, input, isa);
        reduction_tree_chunks(query, selected, plan.reduced_extent()).for_extrema(query, selected)
    } else {
        reduction_extent_configurations(options, query, isa).for_extrema(query, isa)
    };
    if integer && isa != IsaLane::Scalar {
        let mut forced = ConfigurationSet::EMPTY;
        for configuration in configurations.as_slice() {
            forced.push(configuration.for_force());
        }
        forced
    } else {
        configurations
    }
}

fn integer_comparison_isa(plan: &Reduction, input: &Layout, isa: IsaLane) -> IsaLane {
    if !cfg!(target_arch = "x86_64") || input.element_stride() > 8 || isa == IsaLane::Avx512 {
        return IsaLane::Scalar;
    }
    let width = isa.lanes(input.element_stride());
    let packed = plan.packed_suffix(input) && plan.reduced_extent() >= width;
    let independent = plan.inner_rows(input) >= width && plan.output_count() >= width;
    if plan.output_count() > 0 && (packed || independent) {
        isa
    } else {
        IsaLane::Scalar
    }
}

pub(crate) fn execute_real_extreme(
    call: &mut KernelCall<'_>,
    options: &ReduceOptions,
    mode: (bool, Option<Isa>),
) -> Result<(), TensorError> {
    execute_ordered(call, options, (mode.0, mode.1, OutputMode::Value))
}

pub(crate) fn execute_index(
    call: &mut KernelCall<'_>,
    options: &ReduceOptions,
    mode: (bool, Option<Isa>),
) -> Result<(), TensorError> {
    execute_ordered(call, options, (mode.0, mode.1, OutputMode::Index))
}

pub(super) fn execute_ordered(
    call: &mut KernelCall<'_>,
    options: &ReduceOptions,
    mode: (bool, Option<Isa>, OutputMode),
) -> Result<(), TensorError> {
    let dtype = call.inputs()[0].spec().dtype;
    if crate::dtype::BOOL_INTEGER_DTYPES.contains(&dtype) {
        return integer::execute(call, options, mode);
    }
    if dtype == F32_DTYPE.identity() {
        if mode.2 == OutputMode::Pair {
            return execute::<f32>(call, options, (mode.0, mode.1));
        }
        if mode.1.is_none() && mode.2 == OutputMode::Index {
            return execute_arg(call, options, mode.0);
        }
        return execute_extreme(call, options, (mode.0, mode.1));
    }
    if dtype == F64_DTYPE.identity() {
        execute::<f64>(call, options, (mode.0, mode.1))
    } else if dtype == F16::descriptor().identity() {
        execute::<F16>(call, options, (mode.0, mode.1))
    } else {
        execute::<Bf16>(call, options, (mode.0, mode.1))
    }
}

fn execute<E: Real>(
    call: &mut KernelCall<'_>,
    options: &ReduceOptions,
    mode: (bool, Option<Isa>),
) -> Result<(), TensorError> {
    let plan = Reduction::prepare(call.inputs()[0].spec().layout.shape(), options)?;
    let output_mode = if call.outputs().len() == 2 {
        OutputMode::Pair
    } else if call.outputs()[0].spec().dtype == I64_DTYPE.identity() {
        OutputMode::Index
    } else {
        OutputMode::Value
    };
    let sink = Sink::new(call, output_mode);
    let input = call.inputs()[0];
    let source = Source::<E> {
        pointer: input.as_ptr().cast(),
        layout: input.spec().layout,
        plan: &plan,
        packed: plan.packed_suffix(input.spec().layout),
    };
    let width = E::width(mode.1);
    let inner = plan.inner_rows(source.layout);
    for_output_rows(call, plan.output_count().div_ceil(width), |group| {
        let row = group * width;
        let count = width.min(plan.output_count() - row);
        if width > 1 && count == width && inner - row % inner >= width {
            let offset = plan.element_offset(source.layout, (row, 0));
            // SAFETY: inner proves width adjacent rows at every reduced step; the kernel
            // supports gate proved ISA and the input lease outlives all joined workers.
            let indices = unsafe {
                E::independent(
                    source.pointer.cast::<u8>().add(offset).cast(),
                    (plan.reduced_extent(), inner),
                    mode,
                )
            };
            for (lane, &index) in indices.iter().enumerate().take(width) {
                sink.store(row + lane, (source.load(row + lane, index), index));
            }
        } else {
            for row in row..row + count {
                let index = source.winner(row, mode);
                sink.store(row, (source.load(row, index), index));
            }
        }
    })
}

pub(super) struct Source<'a, E> {
    pub pointer: *const E,
    pub layout: &'a Layout,
    pub plan: &'a Reduction,
    pub packed: bool,
}

// SAFETY: the realized lease outlives every joined worker, and workers only read.
unsafe impl<E: Real> Sync for Source<'_, E> {}

impl<E: Real> Source<'_, E> {
    #[inline]
    pub fn load(&self, row: usize, step: usize) -> E {
        let offset = self.plan.element_offset(self.layout, (row, step));
        // SAFETY: the reduction maps an in-bounds logical element of the live lease.
        unsafe {
            self.pointer
                .cast::<u8>()
                .add(offset)
                .cast::<E>()
                .read_unaligned()
        }
    }

    pub fn winner(&self, row: usize, mode: (bool, Option<Isa>)) -> usize {
        if self.packed {
            let offset = self.plan.element_offset(self.layout, (row, 0));
            // SAFETY: the packed suffix contains exactly extent contiguous initialized elements.
            let values = unsafe {
                std::slice::from_raw_parts(
                    self.pointer.cast::<u8>().add(offset).cast::<E>(),
                    self.plan.reduced_extent(),
                )
            };
            return scan_packed(values, mode);
        }
        let mut index = 0;
        let mut best = self.load(row, 0).number();
        for step in 1..self.plan.reduced_extent() {
            let next = self.load(row, step).number();
            if better(mode.0, best, next) {
                best = next;
                index = step;
            }
        }
        index
    }
}

#[inline]
pub(super) fn better(minimum: bool, best: f64, next: f64) -> bool {
    !best.is_nan() && (next.is_nan() || if minimum { next < best } else { next > best })
}
