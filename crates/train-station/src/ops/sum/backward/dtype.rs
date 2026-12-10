//! Dtype-aware seeded VJPs preserve each operation's conversion boundary.

use crate::dtype::{Bf16, C64, C128, F16, NumericKind};
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::gradtrack::{Differentiation, SavedOrigin, SavedValue};
use crate::ops::shared::adjoint::schedule::{checkout_for, publish_checked};
use crate::ops::shared::canonical::logical_offset;
use crate::ops::shared::reduction::{Reduction, broadcast_cotangent};
use crate::tensor::Tensor;

use crate::ops::sum::kernels::dtype_arithmetic::{Arithmetic, Storage, tree};
use crate::ops::sum::kernels::dtype_load::{ConvertedRow, Mapping, store};
use crate::ops::sum::kernels::dtyped::{
    CUMPROD, CUMSUM, LOG_SOFTMAX, MEAN, NORM, PRODUCT, Request, SOFTMAX, SUM,
};

pub(crate) fn vjp<const KIND: u8>(
    request: &Request,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Vec<Tensor>, TensorError> {
    let seed = cotangents.first().ok_or_else(|| {
        TensorError::new(ErrorKind::Gradient, "dtype reduction cotangent is missing")
    })?;

    let input = saved
        .iter()
        .find(|value| value.origin() == SavedOrigin::input(0))
        .expect("input metadata is retained for dtype restoration");

    let gradient = if KIND == SUM {
        let plan = Reduction::prepare(input.layout().shape(), &request.options)?;
        broadcast_cotangent(seed, &plan, input.layout().shape())?
    } else if KIND == MEAN || KIND == PRODUCT {
        reduction::<KIND>(request, input, seed)?
    } else if KIND == CUMSUM {
        // The pinned derivative converts the seed before the reverse scan, so
        // narrowing seeds cannot be postponed until after accumulation.
        let primal = NumericKind::from_identity(input.dtype()).expect("built-in primal");
        let seed = seed.cast_with(
            primal.dtype(),
            crate::CastOptions {
                mode: crate::CastMode::Truncate,
            },
        )?;
        if matches!(primal, NumericKind::C64 | NumericKind::C128) {
            let attributes = Request::new(&request.options, primal.dtype().identity(), 0.0);
            if primal == NumericKind::C64 {
                super::dtype_scan::reverse_complex_cumsum::<C64>(&attributes, &seed)?
            } else {
                super::dtype_scan::reverse_complex_cumsum::<C128>(&attributes, &seed)?
            }
        } else {
            let mut gradient =
                crate::ops::cumsum::CumSum::vjp(&(request.dim() as i64), &[], &[seed])?;
            gradient.remove(0)
        }
    } else if KIND == CUMPROD {
        let output = saved
            .iter()
            .find(|value| value.origin() == SavedOrigin::output(0))
            .expect("cumprod output is retained")
            .tensor()?;
        super::dtype_cumprod::vjp(request, &input.tensor()?, (&output, seed))?
    } else if KIND == NORM {
        let output = saved
            .iter()
            .find(|value| value.origin() == SavedOrigin::output(0))
            .expect("norm output is retained")
            .tensor()?;
        super::dtype_norm::vjp(request, &input.tensor()?, (&output, seed))?
    } else {
        // Softmax derivatives need only the published output at its requested precision.
        let mut gradients = match KIND {
            SOFTMAX => {
                crate::ops::softmax::Softmax::vjp(&(request.dim() as i64), saved, cotangents)
            }
            LOG_SOFTMAX => {
                crate::ops::log_softmax::LogSoftmax::vjp(&(request.dim() as i64), saved, cotangents)
            }
            _ => unreachable!("inferred differentiable operation"),
        }?;
        gradients.remove(0)
    };

    let primal = NumericKind::from_identity(input.dtype())
        .expect("built-in primal")
        .dtype();
    Ok(vec![gradient.cast_with(
        primal,
        crate::CastOptions {
            mode: crate::CastMode::Truncate,
        },
    )?])
}

fn reduction<const KIND: u8>(
    request: &Request,
    input: &SavedValue,
    seed: &Tensor,
) -> Result<Tensor, TensorError> {
    if matches!(
        NumericKind::from_identity(request.dtype),
        Some(NumericKind::C64 | NumericKind::C128)
    ) {
        return if request.dtype == crate::C64_DTYPE.identity() {
            if KIND == PRODUCT {
                product::<C64>(request, input, seed)
            } else {
                mean::<C64>(request, input, seed)
            }
        } else {
            if KIND == PRODUCT {
                product::<C128>(request, input, seed)
            } else {
                mean::<C128>(request, input, seed)
            }
        };
    }
    macro_rules! run {
        ($storage:ty) => {
            if KIND == MEAN {
                mean::<$storage>(request, input, seed)
            } else {
                product::<$storage>(request, input, seed)
            }
        };
    }

    match NumericKind::from_identity(request.dtype) {
        Some(NumericKind::F32) => run!(f32),
        Some(NumericKind::F64) => run!(f64),
        Some(NumericKind::F16) => run!(F16),
        Some(NumericKind::Bf16) => run!(Bf16),
        _ => Err(TensorError::new(
            ErrorKind::Gradient,
            "requested dtype is not differentiable",
        )),
    }
}

fn mean<S: Storage>(
    request: &Request,
    input: &SavedValue,
    seed: &Tensor,
) -> Result<Tensor, TensorError> {
    let plan = Reduction::prepare(input.layout().shape(), &request.options)?;
    let runtime = seed.value().runtime();
    let mut checked = checkout_for::<S>(runtime, seed.shape(), seed.value().dtype())?;
    let lease = Value::realize(seed.value())?;

    for index in 0..checked.layout.numel() {
        let offset = logical_offset(seed.layout(), index);
        // SAFETY: the cotangent boundary proved the requested dtype; index is initialized.
        let value = unsafe { lease.as_ptr().add(offset).cast::<S>().read_unaligned() };
        store(
            checked.allocation.as_mut_ptr(),
            index * size_of::<S>(),
            S::narrow(value.widen().divide_count(plan.reduced_extent())),
        );
    }

    let scaled = publish_checked(runtime, checked);
    broadcast_cotangent(&scaled, &plan, input.layout().shape())
}

fn product<S: Storage>(
    request: &Request,
    saved: &SavedValue,
    seed: &Tensor,
) -> Result<Tensor, TensorError> {
    let input = saved.tensor()?;
    let plan = Reduction::prepare(input.shape(), &request.options)?;
    let runtime = seed.value().runtime();
    let mut checked = checkout_for::<S>(runtime, input.shape(), seed.value().dtype())?;
    let input_lease = Value::realize(input.value())?;
    let seed_lease = Value::realize(seed.value())?;
    let source_kind = NumericKind::from_identity(input.dtype().identity()).expect("built-in input");
    let mut prefix = Vec::new();
    for row in 0..plan.output_count() {
        let mut source = ConvertedRow::<S>::new(
            (input_lease.as_ptr(), input.layout(), source_kind),
            Mapping::Reduction(&plan, row),
        );
        let seed_offset = logical_offset(seed.layout(), row);

        // SAFETY: row indexes an initialized seed in the requested storage dtype.
        let scale = unsafe {
            seed_lease
                .as_ptr()
                .add(seed_offset)
                .cast::<S>()
                .read_unaligned()
        }
        .widen();

        let count = plan.reduced_extent();
        let zeros = (0..count)
            .filter(|&index| source.read(index).widen() == S::Accumulator::ZERO)
            .count();

        if zeros == 0 {
            let total = tree(count, true, |index| source.read(index).widen());
            for index in 0..count {
                let gradient =
                    scale.multiply(total.quotient(source.read(index).widen()).conjugate());
                store(
                    checked.allocation.as_mut_ptr(),
                    plan.element_offset(&checked.layout, (row, index)),
                    S::narrow(gradient),
                );
            }
        } else if zeros > 1 && request.options.dims().is_empty() {
            for index in 0..count {
                store(
                    checked.allocation.as_mut_ptr(),
                    plan.element_offset(&checked.layout, (row, index)),
                    S::narrow(S::Accumulator::ZERO),
                );
            }
        } else {
            prefix.clear();
            let mut carry = S::Carry::ONE;
            for index in 0..count {
                prefix.push(S::carry_accumulator(carry));
                carry = carry.multiply(source.read(index).carry());
            }
            carry = S::Carry::ONE;
            for index in (0..count).rev() {
                let slope = prefix[index]
                    .multiply(S::carry_accumulator(carry))
                    .conjugate();
                store(
                    checked.allocation.as_mut_ptr(),
                    plan.element_offset(&checked.layout, (row, index)),
                    S::narrow(scale.multiply(slope)),
                );
                carry = carry.multiply(source.read(index).carry());
            }
        }
    }

    Ok(publish_checked(runtime, checked))
}
