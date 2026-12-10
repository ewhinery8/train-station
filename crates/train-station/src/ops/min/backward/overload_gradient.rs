//! Dimension extrema scatter one saved index; full extrema distribute over equal values/NaNs.

use crate::dtype::{Bf16, F16, NumericKind};
use crate::error::TensorError;
use crate::execution::Value;
use crate::gradtrack::{
    InputGradient, RequestedInputs, RequestedVjp, SaveKind, SavedOrigin, SavedOriginKind,
    SavedValue,
};
use crate::ops::min::tiles::Real;
use crate::ops::shared::adjoint::schedule::{checkout_for, publish_checked, zero_dense};
use crate::ops::shared::canonical::logical_offset;
use crate::ops::shared::reduction::family::first_cotangent;
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::ops::shared::row_walk::logical_index;
use crate::tensor::Tensor;

pub(in crate::ops::min) fn dim_save(
    _options: &ReduceOptions,
    demand: RequestedInputs<'_>,
    origin: SavedOrigin,
) -> SaveKind {
    if !demand.contains(0) {
        return SaveKind::None;
    }
    match (origin.kind(), origin.ordinal()) {
        (SavedOriginKind::Input, 0) => SaveKind::Layout,
        (SavedOriginKind::Output, 1) => SaveKind::Tensor,
        _ => SaveKind::None,
    }
}

pub(in crate::ops::min) fn full_save(
    _options: &ReduceOptions,
    demand: RequestedInputs<'_>,
    origin: SavedOrigin,
) -> SaveKind {
    if demand.contains(0) && origin.ordinal() == 0 {
        SaveKind::Tensor
    } else {
        SaveKind::None
    }
}

pub(in crate::ops::min) fn dim_requested(
    options: &ReduceOptions,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    if !request.demand().contains(0) {
        return Ok(Vec::new());
    }

    let saved = [
        request
            .saved(SavedOrigin::input(0))
            .expect("input layout is saved"),
        request
            .saved(SavedOrigin::output(1))
            .expect("winning indices are saved"),
    ];

    let gradient = dispatch_dim(
        options,
        saved,
        first_cotangent(request.cotangents(), "min/max.dim")?,
    )?;

    Ok(vec![InputGradient {
        input_ordinal: 0,
        gradient,
    }])
}

pub(in crate::ops::min) fn full_requested(
    _options: &ReduceOptions,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    if !request.demand().contains(0) {
        return Ok(Vec::new());
    }

    let saved = [
        request
            .saved(SavedOrigin::input(0))
            .expect("input values are saved"),
        request
            .saved(SavedOrigin::output(0))
            .expect("extreme value is saved"),
    ];

    let gradient = dispatch_full(saved, first_cotangent(request.cotangents(), "min/max")?)?;

    Ok(vec![InputGradient {
        input_ordinal: 0,
        gradient,
    }])
}

fn origin(saved: &[SavedValue], wanted: SavedOrigin) -> &SavedValue {
    saved
        .iter()
        .find(|value| value.origin() == wanted)
        .expect("declared extrema save")
}

pub(in crate::ops::min) fn dim_gradient(
    options: &ReduceOptions,
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Tensor, TensorError> {
    dispatch_dim(
        options,
        [
            origin(saved, SavedOrigin::input(0)),
            origin(saved, SavedOrigin::output(1)),
        ],
        first_cotangent(cotangents, "min/max.dim")?,
    )
}

pub(in crate::ops::min) fn full_gradient(
    saved: &[SavedValue],
    cotangents: &[Tensor],
) -> Result<Tensor, TensorError> {
    dispatch_full(
        [
            origin(saved, SavedOrigin::input(0)),
            origin(saved, SavedOrigin::output(0)),
        ],
        first_cotangent(cotangents, "min/max")?,
    )
}

fn dispatch_dim(
    options: &ReduceOptions,
    saved: [&SavedValue; 2],
    cotangent: &Tensor,
) -> Result<Tensor, TensorError> {
    match NumericKind::from_identity(saved[0].dtype()).expect("floating primal") {
        NumericKind::F32 => dim::<f32>(options, saved, cotangent),
        NumericKind::F64 => dim::<f64>(options, saved, cotangent),
        NumericKind::F16 => dim::<F16>(options, saved, cotangent),
        NumericKind::Bf16 => dim::<Bf16>(options, saved, cotangent),
        _ => unreachable!("only floating extrema record gradient edges"),
    }
}

fn dim<E: Real>(
    options: &ReduceOptions,
    saved: [&SavedValue; 2],
    cotangent: &Tensor,
) -> Result<Tensor, TensorError> {
    let shape = saved[0].layout().shape();
    let plan = Reduction::prepare(shape, options)?;
    let runtime = cotangent.value().runtime();
    let mut checked = checkout_for::<E>(runtime, shape, cotangent.value().dtype())?;
    let destination = checked.allocation.as_mut_ptr().cast::<E>();
    zero_dense(destination, checked.layout.numel());
    let indices = saved[1].tensor()?;
    let index_lease = Value::realize(indices.value())?;
    let seed_lease = Value::realize(cotangent.value())?;

    for row in 0..plan.output_count() {
        let index_offset = logical_offset(indices.layout(), row);
        let seed_offset = logical_offset(cotangent.layout(), row);

        // SAFETY: saved output indices are native I64 winners; the seed has the value output's
        // dtype and shape. The axis partition maps each row to a disjoint gradient element.
        unsafe {
            let index = index_lease
                .as_ptr()
                .add(index_offset)
                .cast::<i64>()
                .read_unaligned() as usize;
            let seed = seed_lease
                .as_ptr()
                .add(seed_offset)
                .cast::<E>()
                .read_unaligned();
            let linear = logical_index(shape, plan.reduced(), plan.kept(), row, index);
            destination.add(linear).write(seed);
        }
    }

    Ok(publish_checked(runtime, checked))
}

fn dispatch_full(saved: [&SavedValue; 2], cotangent: &Tensor) -> Result<Tensor, TensorError> {
    match NumericKind::from_identity(saved[0].dtype()).expect("floating primal") {
        NumericKind::F32 => full::<f32>(saved, cotangent),
        NumericKind::F64 => full::<f64>(saved, cotangent),
        NumericKind::F16 => full::<F16>(saved, cotangent),
        NumericKind::Bf16 => full::<Bf16>(saved, cotangent),
        _ => unreachable!("only floating extrema record gradient edges"),
    }
}

fn full<E: Real>(saved: [&SavedValue; 2], cotangent: &Tensor) -> Result<Tensor, TensorError> {
    let input = saved[0].tensor()?;
    let result = saved[1].tensor()?;
    let runtime = cotangent.value().runtime();
    let mut checked = checkout_for::<E>(runtime, input.shape(), cotangent.value().dtype())?;
    let source = Value::realize(input.value())?;
    let result_lease = Value::realize(result.value())?;
    let seed_lease = Value::realize(cotangent.value())?;

    // SAFETY: full reduction and its validated seed have one E element at their layout offset.
    let (selected, seed) = unsafe {
        (
            result_lease
                .as_ptr()
                .add(result.layout().byte_offset())
                .cast::<E>()
                .read_unaligned()
                .number(),
            seed_lease
                .as_ptr()
                .add(cotangent.layout().byte_offset())
                .cast::<E>()
                .read_unaligned(),
        )
    };

    let matches = |value: E| {
        if selected.is_nan() {
            value.number().is_nan()
        } else {
            value.number() == selected
        }
    };
    let load = |index| {
        let offset = logical_offset(input.layout(), index);
        // SAFETY: logical indices visit only initialized E input elements.
        unsafe { source.as_ptr().add(offset).cast::<E>().read_unaligned() }
    };

    let ties = (0..input.numel())
        .filter(|&index| matches(load(index)))
        .count();
    let share = seed.divided(ties);

    let destination = checked.allocation.as_mut_ptr().cast::<E>();
    for index in 0..input.numel() {
        let value = if matches(load(index)) {
            share
        } else {
            E::from_number(0.0)
        };

        // SAFETY: each dense destination is initialized exactly once before publication.
        unsafe { destination.add(index).write(value) };
    }

    Ok(publish_checked(runtime, checked))
}
