//! Direct normalization over live layouts; half arithmetic stays in F32.

use crate::TensorError;
use crate::dtype::{Bf16, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE};
use crate::kernel::{KernelCall, KernelOutcome};
use crate::ops::layer_norm::moments;
use crate::ops::layer_norm::storage::{Float, Output, Storage};
use crate::ops::layer_norm::vector::mapped_isa;
use crate::ops::shared::canonical::CanonicalFloat;
use crate::ops::shared::normalization::{Normalization, NormalizationKind};
use crate::ops::shared::row_walk::for_output_rows;
use crate::ops::shared::simd::Isa;
use crate::ops::shared::span::ReadSpan;

pub(in crate::ops::layer_norm) fn run(
    attributes: &Normalization,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let dtype = call.inputs()[0].spec().dtype;
    let float_affine = call
        .inputs()
        .get(1)
        .is_some_and(|operand| operand.spec().dtype == F32_DTYPE.identity());
    if dtype == F64_DTYPE.identity() {
        fill::<f64, f64>(attributes, isa, call)
    } else if dtype == F16_DTYPE.identity() {
        if float_affine {
            fill::<F16, f32>(attributes, isa, call)
        } else {
            fill::<F16, F16>(attributes, isa, call)
        }
    } else if float_affine {
        fill::<Bf16, f32>(attributes, isa, call)
    } else {
        fill::<Bf16, Bf16>(attributes, isa, call)
    }
}

fn fill<E: Storage, A: Storage<Float = E::Float>>(
    attributes: &Normalization,
    isa: Option<Isa>,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let input = ReadSpan::<E>::new(call.inputs()[0].as_ptr(), call.inputs()[0].spec().layout);
    let weight = attributes
        .weight
        .then(|| ReadSpan::<A>::new(call.inputs()[1].as_ptr(), call.inputs()[1].spec().layout));
    let bias = attributes.bias.then(|| {
        let ordinal = 1 + usize::from(attributes.weight);
        ReadSpan::<A>::new(
            call.inputs()[ordinal].as_ptr(),
            call.inputs()[ordinal].spec().layout,
        )
    });

    let rows = call.outputs()[1].spec().shape()[0];
    let output = Output(call.outputs()[0].as_mut_ptr());
    let statistics = Output(call.outputs()[1].as_mut_ptr());
    let extent = attributes.extent;
    let count = E::Float::from_f64(extent as f64);
    let one = E::Float::from_f64(1.0);
    let epsilon = E::Float::from_f64(attributes.epsilon());

    for_output_rows(call, rows, |row| {
        let (mean, variance) = match attributes.kind {
            NormalizationKind::Layer => {
                let moments = moments::mapped(extent, isa, |index| {
                    input.get(row * extent + index).expand()
                });
                (moments.mean(), moments.variance())
            }
            NormalizationKind::Rms => {
                let squares = mapped_isa(isa, extent, |index| {
                    let value = input.get(row * extent + index).expand();
                    value * value
                });
                (E::Float::ZERO, squares / count)
            }
        };

        let inverse = one / (variance + epsilon).sqrt();
        statistics.statistics(row, [mean.to_f64(), inverse.to_f64()]);

        for index in 0..extent {
            let flat = row * extent + index;
            let mut value = (input.get(flat).expand() - mean) * inverse;
            if let Some(weight) = weight {
                value = value * weight.get(index).expand();
            }
            if let Some(bias) = bias {
                value = value + bias.get(index).expand();
            }

            output.store::<E>(flat, value);
        }
    })?;

    Ok(KernelOutcome::Ready)
}
