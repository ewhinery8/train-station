//! Mixed-dtype cumulative-product VJP. ATen converts the seed to the primal
//! dtype before multiplying by the saved output and dividing by the primal input.

use crate::dtype::{Bf16, C64, C128, F16, NumericKind};
use crate::error::{ErrorKind, TensorError};
use crate::execution::Value;
use crate::ops::shared::adjoint::schedule::{checkout_for, publish_checked};
use crate::ops::shared::axis_rows::reduced_axis;
use crate::tensor::Tensor;

use crate::ops::sum::kernels::dtype_arithmetic::{Arithmetic, Storage, tree};
use crate::ops::sum::kernels::dtype_load::{ConvertedRow, Mapping, store};
use crate::ops::sum::kernels::dtyped::Request;

pub(in crate::ops::sum) fn vjp(
    request: &Request,
    input: &Tensor,
    pair: (&Tensor, &Tensor),
) -> Result<Tensor, TensorError> {
    let (output, seed) = pair;
    let primal = NumericKind::from_identity(input.dtype().identity()).expect("built-in primal");
    let target = NumericKind::from_identity(request.dtype).expect("built-in output");

    let seed = seed.cast_with(
        primal.dtype(),
        crate::CastOptions {
            mode: crate::CastMode::Truncate,
        },
    )?;

    let axis = reduced_axis(input.shape(), request.dim())?;

    if input.numel() == 0 || axis.extent == 1 {
        return Ok(seed);
    }

    let computation = crate::dtype::promote(primal, target).ok_or_else(|| {
        TensorError::new(ErrorKind::Dtype, "cumprod backward has no promoted dtype")
    })?;

    macro_rules! run {
        ($storage:ty) => {
            compute::<$storage>((request, computation), (input, output), &seed)
        };
    }

    match computation {
        NumericKind::F32 => run!(f32),
        NumericKind::F64 => run!(f64),
        NumericKind::F16 => run!(F16),
        NumericKind::Bf16 => run!(Bf16),
        NumericKind::C64 => run!(C64),
        NumericKind::C128 => run!(C128),
        _ => Err(TensorError::new(
            ErrorKind::Gradient,
            "cumprod backward requires a differentiable dtype",
        )),
    }
}

fn compute<S: Storage>(
    (request, computation): (&Request, NumericKind),
    operands: (&Tensor, &Tensor),
    seed: &Tensor,
) -> Result<Tensor, TensorError> {
    let (input, output) = operands;
    let runtime = input.value().runtime();
    let dtype = runtime
        .catalog()
        .lookup_dtype(computation.dtype().identity())
        .expect("promoted built-in dtype is installed");

    let mut checked = checkout_for::<S>(runtime, input.shape(), dtype)?;
    let input_lease = Value::realize(input.value())?;
    let output_lease = Value::realize(output.value())?;
    let seed_lease = Value::realize(seed.value())?;

    let primal = NumericKind::from_identity(input.dtype().identity()).expect("built-in primal");
    let target = NumericKind::from_identity(output.dtype().identity()).expect("built-in output");
    let axis = reduced_axis(input.shape(), request.dim())?;

    for row in 0..axis.rows {
        let mapping = Mapping::Axis {
            axis: axis.axis,
            row,
            extent: axis.extent,
        };
        let mut inputs =
            ConvertedRow::<S>::new((input_lease.as_ptr(), input.layout(), primal), mapping);
        let mut outputs =
            ConvertedRow::<S>::new((output_lease.as_ptr(), output.layout(), target), mapping);
        let mut seeds =
            ConvertedRow::<S>::new((seed_lease.as_ptr(), seed.layout(), primal), mapping);

        let mut first = axis.extent;
        let mut second = axis.extent;
        for index in 0..axis.extent {
            if inputs.read(index).widen() == S::Accumulator::ZERO {
                if first == axis.extent {
                    first = index;
                } else {
                    second = index;
                    break;
                }
            }
        }

        let mut carry = S::Carry::ZERO;
        for index in (0..first).rev() {
            let value = outputs
                .read(index)
                .widen()
                .conjugate()
                .multiply(seeds.read(index).widen());
            carry = carry.add(S::narrow(value).carry());
            let gradient =
                S::carry_accumulator(carry).quotient(inputs.read(index).widen().conjugate());
            store(
                checked.allocation.as_mut_ptr(),
                mapping.offset(&checked.layout, index),
                S::narrow(gradient),
            );
        }

        if first == axis.extent {
            continue;
        }

        let mut suffix = S::Carry::ONE;
        let total = tree(axis.extent, false, |index| {
            if index > first && index < second {
                suffix = suffix.multiply(inputs.read(index).carry_conjugate());
            }
            let seed = if index >= first && index < second {
                seeds.read(index).widen()
            } else {
                S::Accumulator::ZERO
            };
            S::carry_accumulator(suffix).multiply(seed)
        });

        let prefix = if first == 0 {
            S::Accumulator::ONE
        } else {
            outputs.read(first - 1).widen().conjugate()
        };

        store(
            checked.allocation.as_mut_ptr(),
            mapping.offset(&checked.layout, first),
            S::narrow(total.multiply(prefix)),
        );

        for index in first + 1..axis.extent {
            store(
                checked.allocation.as_mut_ptr(),
                mapping.offset(&checked.layout, index),
                S::narrow(S::Accumulator::ZERO),
            );
        }
    }

    Ok(publish_checked(runtime, checked))
}
