//! Attribute snapshots for every builtin operation family; no numeric kernel is run.

use crate::dtype::NumericKind;
use crate::gradtrack::{Differentiation, RequestedInputs, RequestedVjp, SavedOrigin, SavedValue};
use crate::kernel::catalog::tests::builtin_configurations::Fixture;
use crate::layout::Layout;
use crate::operation::{Operation, TensorSpec};
use crate::ops::shared::normalization::{Normalization, NormalizationKind};
use crate::ops::{
    AddcdivScalar, AddcmulScalar, Arange, AssignIndex, Blocks, Bmm, Clamp, Conv, ConvOptions,
    CrossEntropyOptions, Discovery, Distribution, FillScalar, GeluApproximation, GeneratorState,
    IndexAxes, IntegerRange, LerpScalar, LerpWeight, Linear, MaskedFill, Matmul, NormOptions, Pow,
    PowScalar, ReduceOptions, VarOptions,
};
use crate::runtime::{CPU_DEVICE, Runtime};
use crate::{C64_DTYPE, F32_DTYPE, Tensor, TensorOptions};

pub(super) fn attributes(runtime: &Runtime) -> Vec<Fixture> {
    let mut fixtures = vec![
        Fixture::new(()),
        Fixture::new(false),
        Fixture::new(true),
        Fixture::new(-1i64),
        Fixture::new(0i64),
        Fixture::new(0.125f64),
        Fixture::new(2.0f64),
        Fixture::new(crate::ScalarRhs::from(2.0f64)),
        Fixture::new(crate::ScalarRhs::Int(2)),
        Fixture::new(Bmm),
        Fixture::new(Linear::new(false, None)),
        Fixture::new(Linear::new(true, None)),
        Fixture::new(Linear::new(false, Some(false))),
        Fixture::new(FillScalar::from(1i64)),
        Fixture::new(GeluApproximation::Erf),
        Fixture::new(GeluApproximation::Tanh),
        Fixture::new(Clamp::new(-1i64, 1i64).bounds()),
        Fixture::new(AddcmulScalar::Int(1)),
        Fixture::new(AddcdivScalar::Float(1.0)),
        Fixture::new(LerpWeight::Scalar(LerpScalar::Float(0.25))),
        Fixture::new(LerpWeight::Tensor),
        Fixture::new(CrossEntropyOptions::new()),
        Fixture::new(AssignIndex::new(
            IndexAxes::from(&[][..]),
            runtime.cpu_features(),
        )),
        Fixture::new(NormOptions::new(2.0, None, false)),
        Fixture::new(NormOptions::new(2.0, Some(Box::new([-1])), false)),
        Fixture::new(VarOptions::new([-1], false, 1)),
    ];

    // Numeric cast packs a target ordinal into usize; other usize attributes are axes.
    for kind in NumericKind::ALL {
        fixtures.push(Fixture::new(kind as usize));
    }

    fixtures.push(Fixture::new(*MaskedFill::new(1.0).attributes()));

    for tag in [5u8, 8, 10] {
        fixtures.push(Fixture::new(tag));
    }

    for left in [false, true] {
        for right in [false, true] {
            fixtures.push(Fixture::new(Matmul::new(left, right)));
        }
    }

    for options in [
        ReduceOptions::all(),
        ReduceOptions::new([-1], false),
        ReduceOptions::new([0], true),
    ] {
        fixtures.push(Fixture::new(options));
    }

    for kind in NumericKind::ALL {
        fixtures.push(Fixture::new(
            ReduceOptions::new([-1], false).with_dtype(kind.dtype()),
        ));
        fixtures.push(Fixture::new(
            NormOptions::new(2.0, Some(Box::new([-1])), false).with_dtype(kind.dtype()),
        ));
        fixtures.push(Fixture::new(
            crate::ops::sum::kernels::dtyped::Request::new(
                &ReduceOptions::new([-1], false),
                kind.dtype().identity(),
                2.0,
            ),
        ));
    }

    for extent in [3, 2048] {
        for kind in [NormalizationKind::Layer, NormalizationKind::Rms] {
            for weight in [false, true] {
                for bias in [false, true] {
                    fixtures.push(Fixture::new(
                        Normalization::new(kind, &[extent], (weight, bias, 1e-5)).unwrap(),
                    ));
                }
            }
        }
    }

    for count in [3, 2048 * 2048] {
        let blocks = if count <= 32_768 {
            Blocks::Single(count as u32)
        } else {
            Blocks::Many(vec![32_768; count / 32_768].into())
        };
        fixtures.push(Fixture::new(Discovery::Resolved { count, blocks }));
    }

    constructors(runtime, &mut fixtures);
    private_attributes(runtime, &mut fixtures);
    convolution::<1>(runtime, &mut fixtures, (&[1, 2, 3], &[3, 2, 1]));
    convolution::<1>(runtime, &mut fixtures, (&[1, 2, 256], &[3, 2, 1]));
    convolution::<2>(runtime, &mut fixtures, (&[1, 2, 3, 3], &[3, 2, 1, 1]));
    convolution::<2>(runtime, &mut fixtures, (&[1, 2, 64, 64], &[3, 2, 1, 1]));

    fixtures
}

fn constructors(runtime: &Runtime, fixtures: &mut Vec<Fixture>) {
    let generator = GeneratorState {
        seed: 7,
        counter: 0,
    };
    let distribution = Distribution {
        loc: 0.0,
        scale: 1.0,
    };

    for kind in NumericKind::ALL {
        let options = TensorOptions::new(kind.dtype());
        for count in [3, 2048 * 2048] {
            // Refused constructor dtypes/lengths have no supported kernel signature.
            for tensor in [
                Tensor::linspace_with(0.0, 1.0, count, options),
                Tensor::uniform_with(&[count], generator, distribution, options),
                Tensor::normal_with(&[count], generator, distribution, options),
                Tensor::randint_with(
                    &[count],
                    generator,
                    IntegerRange { low: 0, high: 2 },
                    options,
                ),
                Tensor::randperm_with(count, generator, options),
                Tensor::arange_with(
                    Arange {
                        start: 0i64,
                        end: count as i64,
                        step: 1,
                    },
                    options,
                ),
            ]
            .into_iter()
            .flatten()
            {
                fixtures.push(Fixture::captured(runtime, tensor));
            }
        }
    }
}

fn private_attributes(runtime: &Runtime, fixtures: &mut Vec<Fixture>) {
    let input = Tensor::zeros(&[3, 3]).unwrap();
    fixtures.push(Fixture::captured(runtime, input.add_scalar(1.0).unwrap()));
    fixtures.push(Fixture::captured(
        runtime,
        input.scaled_dot_product_attention(&input, &input).unwrap(),
    ));

    let complex = Tensor::zeros_with(&[3, 3], TensorOptions::new(&C64_DTYPE)).unwrap();
    let saves = [
        SavedValue::from_value(complex.value(), SavedOrigin::input(0)),
        SavedValue::from_value(complex.value(), SavedOrigin::input(1)),
    ];

    for ordinal in [0, 1] {
        let ordinals = [ordinal];
        let request = RequestedVjp::new(
            RequestedInputs::from_ordinals(&ordinals),
            &saves,
            std::slice::from_ref(&complex),
        );
        let rule = <Pow as Differentiation>::REQUESTED.expect("requested pow derivative");
        for gradient in (rule.vjp)(&(), request).unwrap() {
            fixtures.push(Fixture::captured(runtime, gradient.gradient));
        }
    }

    for gradient in
        <PowScalar as Differentiation>::vjp(&2.0.into(), &saves[..1], &[complex]).unwrap()
    {
        fixtures.push(Fixture::captured(runtime, gradient));
    }
}

fn convolution<const DIMENSIONS: usize>(
    runtime: &Runtime,
    fixtures: &mut Vec<Fixture>,
    (input_shape, weight_shape): (&[usize], &[usize]),
) {
    let input_layout = Layout::from_shape(input_shape, 4).unwrap();
    let weight_layout = Layout::from_shape(weight_shape, 4).unwrap();
    let operation =
        Conv::<DIMENSIONS>::new(&input_layout, &weight_layout, ConvOptions::default()).unwrap();
    let inputs = vec![
        TensorSpec::new(F32_DTYPE.identity(), input_layout, CPU_DEVICE),
        TensorSpec::new(F32_DTYPE.identity(), weight_layout, CPU_DEVICE),
    ];

    fixtures.push(Fixture {
        attributes: crate::operation::InvocationAttributes::capture(&operation),
        bound_inputs: Some(inputs),
    });

    // Pending uniform inputs provide the real private adjoint attributes without executing
    // either a sampler or convolution. VJP construction only records these contractions.
    let pending = |shape| {
        Tensor::uniform(
            shape,
            GeneratorState {
                seed: 7,
                counter: 0,
            },
            Distribution {
                loc: 0.0,
                scale: 1.0,
            },
        )
        .unwrap()
    };
    let input = pending(input_shape);
    let weight = pending(weight_shape);
    let output = input.apply_inputs(operation, &[&weight]).unwrap();

    let saves = [
        SavedValue::from_value(input.value(), SavedOrigin::input(0)),
        SavedValue::from_value(weight.value(), SavedOrigin::input(1)),
    ];

    for gradient in
        <Conv<DIMENSIONS> as Differentiation>::vjp(&operation, &saves, &[output]).unwrap()
    {
        fixtures.push(Fixture::captured(runtime, gradient));
    }
}
