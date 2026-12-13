//! Compiled demand, fresh saves and actual deferred derivative regions.
pub(super) mod test_support;

use std::rc::Rc;

use crate::gradtrack::TrackRef;
use crate::ops::{Add, Mul, Sum, shared::tests::test_support::bits};
use crate::plan::{
    Choice, CompileLimits, CompileOptions, Dimension, Fusion,
    compile::tests::{ramp, runtime},
    training::tests::test_support::add_runtime,
};
use crate::runtime::CPU_DEVICE;
use crate::{BackwardOptions, F32_DTYPE, Tensor};

#[test]
fn tracked_compilation_checks_registered_derivative() {
    for (derivative, size, unused_input) in [false, true]
        .into_iter()
        .flat_map(|derivative| [0, 17, 1025].map(|size| (derivative, size)))
        .flat_map(|(derivative, size)| [false, true].map(|unused| (derivative, size, unused)))
    {
        let runtime = add_runtime(derivative);
        runtime.enter(|| {
            let mut builder = Fusion::builder(&runtime);
            let slots: Vec<_> = (0..if unused_input { 3 } else { 2 })
                .map(|_| {
                    builder
                        .input_dimensions(
                            (F32_DTYPE.identity(), CPU_DEVICE),
                            &[Dimension::Runtime(0)],
                        )
                        .unwrap()
                })
                .collect();

            let output = builder.operation(Add, &slots[..2]).unwrap()[0];
            let output = builder.operation(Add, &[output, slots[1]]).unwrap()[0];
            let source = builder.finish(&[output]).unwrap();
            let compiled = runtime.compile(&source, options()).unwrap();

            let x = ramp(&[size], 0.125).requires_grad(true).unwrap();
            let y = ramp(&[size], -0.25);
            let detached = x.detach();
            let inputs = &[&x, &y, &detached][..slots.len()];
            let forward = detached.add(&y).unwrap().add(&y).unwrap();

            for inputs in [[&detached, &y, &detached], [&detached, &y, &x]] {
                let inputs = &inputs[..slots.len()];
                let output = compiled.apply(inputs).unwrap();
                assert!(output[0].track().is_none());
                assert_eq!(bits(&output[0]), bits(&forward));
                compiled.explain(inputs).unwrap();
            }

            {
                let _guard = crate::no_grad();
                let output = compiled.apply(inputs).unwrap();
                assert!(output[0].track().is_none());
                assert_eq!(bits(&output[0]), bits(&forward));
                compiled.explain(inputs).unwrap();
            }

            if !derivative {
                let ordinary = x.add(&y).expect_err("missing derivative");
                assert_eq!(ordinary.kind(), crate::ErrorKind::Gradient);

                for error in [
                    source
                        .apply(&runtime, inputs)
                        .expect_err("missing derivative"),
                    compiled.explain(inputs).unwrap_err(),
                    compiled.apply(inputs).expect_err("missing derivative"),
                ] {
                    assert_eq!(error.kind(), ordinary.kind());
                    assert_eq!(error.message(), ordinary.message());
                }
            } else {
                assert_eq!(
                    compiled.explain(inputs).unwrap().choice(),
                    if size < 1024 || unused_input {
                        Choice::TrackedExpansion
                    } else {
                        Choice::Training
                    }
                );

                let output = compiled.apply(inputs).unwrap();
                let TrackRef::Node { node, .. } = output[0].track().unwrap() else {
                    panic!("tracked");
                };
                assert_eq!(node.edges().len(), 1);
                assert_eq!(node.saved_payload_bytes(), 0);

                let seed = ramp(&[size], 0.5);
                output[0]
                    .backward_with(BackwardOptions {
                        seed: Some(seed.clone()),
                        retain: false,
                    })
                    .unwrap();

                assert_eq!(bits(&x.grad().unwrap()), bits(&seed));
                assert!(y.grad().is_none());
            }

            let foreign = add_runtime(derivative).enter(|| Tensor::ones(&[size]).unwrap());
            let ordinary = x.add(&foreign).expect_err("foreign owner");
            assert_eq!(ordinary.kind(), crate::ErrorKind::Execution);
            let inputs = &[&x, &foreign, &detached][..slots.len()];
            for error in [
                compiled.explain(inputs).unwrap_err(),
                compiled.apply(inputs).expect_err("foreign owner"),
            ] {
                assert_eq!(error.kind(), ordinary.kind());
            }
        });
    }
}

fn product(runtime: &crate::Runtime, reduction: bool) -> Fusion {
    let mut builder = Fusion::builder(runtime);
    let x = builder
        .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &[Dimension::Runtime(0)])
        .unwrap();
    let y = builder
        .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &[Dimension::Runtime(0)])
        .unwrap();

    let out = builder.operation(Mul, &[x, y]).unwrap()[0];
    let out = if reduction {
        builder.operation(Sum, &[out]).unwrap()[0]
    } else {
        builder.operation(Mul, &[out, y]).unwrap()[0]
    };

    builder.finish(&[out]).unwrap()
}

fn options() -> CompileOptions {
    CompileOptions::new().limits(CompileLimits::DEFAULT)
}

#[test]
fn compiled_one_sided_derivative_is_one_node_and_fuses_numeric_work() {
    let runtime = runtime();
    runtime.enter(|| {
        let definition = product(&runtime, false);
        let compiled = runtime.compile(&definition, options()).unwrap();

        for size in [1023, 1024, 1025, 65537] {
            let x = ramp(&[size], 0.0001).requires_grad(true).unwrap();
            let y = ramp(&[size], -0.0002);
            let seed = ramp(&[size], 0.0003);
            let out = compiled.apply(&[&x, &y]).unwrap();

            if size < 1024 {
                assert_eq!(
                    compiled.explain(&[&x, &y]).unwrap().choice(),
                    Choice::TrackedExpansion
                );
            } else {
                assert!(compiled.explain(&[&x, &y]).unwrap().choice() == Choice::Training);
            }

            let TrackRef::Node { node, .. } = out[0].track().unwrap() else {
                panic!("tracked output");
            };
            assert_eq!(node.edges().len(), 1);

            if size >= 1024 {
                assert!(matches!(node.edges()[0].track_ref(), TrackRef::Leaf { .. }));
            }

            let ordinary_x = x.detach().requires_grad(true).unwrap();
            let ordinary = ordinary_x.mul(&y).unwrap().mul(&y).unwrap();
            ordinary
                .backward_with(BackwardOptions {
                    seed: Some(seed.clone()),
                    retain: false,
                })
                .unwrap();

            runtime.clear_selected_paths();
            out[0]
                .backward_with(BackwardOptions {
                    seed: Some(seed.clone()),
                    retain: false,
                })
                .unwrap();

            assert_eq!(bits(&x.grad().unwrap()), bits(&ordinary_x.grad().unwrap()));
            assert_eq!(bits(&out[0]), bits(&ordinary));
            let paths = runtime.selected_paths();
            assert_eq!(
                paths.len(),
                if size < 1024 { 2 } else { 1 },
                "bounded derivative region, size={size}: {paths:?}"
            );

            runtime.clear_selected_paths();
            let intermediate = seed.mul(&y).unwrap();
            intermediate.eval().unwrap();
            let eager = intermediate.mul(&y).unwrap();
            eager.eval().unwrap();

            assert_eq!(runtime.selected_paths().len(), 2);
            assert_eq!(bits(&eager), bits(&x.grad().unwrap()));
        }
    });
}

#[test]
fn full_product_sum_demand_repeated_ordinals_retention_and_fresh_saves() {
    let runtime = runtime();
    runtime.enter(|| {
        for size in [0, 1, 17, 1025] {
            let seed = Tensor::scalar(-0.5f32).unwrap();
            let x = ramp(&[size], 0.125).requires_grad(true).unwrap();
            let y = ramp(&[size], -0.25).requires_grad(true).unwrap();

            // Fixed declarations admit the structured producer/reduction at every extent.
            let mut builder = Fusion::builder(&runtime);
            let slots: Vec<_> = [&x, &y]
                .iter()
                .map(|input| {
                    builder
                        .input(crate::operation::TensorSpec::new(
                            F32_DTYPE.identity(),
                            input.layout().clone(),
                            CPU_DEVICE,
                        ))
                        .unwrap()
                })
                .collect();

            let mul = builder.operation(Mul, &slots).unwrap()[0];
            let sum = builder.operation(Sum, &[mul]).unwrap()[0];
            let fusion = builder.finish(&[sum]).unwrap();
            let compiled = runtime.compile(&fusion, options()).unwrap();

            for both in [false, true] {
                let x = x.detach().requires_grad(true).unwrap();
                let y = if both {
                    y.detach().requires_grad(true).unwrap()
                } else {
                    y.detach()
                };

                let out = compiled.apply(&[&x, &y]).unwrap();
                let TrackRef::Node { node, .. } = out[0].track().unwrap() else {
                    panic!("tracked");
                };
                assert_eq!(node.edges().len(), if both { 2 } else { 1 });

                out[0].retain_grad().unwrap();
                for retain in [true, false] {
                    out[0]
                        .backward_with(BackwardOptions {
                            seed: Some(seed.clone()),
                            retain,
                        })
                        .unwrap();
                }

                let expected = y
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(|value| -value)
                    .collect::<Vec<_>>();

                assert_eq!(x.grad().unwrap().to_vec::<f32>().unwrap(), expected);
                assert_eq!(y.grad().is_some(), both);
                assert_eq!(out[0].grad().unwrap().to_vec::<f32>().unwrap(), [-1.]);
                assert!(out[0].backward().is_err());
            }

            let z = ramp(&[size], 0.5).requires_grad(true).unwrap();
            let out = compiled.apply(&[&z, &z]).unwrap();
            out[0].backward().unwrap();

            assert_eq!(
                z.grad().unwrap().to_vec::<f32>().unwrap(),
                z.to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(|value| value + value)
                    .collect::<Vec<_>>()
            );
        }
    });
}

#[test]
fn compiled_saves_survive_handle_drop_and_mutation_then_release() {
    let runtime = runtime();
    runtime.enter(|| {
        let compiled = runtime
            .compile(&product(&runtime, false), options())
            .unwrap();

        let mut previous = Vec::new();
        for round in 1..=3 {
            let x = Tensor::ones(&[1025]).unwrap().requires_grad(true).unwrap();
            let mut factor =
                Tensor::from_iter(std::iter::repeat_n(round as f32, 1025), &[1025]).unwrap();
            let weak = Rc::downgrade(factor.value());
            let out = compiled.apply(&[&x, &factor]).unwrap();

            {
                let _guard = crate::no_grad();
                factor.host_write::<f32, _>(|cells| cells.fill(9.)).unwrap();
            }

            drop(factor);
            assert!(weak.upgrade().is_some());

            out[0].sum().unwrap().backward().unwrap();
            let gradient = x.grad().unwrap().to_vec::<f32>().unwrap();

            assert!(
                gradient
                    .iter()
                    .all(|&value| value == (round * round) as f32)
            );
            assert_ne!(gradient, previous);

            previous = gradient;
            assert!(weak.upgrade().is_none());
        }
    });
}

#[test]
fn unused_tracked_input_keeps_no_gradient_or_saved_payload() {
    let runtime = runtime();
    runtime.enter(|| {
        let mut builder = Fusion::builder(&runtime);
        let slots: Vec<_> = (0..3)
            .map(|_| {
                builder
                    .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &[Dimension::Runtime(0)])
                    .unwrap()
            })
            .collect();

        let product = builder.operation(Mul, &slots[..2]).unwrap()[0];
        let twice = builder.operation(Mul, &[product, slots[1]]).unwrap()[0];
        let source = builder.finish(&[twice]).unwrap();

        let compiled = runtime.compile(&source, options()).unwrap();

        let x = Tensor::ones(&[1025]).unwrap().requires_grad(true).unwrap();
        let y = Tensor::ones(&[1025]).unwrap();
        let unused = Tensor::ones(&[1025]).unwrap().requires_grad(true).unwrap();

        let out = compiled.apply(&[&x, &y, &unused]).unwrap();
        let TrackRef::Node { node, .. } = out[0].track().unwrap() else {
            panic!("tracked");
        };

        assert_eq!(node.edges().len(), 1);
        assert_eq!(node.saved_payload_bytes(), 1025 * 4);

        out[0].sum().unwrap().backward().unwrap();
        assert!(x.grad().is_some());
        assert!(unused.grad().is_none());
    });
}

#[test]
fn compiled_broadcast_strided_seeds_and_special_bits_survive_smaller_grants() {
    use crate::plan::compile::tests::runtime_with;
    use crate::runtime::{CpuFeatures, CpuThreading};

    fn mul(left: f32, right: f32) -> f32 {
        if left.is_nan() {
            return f32::from_bits(left.to_bits() | 0x0040_0000);
        }

        if right.is_nan() {
            return f32::from_bits(right.to_bits() | 0x0040_0000);
        }

        let product = left * right;
        if product.is_nan() {
            f32::from_bits(0xffc0_0000)
        } else {
            product
        }
    }

    let values = [
        0.,
        -0.,
        f32::from_bits(1),
        -f32::from_bits(1),
        1.5,
        -2.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fa01234),
        f32::from_bits(0xffc04321),
    ];

    for features in [
        CpuFeatures::NONE,
        CpuFeatures::NONE.with_sse2(CpuFeatures::detect().sse2()),
        CpuFeatures::detect(),
    ] {
        let runtime = runtime_with(CpuThreading::HelpersAllowed, features);
        runtime.enter(|| {
            let mut builder = Fusion::builder(&runtime);
            let x = builder
                .input_dimensions(
                    (F32_DTYPE.identity(), CPU_DEVICE),
                    &[Dimension::Runtime(0), Dimension::Runtime(1)],
                )
                .unwrap();
            let y = builder
                .input_dimensions(
                    (F32_DTYPE.identity(), CPU_DEVICE),
                    &[Dimension::Fixed(1), Dimension::Runtime(1)],
                )
                .unwrap();

            let product = builder.operation(Mul, &[x, y]).unwrap()[0];
            let chain = builder.operation(Mul, &[product, y]).unwrap()[0];
            let source = builder.finish(&[chain]).unwrap();
            let compiled = runtime.compile(&source, options()).unwrap();

            for capacity in [2, 1] {
                runtime.cpu_executor().set_capacity(capacity).unwrap();

                let x = Tensor::ones(&[37, 301])
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let y = Tensor::from_iter((0..301).map(|i| values[i % values.len()]), &[1, 301])
                    .unwrap();
                let seed = Tensor::from_iter(
                    (0..37 * 301).map(|i| values[(i * 3 + 1) % values.len()]),
                    &[301, 37],
                )
                .unwrap()
                .transpose(0, 1)
                .unwrap();

                let expected: Vec<_> = seed
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .enumerate()
                    .map(|(i, seed)| {
                        mul(
                            mul(seed, values[(i % 301) % values.len()]),
                            values[(i % 301) % values.len()],
                        )
                        .to_bits()
                    })
                    .collect();

                let output = compiled.apply(&[&x, &y]).unwrap().remove(0);
                output
                    .backward_with(BackwardOptions {
                        seed: Some(seed),
                        retain: false,
                    })
                    .unwrap();

                assert_eq!(
                    bits(&x.grad().unwrap()),
                    expected,
                    "{features:?}, capacity={capacity}"
                );
            }
        });
    }
}

#[test]
fn training_explanation_does_not_index_the_forward_root_report() {
    let runtime = runtime();
    runtime.enter(|| {
        let compiled = runtime
            .compile(&product(&runtime, false), options())
            .unwrap();

        let x = Tensor::ones(&[65537]).unwrap().requires_grad(true).unwrap();
        let y = Tensor::ones(&[65537]).unwrap();
        let detached = x.detach();
        let ordinary = compiled.explain(&[&detached, &y]).unwrap();
        let Choice::Variant(index) = ordinary.choice() else {
            panic!("forward shape variant");
        };

        assert_eq!(
            compiled.report().unwrap().variants()[index].kind(),
            crate::plan::VariantKind::Shape
        );

        let inner = crate::plan::training::prepare(&compiled, &runtime, &[&x, &y])
            .unwrap()
            .unwrap();
        assert_eq!(
            inner.report().unwrap().variants()[0].kind(),
            crate::plan::VariantKind::Exact
        );

        let training = compiled.explain(&[&x, &y]).unwrap();
        assert_eq!(training.choice(), Choice::Training);
        assert_eq!(
            training.workers(),
            inner.explain(&[&detached, &y]).unwrap().workers()
        );
    });
}

#[test]
fn functional_higher_order_compiled_derivative_errors_without_detaching() {
    let runtime = runtime();
    runtime.enter(|| {
        let definition = product(&runtime, false);
        let compiled = runtime.compile(&definition, options()).unwrap();

        let left = ramp(&[1025], 0.001).requires_grad(true).unwrap();
        let right = ramp(&[1025], -0.002);
        let output = compiled.apply(&[&left, &right]).unwrap();

        assert_eq!(
            compiled.explain(&[&left, &right]).unwrap().choice(),
            Choice::Training
        );

        let result = Tensor::gradients(
            &[&output[0]],
            &[&left],
            crate::GradientOptions {
                seeds: Some(vec![
                    Tensor::from_iter(std::iter::repeat_n(1.0f32, 1025), &[1025]).unwrap(),
                ]),
                create_graph: true,
            },
        );

        assert_eq!(result.err().unwrap().kind(), crate::ErrorKind::Gradient);
        assert!(left.grad().is_none() && right.grad().is_none());

        output[0].sum().unwrap().backward().unwrap();
        assert!(left.grad().is_some() && right.grad().is_none());
    });
}
