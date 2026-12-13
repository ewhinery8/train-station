//! Targets, numerics, classes, special values, failure order and fallback boundaries.
use crate::operation::Numerics;
use crate::ops::{Add, SumDims, shared::tests::test_support::bits};
use crate::plan::{
    Choice, CompileOptions, DeclineReason, Dimension, Fusion, Specialization, SpecializationPolicy,
    VariantKind,
    compile::tests::guard::{five_chain, transposed},
    compile::tests::{add_mul, builder_with, ordinary, ramp, runtime, runtime_with},
};
use crate::runtime::{CPU_DEVICE, CpuFeatures, CpuThreading};
use crate::tensor::Layout;
use crate::{
    BackwardOptions, BuiltinCpuProvider, ErrorKind, F32_DTYPE, IndexSpec, ReduceOptions, Runtime,
    Tensor,
};

#[test]
fn compiled_tile_scratch_uses_actual_gather_count() {
    crate::plan::compile::tests::scratch_test_support::actual_gathers();
}

#[test]
fn exact_tiles_decline_rank_reducing_sum() {
    let runtime = runtime();
    runtime.enter(|| {
        // Keepdim has the same rank but incompatible extents. A unit reduction
        // has a legal coordinate map but still lacks an independent tile body.
        for (columns, keepdim) in [(4, false), (4, true), (1, true)] {
            let input =
                Tensor::from_iter((1..=8 * columns).map(|value| value as f32), &[8, columns])
                    .unwrap();
            let input_spec = crate::plan::compile::tests::spec(&input);
            let mut builder = Fusion::builder(&runtime);
            let slot = builder.input(input_spec.clone()).unwrap();
            let output = builder
                .operation(SumDims::new(ReduceOptions::new([1], keepdim)), &[slot])
                .unwrap()[0];
            let definition = builder.finish(&[output]).unwrap();
            let binding =
                crate::plan::region::bind_nodes(&definition, vec![input_spec.clone()]).unwrap();

            assert!(
                crate::plan::compile::tiles::chain(&runtime, binding.region(&definition))
                    .unwrap()
                    .is_none()
            );

            let options =
                CompileOptions::new().specialize(Specialization::Exact(Box::from([input_spec])));
            let compiled = runtime.compile(&definition, options.clone()).unwrap();
            let report = compiled.report().unwrap();

            assert!(report.variants().is_empty());
            assert!(report.declined().iter().any(|record| {
                record.kind() == VariantKind::Exact && record.reason() == DeclineReason::Ineligible
            }));
            assert_eq!(
                compiled.explain(&[&input]).unwrap().choice(),
                Choice::Fallback
            );

            let expected_shape: &[usize] = if keepdim { &[8, 1] } else { &[8] };
            let expected: Vec<f32> = (0..8)
                .map(|row| {
                    (1..=columns)
                        .map(|column| (row * columns + column) as f32)
                        .sum()
                })
                .collect();
            let output = compiled.apply(&[&input]).unwrap().remove(0);

            assert_eq!(output.shape(), expected_shape);
            assert_eq!(output.to_vec::<f32>().unwrap(), expected);
            assert_eq!(
                bits(&output),
                bits(&definition.apply_unfused(&runtime, &[&input]).unwrap()[0])
            );

            let tracked = input.requires_grad(true).unwrap();
            let output = compiled.apply(&[&tracked]).unwrap().remove(0);
            let seed =
                Tensor::from_iter((2..10).map(|value| value as f32), expected_shape).unwrap();

            assert_eq!(output.shape(), expected_shape);
            assert_eq!(output.to_vec::<f32>().unwrap(), expected);
            output
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap();
            let gradient = tracked.grad().unwrap();

            assert_eq!(gradient.shape(), &[8, columns]);
            assert_eq!(
                gradient.to_vec::<f32>().unwrap(),
                (0..8 * columns)
                    .map(|index| (index / columns + 2) as f32)
                    .collect::<Vec<_>>()
            );

            let error = runtime
                .compile(&definition, options.policy(SpecializationPolicy::Required))
                .err()
                .unwrap();

            assert_eq!(error.kind(), ErrorKind::Catalog);
            assert_eq!(
                error.message(),
                "required specialization produced no variant"
            );
        }
    });
}

#[test]
fn partial_definitions_never_run_partially_and_unsupported_targets_decline() {
    let runtime = runtime();
    runtime.enter(|| {
        let compiled = runtime
            .compile(&add_mul(&runtime, 2, true), CompileOptions::new())
            .unwrap();
        let report = compiled.report().unwrap();

        assert!(report.variants().is_empty());
        assert!(
            report
                .declined()
                .iter()
                .any(|record| record.reason() == DeclineReason::ShapeProgram
                    || record.reason() == DeclineReason::Ineligible)
        );

        let (x, y, z) = (
            ramp(&[40, 40], 0.25),
            ramp(&[40, 40], -0.5),
            ramp(&[40, 40], 0.125),
        );
        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_eq!(out.len(), 2);
        let sum = x.add(&y).unwrap();
        assert_eq!(bits(&out[0]), bits(&sum));
        assert_eq!(bits(&out[1]), bits(&sum.mul(&z).unwrap()));

        assert!(
            runtime
                .compile(
                    &add_mul(&runtime, 2, true),
                    CompileOptions::new().policy(SpecializationPolicy::Required)
                )
                .is_err()
        );
    });

    // Relaxed numerics exclude the strict tile bodies: no variant, complete fallback.
    let mut builder = builder_with(CpuThreading::CallerOnly, CpuFeatures::detect());
    builder.numerics = Numerics::STRICT.allow_contraction();
    let relaxed = builder
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    relaxed.enter(|| {
        let compiled = relaxed
            .compile(&add_mul(&relaxed, 2, false), CompileOptions::new())
            .unwrap();
        let report = compiled.report().unwrap();

        assert!(report.variants().is_empty());
        assert!(
            report
                .declined()
                .iter()
                .all(|record| record.reason() != DeclineReason::Opaque)
        );

        let (x, y, z) = (
            ramp(&[40, 40], 0.25),
            ramp(&[40, 40], -0.5),
            ramp(&[40, 40], 0.125),
        );
        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_eq!(bits(&out[0]), ordinary(&x, &y, &z));
    });
}

#[test]
fn portable_isa_and_caller_only_variants_agree_bitwise() {
    let reference = {
        let runtime = runtime();
        runtime.enter(|| {
            let (x, y, z) = (
                ramp(&[40, 40], 0.25),
                ramp(&[40, 40], -0.5),
                ramp(&[40, 40], 0.125),
            );
            ordinary(&x, &y, &z)
        })
    };

    for (threading, features) in [
        (CpuThreading::CallerOnly, CpuFeatures::NONE),
        (CpuThreading::CallerOnly, CpuFeatures::detect()),
        (CpuThreading::HelpersAllowed, CpuFeatures::NONE),
        (CpuThreading::HelpersAllowed, CpuFeatures::detect()),
    ] {
        let runtime = runtime_with(threading, features);
        runtime.enter(|| {
            let compiled = runtime
                .compile(&add_mul(&runtime, 2, false), CompileOptions::new())
                .unwrap();

            assert!(!compiled.report().unwrap().variants().is_empty());

            let (x, y, z) = (
                ramp(&[40, 40], 0.25),
                ramp(&[40, 40], -0.5),
                ramp(&[40, 40], 0.125),
            );
            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            assert_eq!(bits(&out[0]), reference, "{threading:?} {features:?}");

            let strided = compiled
                .apply(&[&transposed([40, 40], 0.25), &y, &z])
                .unwrap();
            let base = ramp(&[40, 40], 0.25).transpose(0, 1).unwrap();
            assert_eq!(bits(&strided[0]), ordinary(&base, &y, &z));
        });
    }
}

#[test]
fn compilation_is_metadata_only_and_output_metadata_is_fixed_before_handles_escape() {
    let runtime = runtime_with(CpuThreading::HelpersAllowed, CpuFeatures::detect());
    runtime.enter(|| {
        let definition = add_mul(&runtime, 2, false);
        let before = (
            runtime.memory_stats(),
            runtime.cpu_executor().started_worker_count(),
        );

        let compiled = runtime.compile(&definition, CompileOptions::new()).unwrap();

        assert_eq!(runtime.memory_stats(), before.0);
        assert_eq!(runtime.cpu_executor().started_worker_count(), before.1);
        assert!(runtime.selected_paths().is_empty());

        let (x, y, z) = (
            ramp(&[40, 40], 0.25),
            ramp(&[40, 40], -0.5),
            ramp(&[40, 40], 0.125),
        );
        let out = compiled.apply(&[&x, &y, &z]).unwrap();

        let layout = out[0].layout().clone();
        assert_eq!(layout, Layout::from_shape(&[40, 40], 4).unwrap());
        let _ = out[0].to_vec::<f32>().unwrap();
        assert_eq!(out[0].layout(), &layout);

        assert_eq!(
            out[0].layout(),
            x.add(&y).unwrap().mul(&z).unwrap().layout()
        );
    });
}

#[test]
fn worker_classes_follow_the_bandwidth_thresholds_at_their_boundaries() {
    let runtime = runtime_with(CpuThreading::HelpersAllowed, CpuFeatures::detect());
    runtime.enter(|| {
        let compiled = runtime
            .compile(&add_mul(&runtime, 2, false), CompileOptions::new())
            .unwrap();
        let report = compiled.report().unwrap();
        let classes: Vec<_> = report
            .variants()
            .iter()
            .map(|variant| (variant.workers(), variant.floor()))
            .collect();

        // The widest node reads two operands and writes one: 3 words per element.
        let teams = crate::plan::compile::tests::teams(&runtime);

        if teams {
            assert_eq!(classes, [(2, 10923), (1, 1024)]);
        } else {
            assert_eq!(classes, [(1, 1024)]);
        }

        for count in [1023usize, 1024, 1025, 10_922, 10_923, 10_924, 65_537] {
            let (x, y, z) = (
                ramp(&[1, count], 0.25),
                ramp(&[1, count], -0.5),
                ramp(&[1, count], 0.125),
            );

            let explained = compiled.explain(&[&x, &y, &z]).unwrap();
            let expected = match count {
                0..=1023 => None,
                1024..=10_922 => Some(1),
                _ => Some(if teams { 2 } else { 1 }),
            };

            match expected {
                None => assert_eq!(explained.choice(), Choice::Fallback, "{count}"),
                Some(workers) => {
                    assert!(matches!(explained.choice(), Choice::Variant(_)), "{count}");
                    assert_eq!(
                        report.variants()[match explained.choice() {
                            Choice::Variant(index) => index,
                            _ => unreachable!(),
                        }]
                        .workers(),
                        workers,
                        "{count}"
                    );
                }
            }

            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            assert_eq!(bits(&out[0]), ordinary(&x, &y, &z), "{count}");
        }
    });
}

/// `(x + y) / z`: zero-divisor IEEE results keep their logical columns through gathers.
fn add_div(runtime: &Runtime) -> Fusion {
    let plane = [Dimension::Runtime(0), Dimension::Runtime(1)];
    let row = [Dimension::Fixed(1), Dimension::Runtime(1)];
    let mut builder = Fusion::builder(runtime);
    let slots: Vec<_> = [&plane[..], &plane[..], &row[..]]
        .iter()
        .map(|declared| {
            builder
                .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), declared)
                .unwrap()
        })
        .collect();

    let sum = builder.operation(Add, &slots[..2]).unwrap()[0];
    let quotient = builder
        .operation(crate::ops::Div, &[sum, slots[2]])
        .unwrap()[0];

    builder.finish(&[quotient]).unwrap()
}

#[test]
fn zero_divisor_columns_stay_row_major_through_gathered_tiles() {
    let runtime = runtime_with(CpuThreading::HelpersAllowed, CpuFeatures::detect());
    runtime.enter(|| {
        let compiled = runtime
            .compile(&add_div(&runtime), CompileOptions::new())
            .unwrap();
        let definition = add_div(&runtime);
        let inputs = [
            ramp(&[1, 1025], 0.25),
            ramp(&[1, 1025], 0.5),
            ramp(&[1, 1025], 1.0),
        ];
        let specs = inputs
            .iter()
            .map(|input| {
                crate::operation::TensorSpec::new(
                    input.dtype().identity(),
                    input.layout().clone(),
                    CPU_DEVICE,
                )
            })
            .collect();
        let binding = crate::plan::region::bind_nodes(&definition, specs).unwrap();

        assert_eq!(
            binding.region(&definition).failure(),
            crate::operation::FailureBehavior::ContentTotal
        );

        assert!(!compiled.report().unwrap().variants().is_empty());

        let (rows, columns) = (40usize, 301usize);
        for zero_column in [0usize, 7, 300] {
            let base = ramp(&[rows, columns], 0.25);
            let x = base
                .index(&[
                    IndexSpec::Slice {
                        start: None,
                        end: None,
                        step: -1,
                    },
                    IndexSpec::Slice {
                        start: None,
                        end: None,
                        step: -1,
                    },
                ])
                .unwrap();

            let y = ramp(&[rows, columns], -0.5);
            let mut divisors: Vec<f32> = (0..columns).map(|i| i as f32 + 1.0).collect();
            divisors[zero_column] = 0.0;
            let z = Tensor::from_iter(divisors, &[1, columns]).unwrap();

            // A zero divisor is the IEEE quotient, not a failure:
            // the compiled path must put `+-inf` (or NaN) in exactly the zero column of every
            // row, bit for bit as the eager expression does.
            let expected = x.add(&y).unwrap().div(&z).unwrap().to_vec::<f32>().unwrap();
            let out = compiled.apply(&[&x, &y, &z]).unwrap();

            assert_eq!(
                bits(&out[0]),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );

            for (index, value) in expected.iter().enumerate() {
                assert_eq!(
                    !value.is_finite(),
                    index % columns == zero_column,
                    "row-major index {index}"
                );
            }
        }

        // Without a zero the same compiled path agrees bitwise.
        let (x, y) = (ramp(&[rows, columns], 0.25), ramp(&[rows, columns], -0.5));
        let z = ramp(&[1, columns], 0.375);
        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_eq!(bits(&out[0]), bits(&x.add(&y).unwrap().div(&z).unwrap()));
    });
}

#[test]
fn special_values_and_smaller_grants_are_bit_identical_through_gathers() {
    let runtime = runtime_with(CpuThreading::HelpersAllowed, CpuFeatures::detect());
    runtime.enter(|| {
        let compiled = runtime
            .compile(&add_mul(&runtime, 2, false), CompileOptions::new())
            .unwrap();

        let literals = [
            0.0f32,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0xffc0_1234),
            f32::from_bits(0x7fa0_1234),
            1.5,
        ];
        let shape = [37usize, 301];
        let fill = |seed: usize| {
            Tensor::from_iter(
                (0..shape[0] * shape[1]).map(|i| literals[(i * 7 + seed) % literals.len()]),
                &shape,
            )
            .unwrap()
        };

        let (x, y, z) = (fill(1), fill(3), fill(5));
        let flipped = x.transpose(0, 1).unwrap().transpose(0, 1).unwrap();

        for operand in [&x, &flipped] {
            let out = compiled.apply(&[operand, &y, &z]).unwrap();
            assert_eq!(bits(&out[0]), ordinary(operand, &y, &z));
        }

        let reversed = Tensor::from_iter(
            (0..shape[0] * shape[1]).map(|i| literals[(i * 3 + 2) % literals.len()]),
            &[shape[1], shape[0]],
        )
        .unwrap()
        .transpose(0, 1)
        .unwrap();
        let out = compiled.apply(&[&reversed, &y, &z]).unwrap();
        assert_eq!(bits(&out[0]), ordinary(&reversed, &y, &z));

        // A smaller actual grant binds a complete smaller configuration of the same variant.
        runtime.cpu_executor().set_capacity(1).unwrap();
        runtime.clear_selected_paths();

        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_eq!(bits(&out[0]), ordinary(&x, &y, &z));
        assert_eq!(runtime.selected_paths().last().unwrap().workers(), 1);
    });
}

#[test]
fn gather_overflow_at_execution_runs_the_complete_source_before_launch() {
    let runtime = runtime();
    runtime.enter(|| {
        let compiled = runtime
            .compile(&five_chain(&runtime), CompileOptions::new())
            .unwrap();

        let variant = match &compiled.plan.extension {
            crate::plan::Extension::Variants(set) => {
                std::sync::Arc::clone(&set.variants[0].executable)
            }
            _ => unreachable!(),
        };

        let shape = [40usize, 50];
        let inputs: Vec<_> = (0..5)
            .map(|i| transposed(shape, 0.1 * (i + 1) as f32))
            .collect();
        let refs: Vec<_> = inputs.iter().collect();

        // Bypass the select-time guard: the execute-time classification must still be safe.
        let outputs = crate::consist::Consist::One([crate::execution::DeferredOutput {
            dtype: runtime
                .catalog()
                .lookup_dtype(F32_DTYPE.identity())
                .unwrap(),
            layout: Layout::from_shape(&shape, 4).unwrap(),
            device: *runtime.catalog().lookup_device(CPU_DEVICE).unwrap(),
        }]);
        runtime.clear_selected_paths();

        let values =
            crate::execution::bind_executable_with(&variant, (&runtime, &refs), (outputs, 0));
        let output = Tensor::from_value(std::rc::Rc::clone(&values.as_ref()[0]));

        let sum = inputs[0].add(&inputs[1]).unwrap();
        let shifted = sum.mul(&inputs[2]).unwrap().add(&inputs[3]).unwrap();
        let expected = bits(&shifted.mul(&inputs[4]).unwrap());
        runtime.clear_selected_paths();

        assert_eq!(bits(&output), expected);
        let paths = runtime.selected_paths();
        assert!(!paths.is_empty());
        assert!(paths.iter().all(|path| path.name != "interpreted_tile"));
    });
}
