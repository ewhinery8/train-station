//! Guard misses, invalid inputs, tracked application and metadata-only compilation.
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::kernel::{FallbackReason, Kernel};
use crate::kernels::SquareCpuScalarKernel;
use crate::operation::Operation;
use crate::ops::{Add, Mul, Square, shared::tests::test_support::bits};
use crate::plan::{
    Choice, CompileOptions, Dimension, Fusion, MissReason, Specialization,
    compile::tests::{
        add_mul, builder_with, chain_of, ordinary, ramp, runtime, runtime_with, spec,
    },
};
use crate::runtime::{CPU_DEVICE, CpuFeatures, CpuThreading};
use crate::{BackwardOptions, BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, Tensor};

static EXTENSION_TILES: AtomicUsize = AtomicUsize::new(0);
const REFUSED_EXTENT: usize = 2053;
const UNTILED_EXTENT: usize = 2055;

/// A keyed square whose inference and tile domains each exclude a held-out extent.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
struct ShapeExtension;

impl Operation for ShapeExtension {
    type Attributes = ();
    type Output = Tensor;
    const FAILURE: crate::operation::FailureBehavior =
        crate::operation::FailureBehavior::ContentTotal;

    fn attributes(&self) -> &() {
        &()
    }

    fn infer(
        attributes: &(),
        inputs: &[crate::operation::TensorSpec<&crate::tensor::Layout>],
    ) -> Result<crate::operation::InferredOutputs, crate::TensorError> {
        if inputs[0].shape() == [REFUSED_EXTENT] {
            return Err(crate::TensorError::new(
                ErrorKind::Shape,
                "shape extension refuses this extent",
            ));
        }
        Square::infer(attributes, inputs)
    }

    fn key(_: &()) -> Option<crate::operation::OperationKey> {
        Some(crate::operation::OperationKey::new([]))
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
struct ShapeExtensionKernel;

// SAFETY: all numeric work delegates to the checked scalar square kernel and its
// packed F32 tile. The extra predicate only narrows the supported tile domain.
unsafe impl Kernel for ShapeExtensionKernel {
    type Attributes = ();
    const TILE: Option<crate::kernel::TileImplementation<()>> =
        Some(crate::kernel::TileImplementation {
            supports: |attributes, signature| {
                signature.outputs[0].shape() != [UNTILED_EXTENT]
                    && (SquareCpuScalarKernel::TILE.unwrap().supports)(attributes, signature)
            },
            run: |attributes, call| {
                EXTENSION_TILES.fetch_add(1, Ordering::SeqCst);
                (SquareCpuScalarKernel::TILE.unwrap().run)(attributes, call)
            },
            pair: None,
        });

    fn supports(&self, attributes: &(), signature: crate::kernel::KernelSignature<'_>) -> bool {
        SquareCpuScalarKernel.supports(attributes, signature)
    }

    fn configurations(
        &self,
        attributes: &(),
        query: crate::kernel::ConfigurationQuery<'_>,
    ) -> crate::kernel::ConfigurationSet {
        SquareCpuScalarKernel.configurations(attributes, query)
    }

    fn run(
        &self,
        attributes: &(),
        call: crate::kernel::KernelCall<'_>,
    ) -> Result<crate::kernel::KernelOutcome, crate::TensorError> {
        SquareCpuScalarKernel.run(attributes, call)
    }
}

fn extension_runtime() -> Runtime {
    let mut builder = builder_with(CpuThreading::CallerOnly, CpuFeatures::NONE)
        .tuning(
            crate::runtime::TuningPolicy::DEFAULT.with_mode(crate::runtime::TuningMode::Explicit),
        )
        .install(BuiltinCpuProvider)
        .unwrap();

    let identity = crate::operation::OperationIdentity {
        name: "held_out_shape_extension",
        version: "1",
    };

    builder
        .register_operation::<ShapeExtension>(crate::operation::OperationSpec {
            identity,
            domain: crate::operation::OperationDomain::ANY,
            effects: crate::operation::EffectSet::PURE,
            failure: crate::operation::FailureBehavior::ContentTotal,
            input_arity: crate::operation::Arity::Exact(1),
            aliases: &[crate::operation::OutputAlias::Fresh],
        })
        .unwrap();

    builder
        .register_kernel(
            crate::kernel::KernelSpec {
                operation: identity,
                identity: crate::kernel::KernelIdentity {
                    name: "held_out_shape_tile",
                    version: "1",
                },
                priority: 0,
                provider: crate::runtime::ProviderIdentity::of::<ShapeExtensionKernel>("1"),
            },
            ShapeExtensionKernel,
        )
        .unwrap();

    builder.build().unwrap()
}

#[test]
fn shape_extension_checks_held_out_extent() {
    let runtime = extension_runtime();
    runtime.enter(|| {
        let mut builder = Fusion::builder(&runtime);
        let input = builder
            .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &[Dimension::Runtime(0)])
            .unwrap();
        let first = builder.operation(ShapeExtension, &[input]).unwrap()[0];
        let output = builder.operation(Square, &[first]).unwrap()[0];
        let definition = builder.finish(&[output]).unwrap();

        let shape = runtime
            .compile(
                &definition,
                CompileOptions::new().specialize(Specialization::Shape),
            )
            .unwrap();

        assert!(!shape.report().unwrap().variants().is_empty());

        for extent in [
            REFUSED_EXTENT - 1,
            REFUSED_EXTENT,
            REFUSED_EXTENT + 1,
            UNTILED_EXTENT,
        ] {
            let input = ramp(&[extent], 0.125);

            let exact = runtime
                .compile(
                    &definition,
                    CompileOptions::new()
                        .specialize(Specialization::Exact(Box::from([spec(&input)]))),
                )
                .unwrap();

            EXTENSION_TILES.store(0, Ordering::SeqCst);
            let trials = runtime.tuning_stats().trial_runs();
            let ordinary = input.apply(ShapeExtension).and_then(|first| first.square());
            let compiled = shape.apply(&[&input]);
            let cold = exact.apply(&[&input]);

            if extent == REFUSED_EXTENT {
                let error = ordinary.err().unwrap();
                assert_eq!(error.kind(), ErrorKind::Shape);

                for result in [compiled, cold] {
                    let found = result.err().unwrap();
                    assert_eq!(found.kind(), error.kind());
                    assert_eq!(found.to_string(), error.to_string());
                }

                assert_eq!(shape.explain(&[&input]).unwrap().choice(), Choice::Fallback);
                runtime.prepare(&shape, &[&input]).unwrap();
                assert_eq!(EXTENSION_TILES.load(Ordering::SeqCst), 0);
                assert_eq!(runtime.tuning_stats().trial_runs(), trials);
                continue;
            }

            let ordinary = ordinary.unwrap();
            for result in [compiled, cold] {
                let outputs = result.unwrap();
                assert_eq!(outputs.len(), 1);
                assert_eq!(spec(&outputs[0]), spec(&ordinary));
                assert_eq!(bits(&outputs[0]), bits(&ordinary));
            }

            if extent == UNTILED_EXTENT {
                assert_eq!(shape.explain(&[&input]).unwrap().choice(), Choice::Fallback);
                assert_eq!(EXTENSION_TILES.load(Ordering::SeqCst), 0);
            } else {
                assert!(matches!(
                    shape.explain(&[&input]).unwrap().choice(),
                    Choice::Variant(_)
                ));
                assert!(matches!(
                    exact.explain(&[&input]).unwrap().choice(),
                    Choice::Variant(_)
                ));
                assert!(EXTENSION_TILES.load(Ordering::SeqCst) > 0);
            }
        }
    });
}

pub(in crate::plan) fn transposed(shape: [usize; 2], scale: f32) -> Tensor {
    ramp(&[shape[1], shape[0]], scale).transpose(0, 1).unwrap()
}

/// `((a + b) * c + d) * e`, five declared operands.
pub(in crate::plan) fn five_chain(runtime: &Runtime) -> Fusion {
    let plane = [Dimension::Runtime(0), Dimension::Runtime(1)];
    let mut builder = Fusion::builder(runtime);

    let slots: Vec<_> = (0..5)
        .map(|_| {
            builder
                .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &plane)
                .unwrap()
        })
        .collect();

    let sum = builder.operation(Add, &slots[..2]).unwrap()[0];
    let product = builder.operation(Mul, &[sum, slots[2]]).unwrap()[0];
    let shifted = builder.operation(Add, &[product, slots[3]]).unwrap()[0];
    let scaled = builder.operation(Mul, &[shifted, slots[4]]).unwrap()[0];

    builder.finish(&[scaled]).unwrap()
}

#[test]
fn guard_misses_report_their_reason_and_run_the_whole_definition() {
    let runtime = runtime_with(CpuThreading::HelpersAllowed, CpuFeatures::detect());
    runtime.enter(|| {
        let compiled = runtime
            .compile(&add_mul(&runtime, 2, false), CompileOptions::new())
            .unwrap();

        for (shape, reason) in [
            ([1usize, 1023], MissReason::BelowMinimum),
            ([0, 7], MissReason::Empty),
        ] {
            let (x, y, z) = (ramp(&shape, 0.25), ramp(&shape, -0.5), ramp(&shape, 0.125));

            let explained = compiled.explain(&[&x, &y, &z]).unwrap();
            assert_eq!(explained.choice(), Choice::Fallback);
            assert_eq!(explained.miss(), Some(reason));

            runtime.clear_selected_paths();
            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            assert_eq!(bits(&out[0]), ordinary(&x, &y, &z));

            let trace = runtime.selected_paths();
            assert_eq!(trace[0].name, "compiled_apply");
            assert_eq!(trace[0].fallback(), FallbackReason::GuardMiss);
        }
    });
}

#[test]
fn shape_relations_and_gathered_operands_miss_with_complete_fallback() {
    let runtime = runtime();
    runtime.enter(|| {
        let plane = [Dimension::Runtime(0), Dimension::Runtime(1)];
        let wide = [Dimension::Runtime(2), Dimension::Runtime(1)];

        let compiled = runtime
            .compile(
                &chain_of(&runtime, [&plane, &plane, &wide], false),
                CompileOptions::new(),
            )
            .unwrap();

        // Broadcast of a taller z: the intermediate x + y has fewer rows than the output.
        let (x, y, z) = (
            ramp(&[1, 2000], 0.25),
            ramp(&[1, 2000], -0.5),
            ramp(&[3, 2000], 0.5),
        );
        let explained = compiled.explain(&[&x, &y, &z]).unwrap();
        assert_eq!(explained.miss(), Some(MissReason::ShapeRelation));

        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_eq!(bits(&out[0]), ordinary(&x, &y, &z));

        let five = runtime
            .compile(&five_chain(&runtime), CompileOptions::new())
            .unwrap();

        let shape = [40usize, 50];
        let packed: Vec<_> = (0..5).map(|i| ramp(&shape, 0.1 * (i + 1) as f32)).collect();
        let strided: Vec<_> = (0..5)
            .map(|i| transposed(shape, 0.1 * (i + 1) as f32))
            .collect();

        let expected = |inputs: &[Tensor]| {
            let sum = inputs[0].add(&inputs[1]).unwrap();
            let shifted = sum.mul(&inputs[2]).unwrap().add(&inputs[3]).unwrap();
            bits(&shifted.mul(&inputs[4]).unwrap())
        };

        // Four gathered operands fit the reserved buffers; five do not.
        for (count, hit) in [(0, true), (4, true), (5, false)] {
            let mixed: Vec<_> = (0..5)
                .map(|index| {
                    if index < count {
                        strided[index].clone()
                    } else {
                        packed[index].clone()
                    }
                })
                .collect();
            let refs: Vec<_> = mixed.iter().collect();

            let explained = five.explain(&refs).unwrap();
            assert_eq!(
                matches!(explained.choice(), Choice::Variant(_)),
                hit,
                "{count}"
            );

            if !hit {
                assert_eq!(explained.miss(), Some(MissReason::Gathered));
            }

            let out = five.apply(&refs).unwrap();
            assert_eq!(bits(&out[0]), expected(&mixed), "{count}");
        }
    });
}

#[test]
fn stale_hardware_epoch_or_worker_limit_misses_without_changing_results() {
    let runtime = runtime_with(CpuThreading::HelpersAllowed, CpuFeatures::detect());
    runtime.enter(|| {
        let compiled = runtime
            .compile(&add_mul(&runtime, 2, false), CompileOptions::new())
            .unwrap();

        let (x, y, z) = (
            ramp(&[40, 40], 0.25),
            ramp(&[40, 40], -0.5),
            ramp(&[40, 40], 0.125),
        );

        assert!(matches!(
            compiled.explain(&[&x, &y, &z]).unwrap().choice(),
            Choice::Variant(_)
        ));

        runtime.cpu_executor().refresh_topology().unwrap();
        let explained = compiled.explain(&[&x, &y, &z]).unwrap();
        assert_eq!(explained.miss(), Some(MissReason::Stale));

        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        assert_eq!(bits(&out[0]), ordinary(&x, &y, &z));
    });
}

#[test]
fn invalid_inputs_keep_their_error_kinds_and_have_no_effects() {
    let runtime = runtime();
    runtime.enter(|| {
        let compiled = runtime
            .compile(&add_mul(&runtime, 2, false), CompileOptions::new())
            .unwrap();

        let good = ramp(&[40, 40], 0.25);
        let other = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();
        let foreign = other.enter(|| ramp(&[40, 40], 0.5));
        let forked = runtime.fork().enter(|| ramp(&[40, 40], 0.5));
        let double = Tensor::from_slice(&[1.0f64; 1600])
            .unwrap()
            .reshape(&[40, 40])
            .unwrap();
        let rank_one = ramp(&[1600], 0.5);
        let wide = ramp(&[40, 41], 0.5);

        let stats = runtime.memory_stats();
        let cases: [(Vec<&Tensor>, ErrorKind); 7] = [
            (vec![], ErrorKind::Execution),
            (vec![&good, &good], ErrorKind::Catalog),
            (vec![&good, &good, &double], ErrorKind::Catalog),
            (vec![&good, &good, &rank_one], ErrorKind::Shape),
            (vec![&good, &good, &forked], ErrorKind::Execution),
            (vec![&foreign, &foreign, &foreign], ErrorKind::Catalog),
            (vec![&good, &wide, &good], ErrorKind::Shape),
        ];

        for (inputs, kind) in cases {
            assert_eq!(compiled.apply(&inputs).err().unwrap().kind(), kind);
            if !inputs.is_empty() {
                assert_eq!(compiled.explain(&inputs).err().unwrap().kind(), kind);
            }
        }

        assert!(runtime.selected_paths().is_empty());
        assert_eq!(runtime.cpu_executor().started_worker_count(), 0);
        assert_eq!(runtime.memory_stats(), stats);
    });
}

#[test]
fn tracked_inputs_choose_supported_training_or_complete_expansion() {
    let runtime = runtime();
    runtime.enter(|| {
        let compiled = runtime
            .compile(&add_mul(&runtime, 2, false), CompileOptions::new())
            .unwrap();

        let shape = [40usize, 40];
        let values = |tracked: [bool; 3]| -> Vec<Tensor> {
            [0.25f32, -0.5, 0.125]
                .iter()
                .zip(tracked)
                .map(|(&scale, tracked)| {
                    let tensor = ramp(&shape, scale);
                    if tracked {
                        tensor.requires_grad(true).unwrap()
                    } else {
                        tensor
                    }
                })
                .collect()
        };

        let seed = ramp(&shape, 0.0625);
        for tracked in [
            [true, true, true],
            [true, false, false],
            [false, false, true],
        ] {
            let compiled_inputs = values(tracked);
            let refs: Vec<_> = compiled_inputs.iter().collect();

            runtime.clear_selected_paths();
            let out = compiled.apply(&refs).unwrap();

            let trace = runtime.selected_paths();
            if tracked[2] {
                assert_eq!(trace[0].name, "compiled_apply");
                assert_eq!(trace[0].fallback(), FallbackReason::TrackedExpansion);
                assert_eq!(
                    compiled.explain(&refs).unwrap().choice(),
                    Choice::TrackedExpansion
                );
            } else {
                assert!(compiled.explain(&refs).unwrap().choice() == Choice::Training);
                assert_ne!(trace[0].fallback(), FallbackReason::TrackedExpansion);
            }

            out[0]
                .backward_with(BackwardOptions {
                    seed: Some(seed.clone()),
                    retain: false,
                })
                .unwrap();

            let ordinary_inputs = values(tracked);
            let direct = ordinary_inputs[0]
                .add(&ordinary_inputs[1])
                .unwrap()
                .mul(&ordinary_inputs[2])
                .unwrap();
            direct
                .backward_with(BackwardOptions {
                    seed: Some(seed.clone()),
                    retain: false,
                })
                .unwrap();

            assert_eq!(bits(&out[0]), bits(&direct));
            for (index, flag) in tracked.iter().enumerate() {
                assert_eq!(compiled_inputs[index].grad().is_some(), *flag);
                if *flag {
                    assert_eq!(
                        bits(&compiled_inputs[index].grad().unwrap()),
                        bits(&ordinary_inputs[index].grad().unwrap())
                    );
                }
            }
        }
    });
}
