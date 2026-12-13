//! Explicit compilation, guarded specialization and generator acceptance contracts.
pub(super) mod admission_test_support;
pub(super) mod cache;
pub(super) mod eviction;
pub(super) mod force_test_support;
pub(super) mod guard;
pub(super) mod lifetime;
pub(super) mod policy_test_support;
pub(super) mod projection_test_support;
pub(super) mod replay_tests;
pub(super) mod scratch_test_support;
pub(super) mod target;
pub(super) mod work_tests;

use std::rc::Rc;
use std::sync::Arc;

use crate::operation::TensorSpec;
use crate::ops::{Add, Mul, shared::tests::test_support::bits};
use crate::plan::{Choice, CompileOptions, DeclineReason, Dimension, Fusion, Operands};
use crate::runtime::{CPU_DEVICE, CpuExecutionOptions, CpuExecutor, CpuFeatures, CpuThreading};
use crate::{BuiltinCpuProvider, ErrorKind, F32_DTYPE, IndexSpec, Runtime, RuntimeBuilder, Tensor};

/// Private two-worker executor, caller-only; tests may change its capacity freely.
pub(in crate::plan) fn runtime() -> Runtime {
    runtime_with(CpuThreading::CallerOnly, CpuFeatures::detect())
}

pub(in crate::plan) fn runtime_with(threading: CpuThreading, features: CpuFeatures) -> Runtime {
    builder_with(threading, features)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

pub(in crate::plan) fn builder_with(
    threading: CpuThreading,
    features: CpuFeatures,
) -> RuntimeBuilder {
    let options = CpuExecutionOptions::new()
        .with_max_workers(2)
        .with_threading(threading);
    Runtime::builder()
        .cpu_features(features)
        .cpu_executor(Arc::new(CpuExecutor::try_new(options.clone()).unwrap()))
        .cpu_execution(options)
        .dispatch_trace_limit(256)
}

/// The dtype, layout and device of `tensor` as a fusion input specification.
pub(in crate::plan) fn spec(tensor: &Tensor) -> TensorSpec {
    TensorSpec::new(
        tensor.dtype().identity(),
        tensor.layout().clone(),
        tensor.device().identity(),
    )
}

/// Default executor with `workers` at most, optionally caller-only, and a dispatch trace limit of 128.
pub(in crate::plan) fn traced_runtime(
    features: CpuFeatures,
    workers: u32,
    caller_only: bool,
) -> Runtime {
    let options = CpuExecutionOptions::new().with_max_workers(workers);
    let options = if caller_only {
        options.with_threading(CpuThreading::CallerOnly)
    } else {
        options
    };

    Runtime::builder()
        .cpu_features(features)
        .cpu_execution(options)
        .dispatch_trace_limit(128)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

/// `(x + y) * z` with one runtime label per axis; `z` shares them unless `broadcast`.
pub(in crate::plan) fn add_mul(runtime: &Runtime, rank: usize, escape_sum: bool) -> Fusion {
    let dimensions: Vec<_> = (0..rank)
        .map(|axis| Dimension::Runtime(axis as u32))
        .collect();
    chain_of(runtime, [&dimensions, &dimensions, &dimensions], escape_sum)
}

/// `(x + y) * z` over arbitrary declared dimensions.
pub(in crate::plan) fn chain_of(
    runtime: &Runtime,
    dimensions: [&[Dimension]; 3],
    escape_sum: bool,
) -> Fusion {
    let mut builder = Fusion::builder(runtime);
    let inputs: Vec<_> = dimensions
        .iter()
        .map(|declared| {
            builder
                .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), declared)
                .unwrap()
        })
        .collect();

    let sum = builder.operation(Add, &inputs[..2]).unwrap()[0];
    let product = builder.operation(Mul, &[sum, inputs[2]]).unwrap()[0];

    if escape_sum {
        builder.finish(&[sum, product]).unwrap()
    } else {
        builder.finish(&[product]).unwrap()
    }
}

pub(in crate::plan) fn ramp(shape: &[usize], scale: f32) -> Tensor {
    Tensor::from_iter(
        (0..shape.iter().product::<usize>()).map(|i| i as f32 * scale - 1.0),
        shape,
    )
    .unwrap()
}

#[test]
fn cloned_definition_keeps_identity_bytes_and_ordinary_results() {
    let runtime = runtime();
    runtime.enter(|| {
        let original = add_mul(&runtime, 2, false);
        let clone = original.clone();

        assert_eq!(original.identity(), clone.identity());
        assert_eq!(original.nodes().len(), clone.nodes().len());
        assert_eq!(
            crate::plan::cache::fusion_footprint(&original),
            crate::plan::cache::fusion_footprint(&clone)
        );

        let (x, y, z) = (
            ramp(&[3, 5], 0.25),
            ramp(&[3, 5], -0.5),
            ramp(&[3, 5], 0.125),
        );

        let expected = original.apply(&runtime, &[&x, &y, &z]).unwrap();
        drop(original);
        let again = clone.apply(&runtime, &[&x, &y, &z]).unwrap();

        assert_eq!(
            again[0].to_vec::<f32>().unwrap(),
            expected[0].to_vec::<f32>().unwrap()
        );
    });
}

/// Whether this process may run a two-worker team (a restricted CPU set can forbid it).
pub(in crate::plan) fn teams(runtime: &Runtime) -> bool {
    runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client())
        >= 2
}

pub(in crate::plan) fn ordinary(x: &Tensor, y: &Tensor, z: &Tensor) -> Vec<u32> {
    bits(&x.add(y).unwrap().mul(z).unwrap())
}

fn reversed() -> IndexSpec {
    IndexSpec::Slice {
        start: None,
        end: None,
        step: -1,
    }
}

#[test]
fn fresh_buffers_survive_dropping_the_definition_and_graph() {
    let runtime = runtime();
    runtime.enter(|| {
        let definition = add_mul(&runtime, 2, false);
        let compiled = runtime.compile(&definition, CompileOptions::new()).unwrap();
        drop(definition);

        let mut previous = Vec::new();

        for round in 0..3 {
            let scale = 0.25 + round as f32;
            let (x, y, z) = (
                ramp(&[40, 40], scale),
                ramp(&[40, 40], -0.5),
                ramp(&[40, 40], 0.125),
            );

            let weak = [Rc::downgrade(x.value()), Rc::downgrade(y.value())];
            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            assert!(runtime.same_owner(out[0].value().runtime()));

            let expected = ordinary(&x, &y, &z);
            assert_eq!(bits(&out[0]), expected);
            assert_ne!(expected, previous);
            previous = expected;

            drop((out, x, y));
            assert!(weak.iter().all(|inputs| inputs.upgrade().is_none()));
        }
    });
}

#[test]
fn guarded_sizes_around_class_floors_match_ordinary_bits() {
    let runtime = runtime();
    runtime.enter(|| {
        let definition = add_mul(&runtime, 2, false);
        let compiled = runtime.compile(&definition, CompileOptions::new()).unwrap();
        let floor = compiled.report().unwrap().variants()[0].floor();
        assert_eq!(floor, 1024);

        for (rows, columns) in [
            (1, 1023),
            (1, 1024),
            (1, 1025),
            (2, 1024),
            (3, 683),
            (7, 293),
            (1, 2049),
        ] {
            let shape = [rows, columns];
            let (x, y, z) = (ramp(&shape, 0.25), ramp(&shape, -0.5), ramp(&shape, 0.125));

            let explained = compiled.explain(&[&x, &y, &z]).unwrap();
            let hit = rows * columns >= floor;

            assert_eq!(
                matches!(explained.choice(), Choice::Variant(_)),
                hit,
                "{shape:?}"
            );

            let out = compiled.apply(&[&x, &y, &z]).unwrap();
            assert_eq!(bits(&out[0]), ordinary(&x, &y, &z), "{shape:?}");
        }
    });
}

#[test]
fn broadcast_scalar_and_signed_operands_hit_and_match_bits() {
    let runtime = runtime();
    runtime.enter(|| {
        let plane = [Dimension::Runtime(0), Dimension::Runtime(1)];
        let row = [Dimension::Fixed(1), Dimension::Runtime(1)];
        let dynamic_row = [Dimension::Runtime(2), Dimension::Runtime(1)];

        for z_dims in [&row[..], &dynamic_row[..], &[][..]] {
            let definition = chain_of(&runtime, [&plane, &plane, z_dims], false);
            let compiled = runtime.compile(&definition, CompileOptions::new()).unwrap();

            for (rows, columns) in [(33, 47), (1, 1500), (64, 17)] {
                let shape = [rows, columns];
                let z = match z_dims.len() {
                    0 => Tensor::scalar(1.5f32).unwrap(),
                    _ => ramp(&[1, columns], 0.375),
                };
                let base = ramp(&shape, 0.25);
                let reversed_x = base.index(&[reversed(), reversed()]).unwrap();
                let y = ramp(&shape, -0.5);
                for x in [&base, &reversed_x] {
                    let explained = compiled.explain(&[x, &y, &z]).unwrap();
                    assert!(
                        matches!(explained.choice(), Choice::Variant(_)),
                        "{z_dims:?} {shape:?}"
                    );

                    let gathered = usize::from(!std::ptr::eq(x, &base))
                        + usize::from(z.shape() != shape.as_slice());
                    assert_eq!(
                        explained.operands(),
                        if gathered == 0 {
                            Operands::Packed
                        } else {
                            Operands::Gathered(gathered)
                        }
                    );

                    let out = compiled.apply(&[x, &y, &z]).unwrap();
                    assert_eq!(bits(&out[0]), ordinary(x, &y, &z), "{z_dims:?} {shape:?}");
                }
            }
        }
    });
}

#[test]
fn exact_tiles_preserve_right_aligned_broadcasts() {
    let runtime = runtime();
    runtime.enter(|| {
        let plane = crate::plan::compile::tests::guard::transposed([40, 41], 0.25);
        let row = ramp(&[41], -0.125).index(&[reversed()]).unwrap();
        let mut builder = Fusion::builder(&runtime);
        let left = builder
            .input_dimensions(
                (F32_DTYPE.identity(), CPU_DEVICE),
                &[Dimension::Runtime(0), Dimension::Runtime(1)],
            )
            .unwrap();
        let right = builder
            .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &[Dimension::Runtime(1)])
            .unwrap();
        let sum = builder.operation(Add, &[left, right]).unwrap()[0];
        let output = builder.operation(crate::ops::Square, &[sum]).unwrap()[0];
        let definition = builder.finish(&[output]).unwrap();
        let expected = plane.add(&row).unwrap().square().unwrap();

        for exact in [true, false] {
            let specialization = if exact {
                crate::plan::Specialization::Exact(Box::from([spec(&plane), spec(&row)]))
            } else {
                crate::plan::Specialization::Shape
            };
            let compiled = runtime
                .compile(
                    &definition,
                    CompileOptions::new().specialize(specialization),
                )
                .unwrap();
            let set = compiled.plan.compiled().unwrap();

            assert!(!set.variants.is_empty());
            for variant in &set.variants {
                let tiled = variant.executable.plan.tiled.as_ref().unwrap();

                assert_eq!(tiled.nodes.len(), 2);
                assert_eq!(tiled.walk.is_some(), exact);
                if let Some(walk) = &tiled.walk {
                    assert_eq!(walk.numel, 40 * 41);
                    assert_eq!(walk.strides.len(), 3);
                }
            }

            assert!(matches!(
                compiled.explain(&[&plane, &row]).unwrap().choice(),
                Choice::Variant(_)
            ));

            let actual = compiled.apply(&[&plane, &row]).unwrap().remove(0);

            assert_eq!(actual.shape(), &[40, 41]);
            assert_eq!(bits(&actual), bits(&expected));
        }
    });
}

#[test]
fn zero_input_definitions_and_executables_delegate_without_compiled_state() {
    let runtime = runtime();
    runtime.enter(|| {
        let empty = Fusion::builder(&runtime).finish(&[]).unwrap();
        assert_eq!(
            runtime
                .compile(&empty, CompileOptions::new())
                .err()
                .unwrap()
                .kind(),
            ErrorKind::Execution
        );

        let compiled = runtime
            .compile(&add_mul(&runtime, 2, false), CompileOptions::new())
            .unwrap();

        let (x, y, z) = (
            ramp(&[40, 40], 0.25),
            ramp(&[40, 40], -0.5),
            ramp(&[40, 40], 0.125),
        );

        // `run` on a compiled root is `apply` on the runtime that owns the inputs.
        assert_eq!(
            bits(&compiled.run(&runtime, &[&x, &y, &z]).unwrap()[0]),
            ordinary(&x, &y, &z)
        );

        // A non-compiled executable delegates apply to run and has no report.
        let plain = x.square().unwrap().executable().unwrap();
        assert!(plain.report().is_none());
        assert_eq!(
            plain.explain(&[&x]).err().unwrap().kind(),
            ErrorKind::Catalog
        );

        assert_eq!(
            bits(&plain.apply(&[&x]).unwrap()[0]),
            bits(&x.square().unwrap())
        );
    });
}

#[test]
fn physical_layout_variants_serve_exact_layouts_and_matmul_extents_decline_shape() {
    let runtime = runtime();
    runtime.enter(|| {
        let left = ramp(&[65, 65], 0.125);
        let right = ramp(&[65, 65], -0.25).transpose(0, 1).unwrap();
        let spec = |tensor: &Tensor| {
            crate::operation::TensorSpec::new(
                tensor.dtype().identity(),
                tensor.layout().clone(),
                tensor.device().identity(),
            )
        };

        let mut builder = Fusion::builder(&runtime);
        let (lhs, rhs) = (
            builder.input(spec(&left)).unwrap(),
            builder.input(spec(&right)).unwrap(),
        );
        let squared = builder.operation(crate::ops::Square, &[rhs]).unwrap()[0];
        let multiply = crate::ops::Matmul::new(false, false);
        let first = builder.operation(multiply, &[lhs, squared]).unwrap()[0];
        let second = builder.operation(multiply, &[lhs, squared]).unwrap()[0];
        let output = builder.operation(Add, &[first, second]).unwrap()[0];
        let fusion = builder.finish(&[output]).unwrap();

        let compiled = runtime.compile(&fusion, CompileOptions::new()).unwrap();
        let report = compiled.report().unwrap();

        assert_eq!(report.variants().len(), 1);
        assert_eq!(
            report.variants()[0].producer(),
            crate::plan::Producer::PhysicalLayout
        );

        let expected = fusion.apply_unfused(&runtime, &[&left, &right]).unwrap();
        assert_eq!(
            bits(&compiled.apply(&[&left, &right]).unwrap()[0]),
            bits(&expected[0])
        );

        // A fixed-layout definition rejects any other layout as invalid input.
        let other = ramp(&[65, 65], -0.25);
        assert_eq!(
            compiled.apply(&[&left, &other]).err().unwrap().kind(),
            ErrorKind::Layout
        );

        // Runtime extents never get a physical schedule: matmul is not a broadcast chain.
        let dynamic = [Dimension::Runtime(0), Dimension::Runtime(1)];
        let inner = [Dimension::Runtime(1), Dimension::Runtime(2)];
        let mut builder = Fusion::builder(&runtime);
        let slots: Vec<_> = [&dynamic[..], &inner[..]]
            .iter()
            .map(|declared| {
                builder
                    .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), declared)
                    .unwrap()
            })
            .collect();
        let product = builder
            .operation(crate::ops::Matmul::new(false, false), &slots)
            .unwrap()[0];
        let matmul = builder.finish(&[product]).unwrap();

        let compiled = runtime.compile(&matmul, CompileOptions::new()).unwrap();
        let report = compiled.report().unwrap();

        assert!(report.variants().is_empty());
        assert!(report.declined().iter().any(|record| {
            matches!(
                record.reason(),
                DeclineReason::ShapeProgram | DeclineReason::Ineligible
            )
        }));

        let (lhs, rhs) = (ramp(&[7, 9], 0.25), ramp(&[9, 5], 0.5));
        assert_eq!(
            bits(&compiled.apply(&[&lhs, &rhs]).unwrap()[0]),
            bits(&lhs.matmul(&rhs).unwrap())
        );
    });
}
