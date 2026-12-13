//! Compiled `Fusion` artifacts against the plain Tensor calls they replace, the contracts the
//! `ease_vs_speed` tutorial relies on: metadata-only compile, fresh bindings, guard misses that
//! fall back to the complete definition, an exact serving-shape variant, tracked inputs that
//! train, and identical bits under every CPU grant (caller only, helpers, narrowed workers).
mod support;

use std::sync::Arc;

use train_station::operation::TensorSpec;
use train_station::ops::{Add, Gelu, Mul, Sum};
use train_station::plan::{Choice, CompileOptions, Dimension, Fusion, MissReason, Specialization};
use train_station::runtime::{CPU_DEVICE, CpuExecutionOptions, CpuPreparation, CpuThreading};
use train_station::{
    BackwardOptions, BuiltinCpuProvider, ErrorKind, F32_DTYPE, F64_DTYPE, GeluApproximation,
    Runtime, Tensor,
};
use train_station_examples::data::Stream;

use support::{assert_detected, bits, leaf, tensor};

const PLANE: [Dimension; 2] = [Dimension::Runtime(0), Dimension::Runtime(1)];
const FEATURES: usize = 256;

/// Grants under test: caller only, one helper-capable worker, four workers, and four workers
/// with prepared representations disabled.
fn grants() -> [CpuExecutionOptions; 4] {
    [
        CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly),
        CpuExecutionOptions::new().with_max_workers(1),
        CpuExecutionOptions::new().with_max_workers(4),
        CpuExecutionOptions::new()
            .with_max_workers(4)
            .with_preparation(CpuPreparation::Disabled),
    ]
}

fn runtime(grant: CpuExecutionOptions) -> Runtime {
    Runtime::builder()
        .dispatch_trace_limit(64)
        .cpu_execution(grant)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn add_mul(runtime: &Runtime) -> Fusion {
    let mut builder = Fusion::builder(runtime);
    let representation = (F32_DTYPE.identity(), CPU_DEVICE);
    let slots: Vec<_> = (0..3)
        .map(|_| builder.input_dimensions(representation, &PLANE).unwrap())
        .collect();
    let sum = builder.operation(Add, &slots[..2]).unwrap()[0];
    let product = builder.operation(Mul, &[sum, slots[2]]).unwrap()[0];
    builder.finish(&[product]).unwrap()
}

fn add_gelu(runtime: &Runtime) -> Fusion {
    let mut builder = Fusion::builder(runtime);
    let representation = (F32_DTYPE.identity(), CPU_DEVICE);
    let slots: Vec<_> = (0..2)
        .map(|_| builder.input_dimensions(representation, &PLANE).unwrap())
        .collect();

    let sum = builder.operation(Add, &slots).unwrap()[0];
    let out = builder
        .operation(Gelu::new(GeluApproximation::Tanh), &[sum])
        .unwrap()[0];
    builder.finish(&[out]).unwrap()
}

fn product_sum(runtime: &Runtime, like: &Tensor) -> Fusion {
    let mut builder = Fusion::builder(runtime);
    let spec = TensorSpec::new(F32_DTYPE.identity(), like.layout().clone(), CPU_DEVICE);
    let slots = [
        builder.input(spec.clone()).unwrap(),
        builder.input(spec).unwrap(),
    ];
    let product = builder.operation(Mul, &slots).unwrap()[0];
    let total = builder.operation(Sum, &[product]).unwrap()[0];
    builder.finish(&[total]).unwrap()
}

fn composed(x: &Tensor, y: &Tensor, z: &Tensor) -> Tensor {
    x.add(y).unwrap().mul(z).unwrap()
}

fn ordinary(x: &Tensor, y: &Tensor, z: &Tensor) -> Vec<u32> {
    bits(&composed(x, y, z))
}

fn inputs(stream: &mut Stream, batch_size: usize) -> [Tensor; 3] {
    let shape = [batch_size, FEATURES];
    [(); 3].map(|()| stream.normal(&shape, 1.0).unwrap())
}

fn seeded(seed: Tensor) -> BackwardOptions {
    BackwardOptions::new().with_seed(seed).with_retain(false)
}

#[test]
fn compile_is_metadata_only_cached_and_every_call_equals_the_ordinary_composition() {
    let runtime = runtime(CpuExecutionOptions::new());
    runtime.enter(|| {
        let live = runtime.memory_stats().requested_live_bytes();
        runtime.clear_selected_paths();

        let executable = runtime
            .compile(&add_mul(&runtime), CompileOptions::new())
            .unwrap();

        assert_eq!(runtime.memory_stats().requested_live_bytes(), live);
        assert!(runtime.selected_paths().is_empty(), "no kernel ran");
        assert_eq!(runtime.plan_cache_stats().entries, 1);

        let again = runtime
            .compile(&add_mul(&runtime), CompileOptions::new())
            .unwrap();
        assert!(Arc::ptr_eq(&executable, &again));

        for (round, shape) in [[40usize, 40], [33, 65], [64, 20]].iter().enumerate() {
            let seed = 10 * round as u64;
            let (x, y, z) = (
                tensor(shape, seed + 1),
                tensor(shape, seed + 2),
                tensor(shape, seed + 3),
            );
            let out = executable.apply(&[&x, &y, &z]).unwrap();
            assert_eq!(bits(&out[0]), ordinary(&x, &y, &z), "{shape:?}");
        }

        // A transposed view is read in place with the same bits.
        let (x, y, z) = (
            tensor(&[40, 40], 1),
            tensor(&[40, 40], 2),
            tensor(&[40, 40], 3),
        );
        let view = x.transpose(0, 1).unwrap();
        let out = executable.apply(&[&view, &y, &z]).unwrap();
        assert_eq!(bits(&out[0]), ordinary(&view, &y, &z));
        assert!(matches!(
            executable.explain(&[&view, &y, &z]).unwrap().choice(),
            Choice::Variant(_)
        ));
    });
}

#[test]
fn guard_misses_run_the_whole_definition_and_invalid_calls_are_refused() {
    let runtime = runtime(CpuExecutionOptions::new());
    runtime.enter(|| {
        let executable = runtime
            .compile(&add_mul(&runtime), CompileOptions::new())
            .unwrap();

        for (shape, reason) in [
            ([8usize, 8], MissReason::BelowMinimum),
            ([0, 7], MissReason::Empty),
        ] {
            let (x, y, z) = (tensor(&shape, 1), tensor(&shape, 2), tensor(&shape, 3));
            let explanation = executable.explain(&[&x, &y, &z]).unwrap();
            assert_eq!(explanation.choice(), Choice::Fallback);
            assert_eq!(explanation.miss(), Some(reason));
            let out = executable.apply(&[&x, &y, &z]).unwrap();
            assert_eq!(bits(&out[0]), ordinary(&x, &y, &z));
        }

        let (x, y, z) = (tensor(&[8, 8], 1), tensor(&[8, 8], 2), tensor(&[8, 8], 3));
        let wide_operands: Vec<Tensor> = [&x, &y, &z]
            .iter()
            .map(|operand| operand.cast(&F64_DTYPE).unwrap())
            .collect();

        let refusal = executable
            .apply(&[&wide_operands[0], &wide_operands[1], &wide_operands[2]])
            .map(drop)
            .expect_err("an F64 call is refused");

        assert_eq!(refusal.kind(), ErrorKind::Catalog);
    });
}

#[test]
fn tracked_inputs_use_the_derivative_schedule_or_expand_and_never_detach() {
    let runtime = runtime(CpuExecutionOptions::new());
    runtime.enter(|| {
        let x = tensor(&[4096], 1).detach().requires_grad(true).unwrap();
        let y = tensor(&[4096], 2).detach().requires_grad(true).unwrap();

        let executable = runtime
            .compile(&product_sum(&runtime, &x), CompileOptions::new())
            .unwrap();

        assert_eq!(
            executable.explain(&[&x, &y]).unwrap().choice(),
            Choice::Training
        );

        let out = executable.apply(&[&x, &y]).unwrap();
        out[0].backward().unwrap();

        let (own_x, own_y) = (
            x.detach().requires_grad(true).unwrap(),
            y.detach().requires_grad(true).unwrap(),
        );
        let reference = own_x.mul(&own_y).unwrap().sum().unwrap();
        reference.backward().unwrap();

        assert_eq!(bits(&out[0]), bits(&reference));
        assert_eq!(bits(&x.grad().unwrap()), bits(&own_x.grad().unwrap()));
        assert_eq!(bits(&y.grad().unwrap()), bits(&own_y.grad().unwrap()));

        let gelu = runtime
            .compile(&add_gelu(&runtime), CompileOptions::new())
            .unwrap();

        let (leaf, other) = (
            tensor(&[40, 40], 3).detach().requires_grad(true).unwrap(),
            tensor(&[40, 40], 4),
        );

        assert_eq!(
            gelu.explain(&[&leaf, &other]).unwrap().choice(),
            Choice::TrackedExpansion
        );

        let tracked = gelu.apply(&[&leaf, &other]).unwrap();
        tracked[0].sum().unwrap().backward().unwrap();

        let own = leaf.detach().requires_grad(true).unwrap();
        let expected = own
            .add(&other)
            .unwrap()
            .gelu(GeluApproximation::Tanh)
            .unwrap();
        expected.sum().unwrap().backward().unwrap();

        assert_eq!(bits(&tracked[0]), bits(&expected));
        assert_eq!(bits(&leaf.grad().unwrap()), bits(&own.grad().unwrap()));

        // The check that a result stays differentiable rejects a silently detached one.
        let differentiable = |out: &Tensor| out.sum().unwrap().backward().is_ok();
        let silently_detached = tracked[0].detach();
        assert_detected(
            "a compiled path that detaches its tracked inputs",
            (
                differentiable(&gelu.apply(&[&leaf, &other]).unwrap()[0]),
                differentiable(&silently_detached),
            ),
        );
    });
}

#[test]
fn exact_variant_serves_its_shape_and_every_other_batch_size_falls_back_with_the_same_bits() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let mut builder = Fusion::builder(&runtime);
        let plane = [Dimension::Runtime(0), Dimension::Fixed(FEATURES)];
        let slots = [(); 3].map(|()| {
            builder
                .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &plane)
                .unwrap()
        });
        let sum = builder.operation_single(Add, &slots[..2]).unwrap();
        let gated = builder.operation_single(Mul, &[sum, slots[2]]).unwrap();
        let fusion = builder.finish(&[gated]).unwrap();

        let mut stream = Stream::new(5);
        let layouts: Box<[TensorSpec]> = inputs(&mut stream, 32)
            .iter()
            .map(|tensor| {
                TensorSpec::new(F32_DTYPE.identity(), tensor.layout().clone(), CPU_DEVICE)
            })
            .collect();
        let executable = runtime
            .compile(
                &fusion,
                CompileOptions::new().specialize(Specialization::Exact(layouts)),
            )
            .unwrap();

        for batch_size in [32, 5, 33] {
            let [activations, residual, gate] = inputs(&mut stream, batch_size);
            let operands = [&activations, &residual, &gate];
            let explanation = executable.explain(&operands).unwrap();

            if batch_size == 32 {
                assert!(matches!(explanation.choice(), Choice::Variant(_)));
            } else {
                assert_eq!(explanation.choice(), Choice::Fallback);
                assert_eq!(explanation.miss(), Some(MissReason::Layout));
            }

            let compiled = executable.apply(&operands).unwrap();
            let eager = activations.add(&residual).unwrap().mul(&gate).unwrap();
            assert_eq!(bits(&compiled[0]), bits(&eager));
        }
    });
}

#[test]
fn tiny_changing_and_fixed_shapes_match_the_composition_under_every_grant() {
    let mut reference: Vec<Vec<u32>> = Vec::new();

    for (index, grant) in grants().into_iter().enumerate() {
        let runtime = runtime(grant);
        runtime.enter(|| {
            let dynamic = runtime
                .compile(&add_mul(&runtime), CompileOptions::new())
                .unwrap();

            let mut observed = Vec::new();
            for (round, shape) in [[8usize, 8], [40, 40], [33, 65], [64, 20], [0, 7]]
                .iter()
                .enumerate()
            {
                let seed = 10 * round as u64;
                let (x, y, z) = (
                    tensor(shape, seed + 1),
                    tensor(shape, seed + 2),
                    tensor(shape, seed + 3),
                );

                let out = dynamic.apply(&[&x, &y, &z]).unwrap();
                assert_eq!(bits(&out[0]), bits(&composed(&x, &y, &z)), "{shape:?}");

                let explanation = dynamic.explain(&[&x, &y, &z]).unwrap();
                if shape[0] * shape[1] == 0 {
                    assert_eq!(explanation.miss(), Some(MissReason::Empty));
                } else if shape[0] * shape[1] < 1024 {
                    assert_eq!(explanation.choice(), Choice::Fallback);
                    assert_eq!(explanation.miss(), Some(MissReason::BelowMinimum));
                }

                observed.push(bits(&out[0]));
            }

            // A fixed-shape artifact serves exactly its declared layout and refuses another.
            let (x, y) = (tensor(&[64, 64], 31), tensor(&[64, 64], 32));
            let fixed = runtime
                .compile(&product_sum(&runtime, &x), CompileOptions::new())
                .unwrap();
            let total = fixed.apply(&[&x, &y]).unwrap();
            assert_eq!(bits(&total[0]), bits(&x.mul(&y).unwrap().sum().unwrap()));
            observed.push(bits(&total[0]));
            let (small_x, small_y) = (tensor(&[8, 8], 33), tensor(&[8, 8], 34));
            let refusal = fixed
                .apply(&[&small_x, &small_y])
                .map(drop)
                .expect_err("a different layout is not the fixed artifact's");
            assert_eq!(refusal.kind(), ErrorKind::Layout);

            // Configuration invariance: every grant reproduces the first grant's bits.
            if index == 0 {
                reference = observed;
            } else {
                assert_eq!(observed, reference, "grant {index}");
            }
        });
    }
}

#[test]
fn signed_seeded_gradients_equal_the_composition_and_every_grant() {
    let mut reference: Vec<Vec<u32>> = Vec::new();
    for (index, grant) in grants().into_iter().enumerate() {
        let runtime = runtime(grant);
        runtime.enter(|| {
            let dynamic = runtime
                .compile(&add_mul(&runtime), CompileOptions::new())
                .unwrap();

            let (x, y, z) = (leaf(&[40, 40], 1), leaf(&[40, 40], 2), tensor(&[40, 40], 3));
            let (own_x, own_y) = (leaf(&[40, 40], 1), leaf(&[40, 40], 2));
            let signs = tensor(&[40, 40], 9);

            let out = dynamic.apply(&[&x, &y, &z]).unwrap();
            out[0].backward_with(seeded(signs.clone())).unwrap();
            composed(&own_x, &own_y, &z)
                .backward_with(seeded(signs))
                .unwrap();

            assert_eq!(bits(&x.grad().unwrap()), bits(&own_x.grad().unwrap()));
            assert_eq!(bits(&y.grad().unwrap()), bits(&own_y.grad().unwrap()));

            // The derivative schedule of a reduction carries a signed scalar seed.
            let (left, right) = (leaf(&[4096], 4), leaf(&[4096], 5));
            let (own_left, own_right) = (leaf(&[4096], 4), leaf(&[4096], 5));

            let fixed = runtime
                .compile(&product_sum(&runtime, &left), CompileOptions::new())
                .unwrap();

            assert_eq!(
                fixed.explain(&[&left, &right]).unwrap().choice(),
                Choice::Training
            );

            let negative = Tensor::scalar(-1.5f32).unwrap();
            fixed.apply(&[&left, &right]).unwrap()[0]
                .backward_with(seeded(negative.clone()))
                .unwrap();
            own_left
                .mul(&own_right)
                .unwrap()
                .sum()
                .unwrap()
                .backward_with(seeded(negative))
                .unwrap();

            assert_eq!(bits(&left.grad().unwrap()), bits(&own_left.grad().unwrap()));
            assert_eq!(
                bits(&right.grad().unwrap()),
                bits(&own_right.grad().unwrap())
            );

            let observed = vec![
                bits(&x.grad().unwrap()),
                bits(&y.grad().unwrap()),
                bits(&left.grad().unwrap()),
                bits(&right.grad().unwrap()),
            ];

            if index == 0 {
                reference = observed;
            } else {
                assert_eq!(observed, reference, "grant {index}");
            }
        });
    }
}
