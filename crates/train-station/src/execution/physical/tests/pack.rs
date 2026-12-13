//! Preflight workspace, retention, mutation and seeded-gradient regressions.
use crate::operation::TensorSpec;

/// Side of the square operands of the disjoint-pack fixture.
const SIDE: usize = 65;
/// Payload of one packed 65 x 65 right operand, including row padding.
const PACK_BYTES: usize = SIDE * 320;
/// A backing limit no fixture reaches.
const UNBOUNDED: usize = 1 << 30;

/// Left operand values; products with [`weights`] and every partial sum are exact in F32.
fn activations() -> Vec<f32> {
    (0..SIDE * SIDE)
        .map(|i| ((i * 5 + 3) % 11) as f32 * 0.125 - 0.5)
        .collect()
}

/// Row-major values of the base that a test transposes into a right operand.
fn weights(salt: usize) -> Vec<f32> {
    (0..SIDE * SIDE)
        .map(|i| ((i * 7 + salt) % 13) as f32 * 0.25 - 0.75)
        .collect()
}

/// `2 x (y + z)` for bases `y` and `z`: the four-matmul fixture's exact output.
fn disjoint_expected(x: &[f32], (y, z): (&[f32], &[f32])) -> Vec<f32> {
    let mut output = vec![0.0f32; SIDE * SIDE];
    for row in 0..SIDE {
        for column in 0..SIDE {
            let mut sum = 0.0f32;
            for k in 0..SIDE {
                sum += x[row * SIDE + k] * (y[column * SIDE + k] + z[column * SIDE + k]);
            }
            output[row * SIDE + column] = 2.0 * sum;
        }
    }

    output
}

fn disjoint_runtime(policy: (usize, usize), backing: usize) -> crate::Runtime {
    crate::Runtime::builder()
        .memory_policy(crate::memory::MemoryPolicy::bounded(backing, 0).unwrap())
        .packed_cache_limits(policy.0, policy.1)
        .cpu_execution(
            crate::runtime::CpuExecutionOptions::new()
                .with_threading(crate::runtime::CpuThreading::CallerOnly),
        )
        .tuning(
            crate::runtime::TuningPolicy::DEFAULT.with_mode(crate::runtime::TuningMode::Disabled),
        )
        .dispatch_trace_limit(64)
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

/// A right operand: the transpose of a row-major base.
fn right_operand(base: &[f32]) -> crate::Tensor {
    let tensor = crate::Tensor::from_iter(base.iter().copied(), &[SIDE, SIDE])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    tensor.eval().unwrap();

    tensor
}

/// `(x.y + x.y) + (x.z + x.z)`: `y` is read by nodes 0 and 1 and `z` by nodes 3 and 4,
/// so their packs have disjoint intervals.
fn disjoint_pair(runtime: &crate::Runtime, operands: [&crate::Tensor; 3]) -> crate::plan::Fusion {
    use crate::ops::{Add, Matmul};

    let spec = |tensor: &crate::Tensor| {
        TensorSpec::new(
            tensor.dtype().identity(),
            tensor.layout().clone(),
            tensor.device().identity(),
        )
    };

    let mut builder = crate::plan::Fusion::builder(runtime);
    let x = builder.input(spec(operands[0])).unwrap();
    let y = builder.input(spec(operands[1])).unwrap();
    let z = builder.input(spec(operands[2])).unwrap();
    let first = builder
        .operation(Matmul::new(false, false), &[x, y])
        .unwrap()[0];
    let second = builder
        .operation(Matmul::new(false, false), &[x, y])
        .unwrap()[0];
    let first_pair = builder.operation(Add, &[first, second]).unwrap()[0];
    let third = builder
        .operation(Matmul::new(false, false), &[x, z])
        .unwrap()[0];
    let fourth = builder
        .operation(Matmul::new(false, false), &[x, z])
        .unwrap()[0];
    let second_pair = builder.operation(Add, &[third, fourth]).unwrap()[0];
    let output = builder.operation(Add, &[first_pair, second_pair]).unwrap()[0];

    builder.finish(&[output]).unwrap()
}

/// What one `apply` of the disjoint-pack fixture did.
struct Call {
    /// Packs written this call.
    packs: usize,
    /// Every physical path record; zero means the call completed from the source.
    physical: usize,
    stats: crate::memory::PackedCacheStats,
}

/// Two applies of the fixture under one cache policy and backing limit, with the
/// lifetime peak charged backing. Each result is checked against exact arithmetic.
fn run_disjoint(policy: (usize, usize), backing: usize) -> (Vec<Call>, usize) {
    let runtime = disjoint_runtime(policy, backing);
    let mut calls = Vec::new();

    runtime.enter(|| {
        let (x, y, z) = (activations(), weights(1), weights(2));
        let left = crate::Tensor::from_iter(x.iter().copied(), &[SIDE, SIDE]).unwrap();
        left.eval().unwrap();
        let (first, second) = (right_operand(&y), right_operand(&z));
        let fusion = disjoint_pair(&runtime, [&left, &first, &second]);
        let expected = disjoint_expected(&x, (&y, &z));

        for _ in 0..2 {
            runtime.clear_selected_paths();
            let actual = fusion
                .apply(&runtime, &[&left, &first, &second])
                .unwrap()
                .remove(0)
                .to_vec::<f32>()
                .unwrap();

            assert_eq!(actual, expected);
            let paths = runtime.selected_paths();
            calls.push(Call {
                packs: paths
                    .iter()
                    .filter(|path| path.name == "physical_pack")
                    .count(),
                physical: paths
                    .iter()
                    .filter(|path| path.name.starts_with("physical_"))
                    .count(),
                stats: runtime.packed_cache_stats(),
            });
        }
    });

    let peak = runtime.memory_diagnostics().peak_charged;

    (calls, peak)
}

#[test]
fn two_disjoint_nonretained_packs_share_one_preflight_workspace_under_every_policy() {
    // Packed matrix-product schedules need AVX2 and FMA; ARM64 hosts have none to prepare for.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    let disabled = run_disjoint((0, 0), UNBOUNDED);

    // Enabled, but one pack alone exceeds the byte limit: never retainable.
    let oversized = run_disjoint((8, 4096), UNBOUNDED);
    let padded = run_disjoint((8, PACK_BYTES), UNBOUNDED);

    for (calls, _) in [&disabled, &oversized, &padded] {
        for (index, call) in calls.iter().enumerate() {
            assert_eq!(call.packs, 2, "nothing is retained, so every call packs");
            assert_eq!(call.stats.entries, 0);
            assert_eq!(call.stats.hits, 0);
            assert_eq!(call.stats.evictions, 0);
            assert_eq!(
                call.stats.packed_bytes,
                ((index + 1) * 2 * PACK_BYTES) as u64
            );
        }
    }
    assert_eq!(
        disabled.1, oversized.1,
        "both policies hold one shared workspace at preflight"
    );

    assert_eq!(disabled.1, padded.1, "class padding is not retainable");

    // Retainable packs keep their own blocks: the preflight peak holds both.
    let one_entry = run_disjoint((1, 32 << 20), UNBOUNDED);
    let resident = run_disjoint((8, 32 << 20), UNBOUNDED);
    for (_, peak) in [&one_entry, &resident] {
        assert!(
            *peak >= disabled.1 + PACK_BYTES,
            "two retainable packs hold {peak}; one shared workspace holds {}",
            disabled.1
        );
    }

    // Cold to warm: both packs are retained and the second call only reads them.
    let (calls, _) = &resident;
    assert_eq!((calls[0].packs, calls[0].stats.entries), (2, 2));
    assert_eq!(calls[1].packs, 0);
    assert!(calls[1].physical > 0, "the warm call stays physical");
    assert_eq!(calls[1].stats.hits, calls[0].stats.hits + 2);
    assert_eq!(calls[1].stats.packed_bytes, calls[0].stats.packed_bytes);
    assert_eq!(calls[1].stats.evictions, 0);

    // One entry: the second retained pack evicts the first, so exactly one pack stays
    // resident and each later call repacks the other and evicts the resident one.
    let (calls, _) = &one_entry;
    assert_eq!((calls[0].packs, calls[0].stats.entries), (2, 1));
    assert_eq!(calls[0].stats.evictions, 1);
    assert_eq!((calls[1].packs, calls[1].stats.entries), (1, 1));
    assert_eq!(calls[1].stats.hits, calls[0].stats.hits + 1);
    assert_eq!(calls[1].stats.evictions, 2);
    assert_eq!(calls[1].stats.packed_bytes, (3 * PACK_BYTES) as u64);
    let charge = resident.0[0].stats.cache_bytes / 2;
    assert!(charge >= PACK_BYTES);

    for call in calls {
        assert_eq!(call.stats.cache_bytes, charge);
        assert_eq!(call.stats.idle_bytes, charge);
        assert_eq!(call.stats.borrowed_bytes, 0);
    }
}

/// Large packed operands dominate the source kernel's separate panel scratch,
/// so the source alternative fits below the two-pack physical preflight peak.
fn run_prelaunch(policy: (usize, usize), backing: usize) -> (Vec<Call>, usize) {
    let runtime = disjoint_runtime(policy, backing);
    let mut calls = Vec::new();

    runtime.enter(|| {
        let depth = 8193;
        let rows = 16;
        let left = crate::Tensor::full(&[rows, depth], 0.25f32).unwrap();

        let right = |value| {
            crate::Tensor::full(&[SIDE, depth], value)
                .unwrap()
                .transpose(0, 1)
                .unwrap()
        };
        let first = right(0.5f32);
        let second = right(0.75f32);

        for input in [&left, &first, &second] {
            input.eval().unwrap();
        }

        let fusion = disjoint_pair(&runtime, [&left, &first, &second]);

        for _ in 0..2 {
            runtime.clear_selected_paths();
            let actual = fusion
                .apply(&runtime, &[&left, &first, &second])
                .unwrap()
                .remove(0)
                .to_vec::<f32>()
                .unwrap();

            assert_eq!(actual, vec![depth as f32 * 0.625; rows * SIDE]);
            let paths = runtime.selected_paths();
            calls.push(Call {
                packs: paths
                    .iter()
                    .filter(|path| path.name == "physical_pack")
                    .count(),
                physical: paths
                    .iter()
                    .filter(|path| path.name.starts_with("physical_"))
                    .count(),
                stats: runtime.packed_cache_stats(),
            });
        }
    });

    let peak = runtime.memory_diagnostics().peak_charged;

    (calls, peak)
}

#[test]
fn prelaunch_budget_admits_the_shared_workspace_but_not_two_retainable_packs() {
    // Packed matrix-product schedules need AVX2 and FMA; ARM64 hosts have none to prepare for.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    let (cold, budget) = run_prelaunch((0, 0), UNBOUNDED);
    assert!(cold.iter().all(|call| call.packs == 2));

    for policy in [(0, 0), (8, 4096), (8, 8193 * 320)] {
        let (calls, peak) = run_prelaunch(policy, budget);
        assert!(peak <= budget);

        for call in &calls {
            assert_eq!(call.packs, 2, "the shared workspace fits the budget");
            assert_eq!(call.stats.entries, 0);
        }
    }

    // Binding two retainable packs fails before numeric work, then the complete
    // source alternative fits. No physical preparation or retention is published.
    let (calls, peak) = run_prelaunch((1, 32 << 20), budget);
    assert!(peak <= budget);

    for call in &calls {
        assert_eq!((call.physical, call.packs), (0, 0), "source fallback");
        assert_eq!(call.stats.entries, 0);
        assert_eq!(call.stats.packed_bytes, 0);
    }
}

#[test]
fn nonretained_packs_keep_seeded_gradients_and_follow_mutation() {
    for policy in [(0, 0), (8, 4096), (1, 32 << 20), (8, 32 << 20)] {
        let runtime = disjoint_runtime(policy, UNBOUNDED);
        runtime.enter(|| {
            let (x, y, z) = (activations(), weights(1), weights(2));
            let left = crate::Tensor::from_iter(x.iter().copied(), &[SIDE, SIDE])
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let (first, second) = (right_operand(&y), right_operand(&z));
            let fusion = disjoint_pair(&runtime, [&left, &first, &second]);

            for _ in 0..2 {
                let output = fusion
                    .apply(&runtime, &[&left, &first, &second])
                    .unwrap()
                    .remove(0);

                assert_eq!(
                    output.to_vec::<f32>().unwrap(),
                    disjoint_expected(&x, (&y, &z))
                );

                output
                    .backward_with(crate::BackwardOptions {
                        seed: Some(crate::Tensor::ones(&[SIDE, SIDE]).unwrap()),
                        retain: false,
                    })
                    .unwrap();

                // d(sum)/dx[i][k] = 2 * sum_j (y + z)[j][k], the same for every row.
                let gradient = left.grad().unwrap().to_vec::<f32>().unwrap();
                for row in 0..SIDE {
                    for k in 0..SIDE {
                        let column: f32 =
                            (0..SIDE).map(|j| y[j * SIDE + k] + z[j * SIDE + k]).sum();
                        assert_eq!(gradient[row * SIDE + k], 2.0 * column);
                    }
                }

                left.zero_grad().unwrap();
            }
        });

        let runtime = disjoint_runtime(policy, UNBOUNDED);
        runtime.enter(|| {
            let _guard = crate::no_grad();
            let (x, y, z) = (activations(), weights(1), weights(2));
            let left = crate::Tensor::from_iter(x.iter().copied(), &[SIDE, SIDE]).unwrap();
            let mut first = right_operand(&y);
            let second = right_operand(&z);
            let fusion = disjoint_pair(&runtime, [&left, &first, &second]);

            for _ in 0..2 {
                let actual = fusion
                    .apply(&runtime, &[&left, &first, &second])
                    .unwrap()
                    .remove(0)
                    .to_vec::<f32>()
                    .unwrap();
                assert_eq!(actual, disjoint_expected(&x, (&y, &z)));
            }

            // A new snapshot of the first operand: no earlier pack may serve it.
            let old = std::rc::Rc::downgrade(first.value());
            first = first.contiguous().unwrap();
            first
                .host_write::<f32, _>(|values| values.fill(0.5))
                .unwrap();
            first = first.transpose(0, 1).unwrap();
            let mutated = vec![0.5f32; SIDE * SIDE];

            let actual = fusion
                .apply(&runtime, &[&left, &first, &second])
                .unwrap()
                .remove(0)
                .to_vec::<f32>()
                .unwrap();

            assert_eq!(actual, disjoint_expected(&x, (&mutated, &z)));
            assert!(old.upgrade().is_none());
            assert_eq!(runtime.packed_cache_stats().borrowed_bytes, 0);
        });
    }
}

#[test]
fn an_alias_reader_keeps_its_pack_live_across_another_packs_interval() {
    // Packed matrix-product schedules need AVX2 and FMA; ARM64 hosts have none to prepare for.
    if !crate::ops::shared::simd::Isa::Avx2.host_available() {
        return;
    }
    use crate::ops::{Add, Matmul};

    for whole in [false, true] {
        for policy in [(0, 0), (8, 4096), (1, 32 << 20), (8, 32 << 20)] {
            let runtime = disjoint_runtime(policy, UNBOUNDED);

            let run = || {
                runtime.enter(|| {
                    let left = crate::Tensor::ones(&[SIDE, SIDE]).unwrap();
                    let first = right_operand(&vec![2.0; SIDE * SIDE]);
                    let second = right_operand(&vec![3.0; SIDE * SIDE]);
                    left.eval().unwrap();

                    let spec = |tensor: &crate::Tensor| {
                        TensorSpec::new(
                            tensor.dtype().identity(),
                            tensor.layout().clone(),
                            tensor.device().identity(),
                        )
                    };

                    let mut builder = crate::plan::Fusion::builder(&runtime);
                    let x = builder.input(spec(&left)).unwrap();
                    let y = builder.input(spec(&first)).unwrap();
                    let z = builder.input(spec(&second)).unwrap();
                    let alias = builder.input(spec(&first)).unwrap();

                    let products: Vec<_> = [y, y, z, z, alias, alias]
                        .into_iter()
                        .map(|rhs| {
                            builder
                                .operation(Matmul::new(false, false), &[x, rhs])
                                .unwrap()[0]
                        })
                        .collect();
                    let mut output = products[0];
                    for product in &products[1..] {
                        output = builder.operation(Add, &[output, *product]).unwrap()[0];
                    }

                    let fusion = builder.finish(&[output]).unwrap();

                    for iteration in 0..2 {
                        runtime.clear_selected_paths();
                        let actual = fusion
                            .apply(&runtime, &[&left, &first, &second, &first])
                            .unwrap()
                            .remove(0)
                            .to_vec::<f32>()
                            .unwrap();

                        assert_eq!(actual, vec![14.0 * SIDE as f32; SIDE * SIDE]);

                        let packs = runtime
                            .selected_paths()
                            .iter()
                            .filter(|path| path.name == "physical_pack")
                            .count();

                        let expected = if iteration == 0 || policy.0 == 0 || policy.1 < PACK_BYTES {
                            2
                        } else {
                            usize::from(policy.0 == 1)
                        };

                        assert_eq!(packs, expected, "policy={policy:?}, whole={whole}");
                    }
                })
            };

            if whole {
                crate::plan::scratch::whole(run);
            } else {
                run();
            }
        }
    }
}
