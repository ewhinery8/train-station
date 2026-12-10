//! Random-operation aliasing, exact partitioned teams and virtual-memory public storage.
use super::*;

#[test]
fn random_operations_and_one_bit_parameter_differences_never_alias_in_one_runtime() {
    // Operation keys are not public. Every random constructor below is evaluated in one
    // runtime (so a shared plan cache could alias them) and must equal its own result from a
    // fresh runtime: uniform against normal at one key and shape, randint against randperm,
    // seed/counter/location/scale bits, signed zeros, and equal-count shapes.
    let key = |seed: u64, counter: u64| GeneratorState::new(seed).with_counter(counter);
    let dist = |loc: f32, scale: f32| Distribution::new(f64::from(loc), f64::from(scale));
    let floats: Vec<(&str, Vec<usize>, GeneratorState, Distribution)> = vec![
        ("base", vec![6], KEY, dist(0.0, 1.0)),
        (
            "seed bit",
            vec![6],
            key(KEY.seed() ^ 1, KEY.counter()),
            dist(0.0, 1.0),
        ),
        (
            "counter bit",
            vec![6],
            key(KEY.seed(), KEY.counter() ^ 1),
            dist(0.0, 1.0),
        ),
        ("loc bit", vec![6], KEY, dist(f32::from_bits(1), 1.0)),
        (
            "scale bit",
            vec![6],
            KEY,
            dist(0.0, f32::from_bits(1.0f32.to_bits() + 1)),
        ),
        ("zero scale +0 loc", vec![6], KEY, dist(0.0, 0.0)),
        ("zero scale -0 loc", vec![6], KEY, dist(-0.0, 0.0)),
        ("negative zero scale -0 loc", vec![6], KEY, dist(-0.0, -0.0)),
        ("shape 2x3", vec![2, 3], KEY, dist(0.0, 1.0)),
        ("shape 3x2", vec![3, 2], KEY, dist(0.0, 1.0)),
    ];
    let integers: Vec<(Vec<usize>, GeneratorState, IntegerRange)> = vec![
        (vec![6], KEY, IntegerRange::new(0, 1 << 40)),
        (vec![6], KEY, IntegerRange::new(1, 1 << 40)),
        (vec![6], KEY, IntegerRange::new(0, (1 << 40) + 1)),
        (
            vec![6],
            key(KEY.seed() ^ 1, KEY.counter()),
            IntegerRange::new(0, 1 << 40),
        ),
        (
            vec![6],
            key(KEY.seed(), KEY.counter() ^ 1),
            IntegerRange::new(0, 1 << 40),
        ),
    ];
    let permutations = [
        (6, KEY),
        (6, key(KEY.seed() ^ 1, KEY.counter())),
        (6, key(KEY.seed(), KEY.counter() ^ 1)),
        (7, KEY),
    ];

    let float_bits = |tensor: &Tensor| -> Vec<u32> {
        tensor
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect()
    };
    let int_values = |tensor: &Tensor| -> Vec<i64> { tensor.to_vec::<i64>().unwrap() };

    // Build everything first, then read, so all plans coexist in the one runtime.
    let together = runtime(1).enter(|| {
        let uniform: Vec<Tensor> = floats
            .iter()
            .map(|(_, shape, key, params)| Tensor::uniform(shape, *key, *params).unwrap())
            .collect();
        let normal: Vec<Tensor> = floats
            .iter()
            .map(|(_, shape, key, params)| Tensor::normal(shape, *key, *params).unwrap())
            .collect();
        let randint: Vec<Tensor> = integers
            .iter()
            .map(|(shape, key, range)| Tensor::randint(shape, *key, *range).unwrap())
            .collect();
        let randperm: Vec<Tensor> = permutations
            .iter()
            .map(|&(n, key)| Tensor::randperm(n, key).unwrap())
            .collect();
        (
            uniform.iter().map(float_bits).collect::<Vec<_>>(),
            normal.iter().map(float_bits).collect::<Vec<_>>(),
            randint.iter().map(int_values).collect::<Vec<_>>(),
            randperm.iter().map(int_values).collect::<Vec<_>>(),
        )
    });

    // Reference: each constructor alone in its own fresh runtime.
    for (index, (name, shape, key, params)) in floats.iter().enumerate() {
        let uniform = runtime(1)
            .enter(|| Tensor::uniform(shape, *key, *params))
            .unwrap();
        assert_eq!(together.0[index], float_bits(&uniform), "uniform {name}");
        let normal = runtime(1)
            .enter(|| Tensor::normal(shape, *key, *params))
            .unwrap();
        assert_eq!(together.1[index], float_bits(&normal), "normal {name}");
    }

    for (index, (shape, key, range)) in integers.iter().enumerate() {
        let alone = runtime(1)
            .enter(|| Tensor::randint(shape, *key, *range))
            .unwrap();
        assert_eq!(together.2[index], int_values(&alone), "randint {index}");
    }

    for (index, &(n, key)) in permutations.iter().enumerate() {
        let alone = runtime(1).enter(|| Tensor::randperm(n, key)).unwrap();
        assert_eq!(together.3[index], int_values(&alone), "randperm {index}");
    }

    // The inputs differ, so the streams must differ; zero-scale draws keep the sign of loc.
    let (positive, negative) = (0.0f32.to_bits(), (-0.0f32).to_bits());
    assert_ne!(together.0[0], together.1[0]);
    assert_eq!(together.0[5], vec![positive; 6]);
    assert_eq!(together.0[6], vec![negative; 6]);
    assert_eq!(together.1[6], vec![negative; 6]);
    assert_eq!(together.1[7], vec![negative; 6]);
    assert_eq!(together.0[8], together.0[9]);
    for later in 1..integers.len() {
        assert_ne!(together.2[0], together.2[later], "randint {later}");
    }
    assert_ne!(together.3[0], together.3[1]);
    assert_ne!(together.3[0], together.3[2]);
}

#[test]
fn every_partitioned_constructor_forces_exact_teams() {
    for operation in ["uniform", "normal", "randint", "arange", "linspace"] {
        let build = || match operation {
            "uniform" => Tensor::uniform(&[66049], KEY, UNIT),
            "normal" => Tensor::normal(&[66049], KEY, UNIT),
            "randint" => Tensor::randint(&[66049], KEY, IntegerRange::new(-7, 6)),
            "arange" => Tensor::arange(Arange::new(0i64, 66049, 1)),
            _ => Tensor::linspace(-1.0, 1.0, 66049),
        };

        let expected = runtime(1).enter(build).unwrap();
        for workers in [1, 2] {
            if !cfg!(feature = "parallel") && workers > 1 {
                continue;
            }

            let version = if matches!(operation, "arange" | "linspace") {
                "1.0.0"
            } else {
                "splitmix-substreams-v1"
            };

            let forced = Runtime::builder()
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(2))
                .dispatch_trace_limit(4)
                .dispatch_mode(DispatchMode::force_schedule(
                    (format!("{operation}_cpu"), version),
                    (
                        if workers == 1 {
                            "serial-scalar-cleanup"
                        } else {
                            "team2-scalar-cleanup"
                        },
                        workers,
                    ),
                ))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            let actual = forced.enter(build).unwrap();
            if matches!(operation, "randint" | "arange") {
                assert_eq!(
                    actual.to_vec::<i64>().unwrap(),
                    expected.to_vec::<i64>().unwrap()
                );
            } else {
                assert_eq!(
                    actual.to_vec::<f32>().unwrap(),
                    expected.to_vec::<f32>().unwrap()
                );
            }

            assert!(
                forced
                    .selected_paths()
                    .iter()
                    .any(|path| path.workers() == workers)
            );
        }
    }
}

#[cfg(all(
    target_pointer_width = "64",
    target_abi = "",
    any(
        all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ),
        target_os = "macos",
        target_os = "windows"
    )
))]
#[test]
fn virtual_memory_public_storage_gradients_and_transfer() {
    use train_station::HostAllocatorKind;

    for workers in [1, 4] {
        let runtime = Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
            .host_allocator(HostAllocatorKind::VirtualMemory { min_bytes: 1 })
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let input = Tensor::ones(&[524288])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let output = input.mul(&input).unwrap();
            output.sum().unwrap().backward().unwrap();

            assert!(
                output
                    .host_read::<f32>()
                    .unwrap()
                    .as_ref()
                    .iter()
                    .all(|value| *value == 1.0)
            );
            assert!(
                input
                    .grad()
                    .unwrap()
                    .host_read::<f32>()
                    .unwrap()
                    .as_ref()
                    .iter()
                    .all(|value| *value == 2.0)
            );

            let packet = output.detach().transfer().unwrap();
            let catalog = std::sync::Arc::clone(runtime.catalog());
            let pool = std::sync::Arc::clone(runtime.pool());

            std::thread::spawn(move || {
                let receiving = Runtime::from_shared(
                    catalog,
                    pool,
                    CpuExecutionOptions::new().with_max_workers(1),
                )
                .unwrap();
                receiving.enter(|| {
                    let tensor = packet.receive().unwrap();
                    assert!(
                        tensor
                            .host_read::<f32>()
                            .unwrap()
                            .as_ref()
                            .iter()
                            .all(|value| *value == 1.0)
                    );
                });
            })
            .join()
            .unwrap();
        });

        runtime.trim_memory();
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
    }
}
